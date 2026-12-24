"""Compare compiled and interpolated Sod output with independent native-frame solves."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/shock-tube"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from autoencoder import Gate
    from continuous_elements import (
        BatchedDG0, BatchedLinearDG, ContinuousGate, ContinuousPOD, contract_gate_faces,
    )
    from shock_tube import conserved, exact
    from sod_elements import TABULATED_SILU, rollout, save_cell_averages, tabulated_silu
    from benchmark_sod_recovery import tuned_gate
    from tune_autoencoder import SCALES
    from sod_endpoint_elements import common_output, endpoint_rollout, remap_cell_averages


@pytest.mark.parametrize("family,case", [("DG0", "smooth"), ("DG1", "smooth"), ("POD", "smooth"),
                                        ("AE", "smooth"), ("AE", "Sod"),
                                        ("AE-mean", "smooth"), ("AE-mean", "Sod")])
def test_dense_fields_match_interpolated_native_solutions(family, case):
    blocks, bins, n = 8, (1 if family == "AE-mean" else 4), 128
    with np.load(EXAMPLE / "results/pareto-weights.npz") as w:
        if family.startswith("AE"):
            key = "targeted64_s4_rational_h4_"
            gate = Gate(*(w[key + k] for k in ("hidden", "bias", "output")),
                        float(w[key + "offset"]), "rational")
            model = ContinuousGate(blocks * bins, bins, w["scales"], gate)
            model.trace_fraction = 0.9375
            model.material_fraction = 0.75
        elif family == "POD":
            model = ContinuousPOD(blocks * bins, w["original16_s4_mode"])
        elif family == "DG1":
            model = BatchedLinearDG(blocks, blocks * bins)
        else:
            model = BatchedDG0(blocks, contact=True)
    x = (np.arange(n) + 0.5) / n
    q = conserved(np.column_stack((1.0 + 0.15 * np.sin(7 * x), 0.1 * x, 0.8 + 0.1 * x)))
    if case == "Sod":
        q = conserved(exact(x, 0))
    wrapper = common_output(model, n)
    repeat = n // model.cells
    native_initial = q.reshape(model.cells, repeat, 3).mean(axis=1)
    times, saved, balance = endpoint_rollout(wrapper, q, 5, 13, 0.05)
    native_times, states, budgets = rollout(model, native_initial, 5, 6, 0.05)
    assert_allclose(times, np.linspace(0, 0.05, 13))
    for i, time in enumerate(times):
        left = min(np.searchsorted(native_times, time, side="right") - 1, 4)
        weight = (time - native_times[left]) / (native_times[left + 1] - native_times[left])
        field = (1 - weight) * states[left] + weight * states[left + 1]
        assert_allclose(saved[i], np.repeat(field, repeat, axis=0), rtol=0, atol=2e-14)
        assert_allclose(balance[i], (1 - weight) * budgets[left] + weight * budgets[left + 1],
                        rtol=0, atol=1e-14)


def test_nonnested_remap_integrates_native_overlaps():
    q = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])
    expected = np.stack(((2 * q[0] + q[1]) / 3, (q[1] + 2 * q[2]) / 3))
    assert_allclose(remap_cell_averages(q, 2), expected)
    assert_allclose(remap_cell_averages(q, 5).mean(axis=0), q.mean(axis=0))


def test_packed_output_checks_every_native_state_and_materializes_common_grid():
    q = conserved([[1, 0.5, 0.75], [0.7, -0.1, 0.6]])
    fine = np.repeat(q, 3, axis=0)
    initial = fine + np.arange(18).reshape(6, 3) / 90
    output = np.empty_like(fine)
    boundary = np.array([0.01, -0.02, 0.03])
    budget = save_cell_averages(q, initial.reshape(2, 3, 3).mean(axis=1), boundary, output)
    assert_allclose(output, fine)
    assert_allclose(budget, (fine - initial).mean(axis=0) - boundary, atol=2e-15)
    q[-1, 2] = np.nan
    with pytest.raises(FloatingPointError, match="Inadmissible"):
        save_cell_averages(q, q, boundary, output)


@pytest.mark.parametrize(("pressure", "expected"), [([1, 1, 1], 0.75), ([1, 1.2, 1.4], 0.9375)])
def test_material_sensor_selects_the_contact_or_acoustic_trace(pressure, expected):
    means = conserved(np.column_stack(([0.8, 1.0, 1.2], [0.25] * 3, pressure)))
    fluctuations = np.tile(np.array([-0.02, 0.02])[None, :, None], (3, 1, 3))
    faces = means[:, None, :] + fluctuations
    contract_gate_faces(faces, means, 0.9375, 0.75)
    assert_allclose(faces[1] - means[1], expected * fluctuations[1], rtol=0, atol=5e-15)


def test_tabulated_silu_matches_exact_on_and_outside_the_interpolation_grid():
    x = np.r_[np.linspace(-32, 32, 32001), np.nextafter(16.0, 0), np.nextafter(-16.0, 0)]
    assert_allclose([tabulated_silu(v) for v in x], x / (1 + np.exp(-x)), rtol=0, atol=2.1e-8)


def test_tabulated_sod_gate_tracks_all_exact_activation_fields():
    selection = json.loads((EXAMPLE / "results/ae-tuning-selection.json").read_text())
    with np.load(EXAMPLE / "results/ae-tuning-weights.npz") as w:
        gate, info = tuned_gate(4, 1, selection, w)
    model = ContinuousGate(128, 2, SCALES, gate, steepness=info["spec"]["steepness"])
    model.threshold = info["threshold"]
    x = (np.arange(4096) + 0.5) / 4096
    q = conserved(exact(x, 0))
    solver = common_output(model, len(x))
    times, reference, balances = endpoint_rollout(solver, q, 32, 41, 0.2)
    model.activation = TABULATED_SILU
    actual_times, fields, actual_balances = endpoint_rollout(solver, q, 32, 41, 0.2)
    assert_allclose(actual_times, times, atol=0, rtol=0)
    assert_allclose(fields, reference, atol=3e-9, rtol=0)
    assert_allclose(actual_balances, balances, atol=1e-13, rtol=0)
