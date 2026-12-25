"""Physical traces, conservation and matching unknown budgets for enlarged elements."""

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
        BatchedCellPOD,
        BatchedLinearDG,
        CellAverageGate,
        ContinuousGate,
        ContinuousModalPOD,
        ContinuousPOD,
        MultiMeanGate,
        subgroup_profile,
        trace_table,
    )
    from pareto_elements import LinearDG, ModalPOD
    from shock_tube import conserved, exact, primitive
    from sod_elements import CompiledDG, LinearElement, rollout


def gate_for(weights, label):
    prefix = label + "_rational_h4_"
    return Gate(
        *(weights[prefix + k] for k in ("hidden", "bias", "output")),
        float(weights[prefix + "offset"]),
        "rational",
    )


def test_affine_mode_reproduces_full_dg1_and_conservative_time_budget():
    cells = 256
    centers = (np.arange(cells) + 0.5) / cells
    initial = conserved(exact(centers, 0))
    affine = (np.arange(8) - 3.5) / 3.5
    pod = ContinuousPOD(cells, affine)
    assert_allclose(pod.mass, 1 / 3)
    expected = rollout(LinearDG(32, cells), initial, 80, 9, 0.2)
    for m in [pod, BatchedLinearDG(32, cells)]:
        _, q, b = rollout(m, initial, 80, 9, 0.2)
        assert_allclose(q, expected[1], atol=2e-13)
        assert np.abs(b).max() < 1e-13


@pytest.mark.parametrize("size,submeans", [(32, 2), (64, 4)])
def test_enriched_encoders_and_restricted_face_evaluation(size, submeans):
    cells = 1024
    with np.load(EXAMPLE / "results/large-element-weights.npz") as w:
        name = f"targeted64_s{size}"
        gate = gate_for(w, name + f"_m{submeans}")
        pod = ContinuousModalPOD(cells, w[name + "_basis"][:, : 2 * submeans])
    ae = MultiMeanGate(cells, size, np.array([1.0, 1.0, 2.5]), gate, submeans)
    x = (np.arange(cells) + 0.5) / cells
    q = conserved(
        np.stack(
            (0.7 + 0.2 * np.sin(8 * x), 0.25 + 0.12 * np.cos(5 * x), 0.65 + 0.15 * x),
            axis=1,
        )
    )
    z = ae.encode(q)
    assert z.size == cells // 16 * 3
    assert pod.encode(q).size == 2 * z.size
    assert_allclose(ae.encode(ae.decode(z)), z, atol=1.0e-12)
    complete = subgroup_profile(
        z,
        submeans,
        ae.args,
        ae.coords,
        ae.bins,
        True,
        ae.threshold,
        True,
        ae.activation,
    )
    restricted = subgroup_profile(
        z,
        submeans,
        ae.face_args,
        ae.face_coords,
        1,
        True,
        ae.threshold,
        True,
        ae.activation,
    )
    assert_allclose(complete, restricted, atol=2e-12)
    for model in (ae, pod):
        _, h, b = rollout(model, q, 160, 9, 0.04)
        assert np.abs(b).max() < 5e-13
        assert primitive(h)[..., [0, 2]].min() > 0


@pytest.mark.regression
def test_continuous_gated_sod_and_bin_conservation():
    n, size = 4096, 8
    with np.load(EXAMPLE / "results/pareto-weights.npz") as w:
        model = ContinuousGate(n, size, w["scales"], gate_for(w, "targeted64_s8"))
    table = trace_table(size)
    assert_allclose(
        table[:, 1:-1].mean(axis=1), np.linspace(0, 1, len(table)), atol=2e-14
    )
    assert np.all(table[:, 0] <= table[:, 1] + 1e-13)
    x = (np.arange(n) + 0.5) / n
    _, h, b = rollout(model, conserved(exact(x, 0)), 720, 41, 0.2)
    target = exact(x, 0.2)
    err = np.abs(primitive(h[-1]) - target).sum(axis=0) / np.abs(target).sum(axis=0)
    assert err.mean() < 0.0026
    assert np.abs(b).max() < 1e-12


@pytest.mark.parametrize("family", ["POD", "AE"])
def test_reduced_residual_projects_the_native_fluxes(family):
    cells, size = 64, 4
    with np.load(EXAMPLE / "results/pareto-weights.npz") as w:
        if family == "POD":
            model = ModalPOD(cells, w["targeted64_s4_basis"][:, :2])
        else:
            model = CellAverageGate(cells, size, w["scales"], gate_for(w, "targeted64_s4"), 2)
    x = (np.arange(cells) + 0.5) / cells
    q = conserved(np.stack((1 + 0.12 * np.sin(8 * x), 0.2 * np.cos(3 * x), 0.7 + 0.3 * x), axis=1))
    z = model.encode(q)
    cell_rate, expected_boundary = CompiledDG(cells, contact=True).rhs(model.decode(z))
    rate, boundary = model.rhs(z)
    assert_allclose(rate, model.encode(cell_rate), atol=2e-13)
    assert_allclose(boundary, expected_boundary, atol=2e-14)


def test_continuous_mode_conserves_native_bin_averages_on_finer_output():
    with np.load(EXAMPLE / "results/pareto-weights.npz") as w:
        mode = w["original16_s8_mode"]
    native = ContinuousPOD(256, mode)
    fine = ContinuousPOD(256, mode, output_cells=1024)
    z = np.random.default_rng(450).normal(size=(2, 32, 3))
    assert_allclose(fine.decode(z).reshape(256, 4, 3).mean(axis=1),
                    native.decode(z), atol=8e-15)

    x = (np.arange(1024) + 0.5) / 1024
    q = conserved(np.column_stack((1 + 0.2 * np.sin(8 * x), 0.2 * x, 0.9 + 0.2 * x)))
    fine.trace_fraction = 0.875
    z = fine.limit(fine.encode(q))
    dt = 0.001
    first, b1 = fine.rhs(z)
    stage = fine.limit(z + dt * first)
    second, b2 = fine.rhs(stage)
    expected = fine.limit(0.5 * (z + stage + dt * second))
    step, net = fine.advance(z, 1, dt)
    assert_allclose(step, expected, atol=2e-14)
    assert_allclose(net, 0.5 * dt * (b1 + b2), atol=2e-14)


@pytest.mark.parametrize("samples", [1, 7])
def test_batched_cell_pod_matches_the_projected_update(samples):
    cells = 256
    with np.load(EXAMPLE / "results/pareto-weights.npz") as weights:
        mode = weights["original16_s8_mode"]
    initial = conserved(exact((np.arange(cells) + 0.5) / cells, 0))
    native = LinearElement(cells, mode, samples=samples, contact=True)
    batched = BatchedCellPOD(cells, mode, samples=samples, contact=True)
    _, expected, budget = rollout(native, initial, 80, 9, 0.15)
    _, saved, balance = rollout(batched, initial, 80, 9, 0.15)
    assert_allclose(saved, expected, rtol=0, atol=3e-13)
    assert_allclose(balance, budget, rtol=0, atol=3e-14)
    if samples == 7:
        z = batched.encode(expected[-1])
        rate, _ = CompiledDG(cells, contact=True).rhs(batched.decode(z))
        assert_allclose(batched.rhs(z)[0], batched.encode(rate), atol=5e-13)
