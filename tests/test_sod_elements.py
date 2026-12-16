"""Checks for fixed-subspace limiting, sampled neural traces and improved Sod rollouts."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/shock-tube"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from autoencoder import FrontAutoencoder
    from compare_manifolds import front_metrics
    from improve_sod import load_gate, load_selected_models
    from shock_tube import (
        FullDG,
        conserved,
        exact,
        faces,
        initial_tube,
        physical_flux,
        primitive,
    )
    from sod_elements import (
        CompiledDG,
        LinearElement,
        NonlinearElement,
        gate_profile,
        numerical_flux,
        rollout,
    )


def test_compiled_fine_residual_and_linear_galerkin_identity():
    with np.load(EXAMPLE / "results/sod-elements.npz") as w:
        mode = w["original16_mode"]
    n = 8 * len(mode)
    x = (np.arange(n) + 0.5) / n
    q = conserved(
        np.stack(
            (1 + 0.1 * np.cos(7 * x), 0.23 + 0.18 * x, 0.7 + 0.14 * np.sin(4 * x)),
            axis=1,
        )
    )
    got, bc = CompiledDG(n).rhs(q)
    expected, load = FullDG(n).rhs(q)
    assert_allclose(got, expected, atol=1e-12)
    assert_allclose(bc, load, atol=1e-13)
    for samples in [3, len(mode) - 1]:
        m = LinearElement(n, mode, samples)
        z = m.limit(m.encode(q))
        decoded = m.decode(z)
        assert_allclose(m.encode(decoded), z, atol=1e-13)
        rhs, load = m.rhs(z)
        flux = faces(decoded)[:: len(mode)]
        assert_allclose(rhs[0], -np.diff(flux, axis=0) * n / len(mode), atol=1e-12)
        assert_allclose(load, flux[0] - flux[-1], atol=1e-13)
        if samples == len(mode) - 1:
            assert_allclose(rhs, m.encode(FullDG(n).rhs(decoded)[0]), atol=2e-12)


def test_restricted_gate_matches_full_decoder_and_preserves_means():
    size, n = 4, 128
    x = np.linspace(0, 1, n // size)
    z = conserved(
        np.column_stack(
            (
                0.6 + 0.22 * np.sin(9 * x),
                0.7 + 0.3 * np.cos(7 * x),
                0.8 + 0.15 * np.sin(6 * x),
            )
        )
    )
    with np.load(EXAMPLE / "results/sod-elements.npz") as w:
        gate = load_gate(w, "original16")
        m = NonlinearElement(n, size, w["scales"], gate, threshold=0.0)
        reference = FrontAutoencoder(128, 32, 1, w["scales"], gate)
    orig = float(gate.offset)
    q = m.decode(z)
    assert_allclose(q, reference.decode(z), atol=1e-13)
    assert_allclose(m.encode(q), z, atol=1e-13)
    ends = gate_profile(z, *m.args, True, m.threshold)
    assert_allclose(ends, q.reshape(-1, size, 3)[:, [0, -1]], atol=2e-13)
    rhs, bc = m.rhs(z)
    full, load = FullDG(n).rhs(q)
    assert_allclose(rhs, m.encode(full), atol=1e-11)
    assert_allclose(bc, load, atol=1e-13)
    assert float(gate.offset) == orig
    # Roundoff in learned features must never alter the checkpoint between evaluations.
    assert_allclose(m.decode(z), q, atol=0, rtol=0)


@pytest.mark.parametrize("velocity", [-0.63, 0.0, 0.61])
def test_material_flux_is_exact_upwind(velocity):
    left, right = conserved([[0.95, velocity, 0.72], [0.28, velocity, 0.72]])
    upwind = left if velocity >= 0 else right
    assert_allclose(
        numerical_flux(*left, *right, True), physical_flux(upwind)[0], atol=1e-14
    )
    right = conserved([0.28, velocity, 1.25])
    assert_allclose(
        numerical_flux(*left, *right, True),
        faces(np.stack([left, right]))[1],
        atol=1e-14,
    )


def test_local_shock_training_jumps_satisfy_rankine_hugoniot_both_directions():
    rng = np.random.default_rng(8193)
    for case, direction in enumerate([1, -1]):
        q = initial_tube(32, case, rng, "shock")[[0, -1]]
        dq = q[1] - q[0]
        speed = dq[1] / dq[0]
        assert direction * speed > 0
        assert_allclose(np.diff(physical_flux(q)[0], axis=0)[0], speed * dq, atol=1e-12)


def test_contact_decoder_matches_restricted_faces_and_transports_equilibrium():
    cells = 256
    model = load_selected_models(cells)["ae"]
    x = (np.arange(cells) + 0.5) / cells
    state = conserved(
        np.column_stack(
            (
                0.6 + 0.3 * np.tanh(20 * (0.5 - x)),
                np.full(cells, 0.61),
                np.full(cells, 0.72),
            )
        )
    )
    means = model.encode(state)
    profile = model.decode(means)
    ends = gate_profile(means, *model.args, True, model.threshold, model.contact)
    assert_allclose(ends, profile.reshape(-1, model.size, 3)[:, [0, -1]], atol=2e-13)
    assert_allclose(model.encode(profile), means, atol=2e-13)
    expected_rate, _ = CompiledDG(cells, contact=True).rhs(profile)
    assert_allclose(model.rhs(means)[0], model.encode(expected_rate), atol=2e-12)
    _, history, budget = rollout(model, state, 64, 5, 0.08)
    assert abs(budget).max() < 1e-13
    fields = primitive(history)
    assert_allclose(fields[..., 1], 0.61, atol=1e-12, rtol=0)
    assert_allclose(fields[..., 2], 0.72, atol=1e-12, rtol=0)


@pytest.mark.regression
@pytest.mark.parametrize(
    "kind,field_limits,ringing_limit,width_limit",
    [
        ("pod", [0.0047, 0.0076, 0.0036], 0.055, 11.6),
        ("ae", [0.0029, 0.0063, 0.0031], 0.0011, 8.8),
    ],
)
def test_refined_sod_exact_error_and_conservation(
    kind, field_limits, ringing_limit, width_limit
):
    n = 4096
    x = (np.arange(n) + 0.5) / n
    m = load_selected_models(n)[kind]
    times, q, b = rollout(m, conserved(exact(x, 0)), 720, 41, 0.2)
    assert abs(b).max() < 5e-13
    ref = exact(x, 0.2)
    fields = primitive(q)
    rel = abs(fields[-1] - ref).sum(axis=0) / abs(ref).sum(axis=0)
    assert np.all(rel < field_limits)
    assert fields[..., 0].min() >= 0.125 - 1.0e-10
    assert fields[..., 2].min() >= 0.1 - 1.0e-10
    variation, width = zip(
        *(front_metrics(x, s, t) for s, t in zip(fields[20:], times[20:]))
    )
    assert np.mean(variation, axis=0)[0] < ringing_limit
    assert width[-1] < width_limit
