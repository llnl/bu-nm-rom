"""Numerical and selection checks for the shock-tube Pareto study."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/shock-tube"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from autoencoder import FrontAutoencoder, Gate, hidden_layer
    from compare_sod_references import coarse_matches, comparison
    from verify_sod_recovery import check_recovery
    from pareto_elements import LinearDG, ModalPOD
    from pareto_sod import frontier
    from shock_tube import conserved
    from sod_elements import CompiledDG, NonlinearElement


def test_pareto_ties_and_distinct_field_fronts():
    rows = [
        {"id": k, "seconds": t, "error": {"mean": e, "density": d}}
        for k, t, e, d in [
            ("a", 1.0, 4.0, 1.0),
            ("b", 1.0, 3.0, 2.0),
            ("c", 2.0, 3.0, 2.0),
            ("d", 3.0, 1.0, 1.0),
            ("e", 3.0, 1.0, 3.0),
        ]
    ]
    assert [r["id"] for r in frontier(rows, "mean")] == ["b", "d", "e"]
    assert [r["id"] for r in frontier(rows, "density")] == ["a"]


def test_coarse_matches_use_one_strict_winner_per_reference():
    def point(name, method, seconds, analytic, fine, cells=8):
        return {
            "id": name, "method": method, "native_cells": cells,
            "seconds": seconds, "speedup": 4 / seconds,
            "q25_seconds": seconds - 0.1, "q75_seconds": seconds + 0.1,
            "exact_mean": analytic, "fine_mean": fine,
        }

    points = [
        point("coarse", "DG", 2, 0.4, 0.4),
        point("reference", "DG", 4, 0.1, 0.0, cells=16),
        point("fast", "POD", 1, 0.4, 0.3),
        point("accurate", "POD", 2, 0.1, 0.1),
        point("close", "AE", 1.95, 0.3, 0.5),
    ]
    groups, fronts = comparison({"common_cells": 16}, points)
    assert [p["id"] for p in groups["DG"]] == ["coarse"]
    matches = {r["reference"]: r for r in coarse_matches(fronts)}
    assert matches["exact"]["POD_id"] == ""
    assert matches["exact"]["AE_id"] == "close"
    assert matches["exact"]["AE_separated_iqr"] is False
    assert matches["fine"]["POD_id"] == "fast"
    assert matches["fine"]["POD_separated_iqr"] is True
    assert matches["fine"]["AE_id"] == ""


@pytest.mark.parametrize("activation", ["tanh", "rational", "silu"])
def test_gate_gradient_and_compiled_profile(activation):
    x = np.linspace(-7, 7, 29)
    eps = 1.0e-5
    _, deriv = hidden_layer(x, activation)
    assert_allclose(
        deriv,
        (hidden_layer(x + eps, activation)[0] - hidden_layer(x - eps, activation)[0])
        / (2 * eps),
        atol=1e-9,
    )
    with np.load(EXAMPLE / "results/pareto-weights.npz") as w:
        prefix = f"original16_s4_{activation}_h4_"
        gate = Gate(
            *(w[prefix + k] for k in ("hidden", "bias", "output")),
            float(w[prefix + "offset"]),
            activation,
        )
        fast = NonlinearElement(128, 4, w["scales"], gate, threshold=0.0)
        reference = FrontAutoencoder(128, 32, 1, w["scales"], gate)
    x = np.arange(32) / 32
    means = conserved(
        np.stack(
            (0.8 + 0.08 * np.sin(7 * x), 0.3 + 0.1 * x, 0.7 + 0.08 * np.cos(8 * x)),
            axis=-1,
        )
    )
    assert_allclose(fast.decode(means), reference.decode(means), atol=1e-13)
    assert_allclose(fast.rhs(means)[0], reference.rhs(means)[0], atol=1e-12)


def test_full_dg1_advects_a_linear_contact_in_its_interior():
    model = LinearDG(16, 128)
    x = (np.arange(128) + 0.5) / 128
    u = 0.6
    q = conserved(
        np.stack((0.7 + 0.2 * x, np.full_like(x, u), np.full_like(x, 0.75)), axis=-1)
    )
    z = model.encode(q)
    assert_allclose(model.decode(z), q, atol=1e-13)
    rate, boundary = model.rhs(z)
    expected = -0.2 * u * np.array([1, u, 0.5 * u * u])
    assert_allclose(rate[0, 1:-1], np.tile(expected, (14, 1)), atol=1e-12)
    assert_allclose(rate[1, 1:-1], 0.0, atol=1e-12)
    assert_allclose(rate[0].mean(axis=0), boundary, atol=1e-13)


def test_multimode_pod_galerkin_preserves_means_through_limiting():
    with np.load(EXAMPLE / "results/pareto-weights.npz") as w:
        basis = w["targeted64_s8_basis"]
    assert_allclose(basis.T @ basis, np.eye(4), atol=2.0e-13)
    model = ModalPOD(128, basis)
    x = np.arange(128) / 128
    q = conserved(
        np.stack(
            (1 + 0.2 * np.cos(8 * x), 0.4 + 0.2 * x, 0.7 + 0.08 * np.sin(6 * x)),
            axis=-1,
        )
    )
    z = model.encode(q)
    old = z[:, 0].copy()
    z = model.limit(z)
    assert_allclose(z[:, 0], old, atol=0, rtol=0)
    delta, bc = model.rhs(z)
    full, _ = CompiledDG(128, contact=True).rhs(model.decode(z))
    assert_allclose(delta, model.encode(full), atol=1e-12)
    assert_allclose(model.decode(delta).mean(axis=0), bc, atol=1e-12)


def test_complete_cell_average_spaces_recover_native_dg0():
    check_recovery()
