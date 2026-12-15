"""Conservative assembly, symmetry and independent shock checks for the 2D example."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/four-quadrant"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from euler2d import balance, conserved, four_quadrants, pool, primitive, solve
    from local_models import (
        GROUP,
        SIDE,
        WIDTH,
        TileDecoder,
        extract_tiles,
        tile_blocks,
        training_halos,
    )


@pytest.fixture(scope="module")
def decoders():
    with np.load(EXAMPLE / "results/weights.npz") as weights:
        return {k: TileDecoder(k, weights) for k in ("pod", "tanh", "rational")}


def test_shared_flux_and_transmissive_boundary_budget():
    rng = np.random.default_rng(6)
    for length in (1.0, 0.5):
        q = conserved(
            rng.uniform([0.3, -0.6, -0.2, 0.2], [1.5, 0.4, 0.7, 1.7], (32, 32, 4))
        )
        fine, fine_boundary = balance(q, 1, length)
        grouped, grouped_boundary = balance(q, GROUP, length)
        assert_allclose(grouped, pool(fine, GROUP), atol=1e-12)
        assert_allclose(grouped_boundary, fine_boundary, atol=2e-14)
        assert_allclose(
            grouped.mean(axis=(0, 1)) * length**2, fine_boundary, atol=2e-14
        )
    constant = np.broadcast_to(q[0, 0], q.shape).copy()
    assert_allclose(balance(constant, GROUP, 1.0)[0], 0.0, atol=1e-13)


def test_training_features_align_with_retained_tiles():
    rng = np.random.default_rng(9)
    q = rng.random((4 * WIDTH, 4 * WIDTH, 4))
    tiles = extract_tiles(q[WIDTH : 3 * WIDTH, WIDTH : 3 * WIDTH])
    halo = np.array(training_halos(q))
    assert_allclose(tile_blocks(tiles).mean(axis=-1), halo[:, 1:-1, 1:-1])
    assert_allclose(halo[0, 1:-1, -1], halo[1, 1:-1, 1])


@pytest.mark.parametrize("name", ["pod", "tanh", "rational"])
def test_decoder_mean_symmetry_and_positivity(decoders, name):
    m = decoders[name]
    rng = np.random.default_rng(785)
    z = conserved(
        rng.uniform(
            [0.14, -0.4, -0.3, 0.03], [1.5, 1.2, 1.2, 1.5], (2 * SIDE, 2 * SIDE, 4)
        )
    )
    q = m(z)
    assert_allclose(pool(q, GROUP), z, atol=1e-12)
    transposed = z.transpose(1, 0, 2)[..., [0, 2, 1, 3]]
    assert_allclose(m(transposed), q.transpose(1, 0, 2)[..., [0, 2, 1, 3]], atol=2e-11)
    assert np.min(primitive(q)[..., 3]) >= 0.95 * np.min(primitive(z)[..., 3]) - 1e-12


@pytest.mark.regression
def test_quadrant_rollout_against_full_dg(decoders):
    # A different mesh/time from the published measurement exercises the online solver.
    initial = four_quadrants(64)
    fine, _ = solve(initial, None, 1, 64, 5, 0.125)
    for m in decoders.values():
        q, budget = solve(initial, m, GROUP, 16, 5, 0.125)
        assert_allclose(q[0], initial, atol=1e-12)
        assert np.max(abs(budget)) < 5e-13
        w, ref = primitive(q[-1]), primitive(fine[-1])
        errors = abs(w - ref).sum(axis=(0, 1)) / abs(ref).sum(axis=(0, 1))
        assert np.all(errors < [0.04, 0.12, 0.12, 0.045])
        assert np.min(w[..., 3]) > 0.01


@pytest.mark.regression
def test_oblique_sod_refines_against_exact():
    # Only the central square is compared, so the open outer boundaries are immaterial.
    with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
        from benchmark_quadrants import oblique_check
    errors = oblique_check({})
    fine = errors["full_dg_128"]
    assert np.all(np.array(fine["relative_L1"]) < errors["full_dg_64"]["relative_L1"])
    assert fine["relative_L1"][0] < 0.05
    assert fine["max_abs_tangential_velocity"] < 0.006


def test_rational_activation_gradient_and_denominator():
    with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
        from local_models import rational_activation
        from train_activation import forward, minibatch_grad
    rng = np.random.default_rng(4)
    x = rng.normal(size=(13, 8))
    y = rng.normal(size=(13, GROUP**2))
    params = [rng.normal(size=shape) for shape in ((8, 3), (3,), (3, GROUP**2), (4, 3))]
    gradients = minibatch_grad(x, y, params)
    for param, grad in zip(params, gradients):
        direction = rng.normal(size=param.shape)
        eps = 1e-6
        param += eps * direction
        upper = np.mean((forward(x, params)[0] - y) ** 2)
        param -= 2 * eps * direction
        lower = np.mean((forward(x, params)[0] - y) ** 2)
        param += eps * direction
        assert_allclose(
            (upper - lower) / (2 * eps), np.sum(direction * grad), rtol=2e-6, atol=1e-8
        )
    with np.load(EXAMPLE / "results/weights.npz") as w:
        coeff = w["rational_coeff"]
        assert np.all(coeff[3] > 0.02)
        pre = np.linspace(-100, 100, 65)[:, None] * np.ones((1, coeff.shape[1]))
        a, c, d, b = coeff
        assert_allclose(
            rational_activation(pre, coeff),
            pre * (a + pre * (c + pre * d)) / (1 + b * pre**2),
        )


@pytest.mark.parametrize("size", [2, 4])
def test_limited_rational_conservation_pressure_and_symmetry(size):
    with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
        from limited_decoder import LimitedDecoder
    with np.load(EXAMPLE / "results/weights.npz") as weights:
        m = LimitedDecoder(weights, size=size)
    rng = np.random.default_rng(394)
    z = conserved(
        rng.uniform([0.1, -1.2, -1.0, 0.025], [1.6, 1.1, 1.4, 1.8], (12, 12, 4))
    )
    q = m(z)
    w = primitive(q)
    assert_allclose(pool(q, size), z, atol=5e-13)
    assert w[..., 0].min() > 0
    assert w[..., 3].min() >= 0.95 * primitive(z)[..., 3].min() - 1e-12
    swapped = z.transpose(1, 0, 2)[..., [0, 2, 1, 3]]
    assert_allclose(m(swapped), q.transpose(1, 0, 2)[..., [0, 2, 1, 3]], atol=5e-12)
    # A stencil local maximum must have zero slope along each bounding direction.
    z = np.broadcast_to(conserved(np.array([1.0, 0.1, 0.2, 1.0])), (8, 8, 4)).copy()
    z[4, 4] = conserved(np.array([1.7, 0.1, 0.2, 1.2]))
    q = m(z)
    assert_allclose(q[4 * size : 5 * size, 4 * size : 5 * size, 0], 1.7, atol=1e-13)


@pytest.mark.regression
def test_global_ringing_improves_without_smearing():
    with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
        from benchmark_quadrants import field_errors, shock_metrics
        from limited_decoder import LimitedDecoder
    with np.load(EXAMPLE / "results/weights.npz") as f:
        improved = LimitedDecoder(f)
        old = TileDecoder("rational", f)
    initial = four_quadrants(128)
    ref = solve(initial, None, 1, 288, 2, 0.25)[0][-1]
    raw = solve(initial, old, 4, 72, 2, 0.25)[0][-1]
    q, b = solve(initial, improved, 2, 72, 2, 0.25)
    assert np.max(abs(b)) < 5e-13
    assert np.all(
        np.array(field_errors(q[-1], ref)) < 0.6 * np.array(field_errors(raw, ref))
    )
    cut = shock_metrics(q[-1])
    assert cut["excess_TV_over_jump"] < 0.6 * shock_metrics(raw)["excess_TV_over_jump"]
    assert cut["width_10_90_cells"] < shock_metrics(ref)["width_10_90_cells"]
