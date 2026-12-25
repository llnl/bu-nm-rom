"""Conservation, consistency and front locations in the local shock-tube ROM."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/shock-tube"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from shock_tube import (
        FullDG,
        LocalDG,
        conserved,
        exact,
        faces,
        primitive,
        simulate,
        sod_waves,
        train,
    )


def test_exact_sod_states_and_wave_order():
    left, right, speeds = sod_waves()
    assert_allclose(left, [0.426319428, 0.927452620, 0.303130178], atol=2e-8)
    assert_allclose(right, [0.265573712, 0.927452620, 0.303130178], atol=2e-8)
    assert_allclose(
        speeds, [-1.183215957, -0.070272813, 0.927452620, 1.752155732], atol=2e-8
    )
    q = exact(np.array([0.01, 0.4, 0.6, 0.75, 0.9]), 0.2)
    assert_allclose(
        q[[0, 2, 3, 4]], [[1, 0, 1], left, right, [0.125, 0, 0.1]], atol=1e-12
    )
    assert left[0] < q[1, 0] < 1
    assert_allclose(primitive(conserved(q)), q)


def test_each_tile_balances_its_boundary_flux():
    n, tiles = 16, 6
    lib = train(n, 6, 5, cases=5)
    model = LocalDG(lib, tiles, 8)
    assert_allclose(lib.basis.T @ lib.basis, np.eye(6), atol=1e-12)
    x = (np.arange(n * tiles) + 0.5) / (n * tiles)
    q = conserved(
        np.column_stack(
            (1 + 0.12 * np.sin(9 * x), 0.2 + 0.14 * x, 0.75 + 0.16 * np.cos(7 * x))
        )
    )
    y = model.encode(q)
    qhat = model.decode(y)
    rate, load = model.rhs(y)
    grid_flux = faces(qhat)
    change = model.decode(rate).reshape(tiles, n, 3).sum(axis=1) / (tiles * n)
    assert_allclose(change, -np.diff(grid_flux[::n], axis=0), atol=1e-11)
    assert_allclose(change.sum(axis=0), load, atol=1e-11)
    constant = np.tile(conserved([1.2, 0.3, 0.8]), (n * tiles, 1))
    assert_allclose(model.rhs(model.encode(constant))[0], 0, atol=1e-11)


def test_full_local_basis_and_quadrature_recover_dg():
    n, tiles = 8, 4
    lib = train(n, n, 5, cases=4)
    full = FullDG(tiles * n)
    reduced = LocalDG(lib, tiles)
    ref = simulate(full, 80, 9)
    pred = simulate(reduced, 80, 9)
    assert_allclose(ref[1], pred[1], atol=1e-11)


@pytest.mark.regression
def test_hyper_reduced_sod_tube():
    width, tiles = 24, 12
    model = LocalDG(train(width, 7, 8, cases=10), tiles, 14)
    t, q, balance = simulate(model, 160, 9)
    _, ref, _ = simulate(FullDG(width * tiles), 160, 9)
    truth = exact((np.arange(model.cells) + 0.5) / model.cells, t[-1])
    pred = primitive(q[-1])
    for target, limit in [
        (truth, [0.045, 0.08, 0.055]),
        (primitive(ref[-1]), [0.01, 0.025, 0.01]),
    ]:
        error = np.sum(abs(pred - target), axis=0) / np.sum(abs(target), axis=0)
        assert np.all(error < limit), error
    assert np.all(primitive(q)[:, :, [0, 2]] > 0)
    assert abs(balance).max() < 1e-12
