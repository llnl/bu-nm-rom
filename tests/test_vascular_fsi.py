"""Two-way moving wall coupling, storage, traction transfer and full-rank recovery."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import sparse as sp

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-biology/vascular-fsi"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from fsi import (
        Coupled,
        Full,
        Local,
        Material,
        dofs,
        elements,
        network,
        pressure,
        single,
    )
    from training import Model, train, wall_basis

DT = 0.02


@pytest.mark.parametrize("kind", ["tube", "fork", "bend"])
def test_pressure_storage_and_wall_operators(kind):
    w = elements(4, DT, 0.025, [kind])[kind]
    rng = np.random.default_rng(10)
    v = rng.standard_normal(w.length)
    rim = (w.W @ v).reshape(-1, 2)[w.ids]
    assert_allclose(w.flux @ v, np.sum(w.h[:, None] * w.normals * rim), atol=1e-13)
    m, c, k, _ = w.operators(Material())
    for op in (m, c, k):
        assert v @ op @ v > 0
    Q = wall_basis(w, DT, 5)
    assert_allclose(Q.T @ Q, np.eye(5), atol=1e-12)


def test_tube_wall_traction_transfer():
    n = 4
    wall = elements(n, DT, 0.025, ["tube"])["tube"]
    grid = wall.element.grid
    x, y = grid.mid.T
    sides = np.isclose(abs(y), 0.5)
    traction = np.zeros_like(grid.mid)
    # Integrate the vertical traction 1 + x on each horizontal edge.
    traction[sides, 1] = (1 + x[sides]) / n
    # Adjacent half-edges share their loads. The outward direction reverses
    # on the bottom wall and the two supported endpoints do no work.
    node_x, node_y = wall.xy.T
    assert np.all((node_x > 0) & (node_x < 3))
    expected = np.sign(node_y) * (1 + node_x) / n
    assert_allclose(wall.W.T @ traction.ravel(), expected, atol=1e-13)


def test_coupled_rejects_mismatched_time_step():
    walls = elements(3, DT, 0.025, ["tube"])
    with pytest.raises(ValueError, match="time step"):
        Coupled(walls, single(), [Material()], DT / 2)


def test_common_pressure_expands_tube_and_changes_flow():
    walls = elements(5, DT, 0.025, ["tube"])
    w = walls["tube"]
    solver = Coupled(walls, single(), [Material()], DT)
    drive = np.ones((40, 2)) * 0.35
    u, p, d = solver.run(drive)
    rigid = Full({"tube": w.element}, single()).run(drive)[0]
    assert_allclose(rigid, 0.0, atol=1e-11)
    assert np.max(abs(u)) > 0.001 and d[-1].mean() > 0
    assert np.isfinite(p).all()
    v = np.diff(d, axis=0, prepend=np.zeros_like(d[:1])) / DT
    assert_allclose(u @ w.element.load.sum(axis=1), v @ w.flux, atol=1e-11)
    assert_allclose(u[:, dofs(w.ids)], (w.W @ v.T).T[:, dofs(w.ids)], atol=1e-12)
    stiff = Coupled(walls, single(), [Material(3.0)], DT).run(drive)[2]
    assert stiff[-1].mean() < d[-1].mean()


@pytest.mark.regression
def test_untruncated_fsi_matches_monolithic_network():
    rng = np.random.default_rng(110)
    walls = elements(3, DT, 0.025)
    models = {}
    for name, w in walls.items():
        e = w.element
        rank = len(e.free) - e.nt - len(e.area) + 1
        samples = len(e.mass)
        wall = np.eye(w.length)
        ext = sp.hstack([w.port, w.W], format="csr")
        traces = rng.normal(size=(ext.shape[1], samples + 5))
        snapshots = ext @ traces
        snapshots[e.free[e.nt :]] = rng.normal(size=(len(e.free) - e.nt, samples + 5))
        models[name] = Model(
            wall, Local(e, snapshots, rank, samples, boundary=(ext, traces))
        )
    tiles = network()
    mats = [Material(1 + 0.05 * j) for j in range(len(tiles))]
    drive = pressure(np.arange(1, 24) * DT, tiles)
    ref = Coupled(walls, tiles, mats, DT).run(drive)
    pred = Coupled(walls, tiles, mats, DT, models).run(drive, 3)
    for field, approx in zip(ref, pred):
        assert_allclose(field[2::3], approx, rtol=0, atol=1e-10)


@pytest.mark.regression
def test_truncated_moving_wall_model_on_held_out_pulse():
    walls = elements(6, DT, 0.025, ["tube"])
    models = {"tube": train(walls, "tube", 6, DT, 0.025, (10, 24, 44))}
    other = elements(6, DT / 2, 0.025, ["tube"])
    with pytest.raises(ValueError, match="time step"):
        Coupled(other, single(), [Material()], DT / 2, models)
    load = pressure(np.arange(1, 81) * DT, single())
    mats = [Material(1.15, contrast=1.25)]
    ref = Coupled(walls, single(), mats, DT).run(load)
    pred = Coupled(walls, single(), mats, DT, models).run(load)
    for x, y, tol in zip(ref, pred, (0.005, 0.002, 0.02), strict=True):
        assert np.linalg.norm(x - y) < tol * np.linalg.norm(x)
