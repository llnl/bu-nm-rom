"""Independent material, kinematic and equilibrium checks."""

import json
import numpy as np
from model import Cell, Geometry, Model, Material, OUT, PITCH


def check():
    c = Cell()
    mat = Material(c)
    rng = np.random.default_rng(314)
    x = c.x * PITCH / c.resolution
    a = 0.7
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    u = (x @ R.T - x + 0.001).reshape(1, -1)
    energy, force, j = mat(u)
    assert abs(energy) < 1e-11 and np.linalg.norm(force) < 1e-8 and abs(j - 1) < 1e-12
    assert not np.isfinite(mat((-2 * x).reshape(1, -1))[0])
    d = rng.normal(size=u.shape) * 1e-4
    np.testing.assert_allclose(mat(u * 0, d)[1][0], c.k @ d[0], atol=2e-11)
    u = rng.normal(size=u.shape) * 4e-5
    h = 1e-5
    ep, fp, _ = mat(u + h * d)
    em, fm, _ = mat(u - h * d)
    np.testing.assert_allclose((ep - em) / (2 * h), np.sum(mat(u)[1] * d), rtol=1e-7)
    action = mat(u, d)[1]
    assert np.linalg.norm((fp - fm) / (2 * h) - action) / np.linalg.norm(action) < 1e-8
    g = Geometry(2, c)
    profile = -g.profile("eccentric") / (0.001 * g.n * PITCH)
    interior = np.setdiff1d(np.arange(c.x.size), c.faces.ravel())
    full = Model(g, c)
    complete = Model(g, c, (np.eye(c.face_size), np.eye(c.x.size)[:, interior]))
    ref, rows = full.solve(profile, [0.02, 0.04], 1e-10)
    reconstructed, _ = complete.solve(profile, [0.02, 0.04], 1e-10)
    error = np.linalg.norm(ref - reconstructed) / np.linalg.norm(ref)
    assert error < 1e-9
    print("Complete basis relative difference", error)
    basis = np.load(OUT / "basis.npz")
    for V in (basis["face"], basis["bubble"]):
        np.testing.assert_allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-12)
    assert not basis["bubble"][c.faces].any()
    report = json.loads((OUT / "benchmark.json").read_text())
    for key, result in report["tests"].items():
        g = Geometry(int(key), c)
        data = np.load(OUT / f"fields_{key}.npz")
        reduced = Model(g, c, (basis["face"], basis["bubble"]))
        trial = reduced.local(rng.normal(size=reduced.size))
        assembled = np.empty(g.size)
        assembled[g.ids] = trial
        np.testing.assert_allclose(assembled[g.ids], trial, atol=1e-12)
        free = np.setdiff1d(np.arange(g.size), g.fixed)
        for method in ("full", "ddfem"):
            for state, row in zip(data[method], result["steps"][method], strict=True):
                energy, local, j = mat(state[g.ids])
                assert j > 0
                np.testing.assert_allclose(
                    state[3 * g.top + 2],
                    row["strain"] * g.profile("eccentric") / 0.001,
                    atol=1e-14,
                )
                np.testing.assert_allclose(
                    state[np.r_[3 * g.bottom + 2, g.pins]], 0.0, atol=1e-14
                )
                f = np.bincount(g.ids.ravel(), local.ravel())
                # Support reactions are conjugate to prescribed coordinates.
                # In DD-FEM these coordinates also move interior nodes via H.
                projected = f if method == "full" else reduced.project(local)
                fixed = g.fixed if method == "full" else reduced.fixed
                load = -projected[fixed[len(g.bottom) : -3]].sum()
                np.testing.assert_allclose(load, row["force_N"], rtol=1e-11)
                np.testing.assert_allclose(energy, row["energy_J"], rtol=1e-11)
                np.testing.assert_allclose(
                    load, projected[fixed[: len(g.bottom)]].sum(), rtol=2e-6
                )
                r = projected[free if method == "full" else reduced.free]
                assert np.linalg.norm(r) / load < 1.01e-8
        e = np.linalg.norm(data["full"] - data["ddfem"], axis=1) / np.linalg.norm(
            data["full"], axis=1
        )
        np.testing.assert_allclose(
            e, [r["displacement"] for r in result["relative_errors"]]
        )
        print(key, "cells per side, max displacement error", max(e))
    print("Material, tangent, continuity, equilibrium and transfer checks passed.")


if __name__ == "__main__":
    check()
