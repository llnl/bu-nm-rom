"""Check condensation, all full nodal equations, and the DD-FEM equilibria."""

import json
import numpy as np
from run_matched import Cell, Geometry, FastFull, Model, DEST, OUT, errors, profile
from model import Factor, Material, PITCH
from check_eqp import audit_cases


def check_condensation(c):
    g = Geometry(3, c)
    ref = Model(g, c)
    fast = FastFull(g, c)
    fast.factor = Factor(fast.trace_matrix)
    rng = np.random.default_rng(17)
    b = rng.normal(size=len(g.fixed))
    np.testing.assert_allclose(
        fast.coupling @ b, ref.coupling @ b, rtol=1e-10, atol=1e-7
    )
    for _ in range(3):
        rhs = rng.normal(size=len(ref.free))
        v = ref.lu(rhs)
        assert np.linalg.norm(fast.lu(rhs) - v) < 1e-9 * np.linalg.norm(v)


def check():
    c = Cell()
    check_condensation(c)
    mat = Material(c)
    report = json.loads((DEST / "benchmark.json").read_text())
    z = np.load(OUT / "rules.npz")
    weights = dict(face=z["face"], bubble=z["bubble"], ddfem=z["jacobian"])

    def drive(g, r):
        return -g.n * PITCH * profile(g, r["shifted"])

    for label, r in report.items():
        g = Geometry(r["cells"], c)
        free = np.setdiff1d(np.arange(g.size), g.fixed)
        assert r["dimensions"]["full"]["free"] == len(free)
        assert r["dimensions"]["full"]["points"] == 448
        assert r["dimensions"]["ddfem"]["points"] == 178
        with np.load(DEST / f"fields_{label}.npz") as fields:
            u = fields["full"]
            assert len(u) == 8
            for a, row in zip(u, r["steps"]["full"], strict=True):
                np.testing.assert_allclose(
                    a[3 * g.top + 2], row["strain"] * drive(g, r), atol=1e-13
                )
                np.testing.assert_allclose(
                    a[np.r_[3 * g.bottom + 2, g.pins]], 0, atol=1e-13
                )
                e, f, j = mat(a[g.ids])
                assert j > 0
                force = np.bincount(g.ids.ravel(), f.ravel(), minlength=g.size)
                load = -force[3 * g.top + 2].sum()
                np.testing.assert_allclose(
                    [e, load, j],
                    [row["energy_J"], row["force_N"], row["min_J"]],
                    rtol=1e-10,
                )
                np.testing.assert_allclose(
                    load, force[3 * g.bottom + 2].sum(), rtol=2e-6
                )
                assert np.linalg.norm(force[free]) / load < 1.01e-8
            for key in ("full", "ddfem"):
                err = errors(
                    fields[key],
                    r["steps"][key],
                    fields["reference"],
                    r["reference_steps"],
                )
                for q, v in err.items():
                    np.testing.assert_allclose(
                        v, r["comparison"][key]["vs_original_fem"][q]
                    )
                    if key == "full":
                        assert max(v) < 2e-6
            delta = errors(fields["ddfem"], r["steps"]["ddfem"], u, r["steps"]["full"])
            for q, v in delta.items():
                np.testing.assert_allclose(
                    v, r["comparison"]["ddfem"]["relative_errors"][q]
                )
            for key, runs in r["timings"].items():
                np.testing.assert_allclose(
                    np.median([t["total_s"] for t in runs]), r["median_s"][key]
                )
                assert all(not t["restart"] for t in runs)
            assert {t["mixed"] for runs in r["timings"].values() for t in runs} in (
                {True},
                {False},
            )
            np.testing.assert_allclose(
                r["speedup"], r["median_s"]["full"] / r["median_s"]["ddfem"]
            )
    audit_cases(c, mat, weights, report, DEST, ["ddfem"], drive)


if __name__ == "__main__":
    check()
