"""Audit the frozen rules and independently integrate all saved equilibria."""

import json
import numpy as np
from scipy.optimize import linprog
from model import Cell, Geometry, Material
from hyper import Hyper, ROOT, training_matrix
from eqp_fit import DEST, vertex, certify
from run_eqp import KEYS


def verify_rules(c, z):
    A = training_matrix(c, (z["face"], z["bubble"]))
    original = np.load(ROOT / "rule.npz")
    for name in ["face", "bubble"]:
        np.testing.assert_array_equal(z[name], original[name])
    np.testing.assert_array_equal(z["greedy"], original["weights"])
    meta = json.loads((DEST / "training.json").read_text())
    for key in KEYS[1:]:
        w = z[key]
        assert w.shape == (A.shape[1],) and np.isfinite(w).all() and np.min(w) >= 0
        assert np.count_nonzero(w) == meta["rules"][key]["samples"]
        np.testing.assert_allclose(
            abs(A @ (w - 1)).max(),
            meta["rules"][key]["max_force_component"],
            atol=1e-10,
        )
    certify(A, z["lp"], 0.004, 0.004)
    certify(A, z["hybrid"], 0.01, 1.0e-5)
    seed = z["librom"]
    target = seed * (1 - 1e-5) / seed.mean()
    assert np.all(abs(z["hybrid"] - target) <= 0.001 * target + 1e-11)
    # Cross-check the LP objective against an independent general-purpose solve.
    test = A[::1000, :20].copy()
    test /= max(1.0, abs(test.sum(axis=1)).max())
    d = 0.004
    lp = vertex(test, d)
    B = np.vstack([test, np.ones((1, len(lp))) / len(lp)])
    b = B.sum(axis=1)
    ref = linprog(
        np.ones(len(lp)),
        A_ub=np.vstack((B, -B)),
        b_ub=np.r_[b + d, d - b],
        method="highs",
    )
    assert ref.success
    np.testing.assert_allclose(lp.sum(), ref.fun, atol=1e-8)


def check():
    c = Cell()
    mat = Material(c)
    z = np.load(DEST / "rules.npz")
    verify_rules(c, z)
    report = json.loads((DEST / "benchmark.json").read_text())
    audit_cases(c, mat, z, report, DEST, KEYS[1:])


def audit_cases(c, mat, z, report, dest, keys, load_profile=None):
    audit = {}
    for n, r in report.items():
        g = Geometry(int(r.get("cells", n)), c)
        drive = (
            g.profile("eccentric") / 0.001
            if load_profile is None
            else load_profile(g, r)
        )
        arrays = np.load(dest / f"fields_{n}.npz")
        full = arrays["full"]
        audit[n] = {}
        for key in keys:
            # Use the independent nodal kernel, not the timed gradient implementation.
            m = Hyper(g, c, (z["face"], z["bubble"]), z[key])
            states = arrays[key]
            checks = []
            for i, (u, row) in enumerate(zip(states, r["steps"][key], strict=True)):
                np.testing.assert_allclose(
                    u[3 * g.top + 2],
                    drive * row["strain"],
                    atol=1e-13,
                )
                np.testing.assert_allclose(
                    u[np.r_[3 * g.bottom + 2, g.pins]], 0, atol=1e-13
                )
                local = u[g.ids]
                ec, fc, j = m.rule(local)
                lin = local @ c.k
                f = m.project(lin + fc)
                force = -f[m.fixed[len(g.bottom) : -3]].sum()
                np.testing.assert_allclose(force, row["force_N"], rtol=1e-9)
                np.testing.assert_allclose(
                    f[m.fixed[: len(g.bottom)]].sum(), force, rtol=2e-6
                )
                np.testing.assert_allclose(
                    ec + 0.5 * (lin * local).sum(), row["energy_J"], rtol=1e-9
                )
                np.testing.assert_allclose(j, row["min_J"], rtol=1e-10)
                residual = np.linalg.norm(f[m.free]) / force
                assert residual < 1.01e-8
                en, ff, jmin = mat(local)
                assert 0 < jmin <= j + 1e-11
                ref = r["steps"]["full"][i]
                err = r["comparison"][key]["relative_errors"]
                np.testing.assert_allclose(
                    np.linalg.norm(u - full[i]) / np.linalg.norm(full[i]),
                    err["displacement"][i],
                )
                checks.append(
                    dict(
                        min_all_J=jmin,
                        sampled_residual=float(residual),
                        all_point_energy_error=abs(en / ref["energy_J"] - 1),
                        all_point_projected_residual=float(
                            np.linalg.norm(m.project(ff)[m.free]) / force
                        ),
                    )
                )
            audit[n][key] = checks
            print(
                n,
                key,
                "min J",
                min(x["min_all_J"] for x in checks),
                "peak sampled residual",
                max(x["sampled_residual"] for x in checks),
                flush=True,
            )
    (dest / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    check()
