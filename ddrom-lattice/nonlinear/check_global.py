"""Audit load paths, fallback behavior and agreement with the double solver."""

import json
import numpy as np
from run_global import (
    SOLVERS,
    OUT,
    DEST,
    Cell,
    Geometry,
    profile,
    Condensed,
    FastGlobal,
)
from model import Material, PITCH
from check_eqp import audit_cases


def check_paths(c, z):
    g = Geometry(3, c)
    args = (g, c, (z["face"], z["bubble"]), z["jacobian"])
    p = profile(g, True)
    path = [0.01, 0.02, 0.025, 0.03, 0.035, 0.03]
    ref, _ = Condensed(*args).solve(p, path)
    fast = FastGlobal(*args)
    u, _ = fast.solve(p, path)
    assert not fast.restart
    assert np.linalg.norm(u - ref) / np.linalg.norm(ref) < 2e-6
    # Force the first predictor to fail, and check the double restart.
    evaluate = fast.evaluate

    def fail_once(a):
        fast.evaluate = evaluate
        return np.inf, None, None

    fast.evaluate = fail_once
    restarted, _ = fast.solve(p, iter(path))
    assert fast.restart
    np.testing.assert_allclose(restarted, ref, atol=1e-11, rtol=1e-8)


def check():
    c = Cell()
    z = np.load(OUT / "rules.npz")
    assert np.count_nonzero(z["jacobian"]) == 178
    check_paths(c, z)
    report = json.loads((DEST / "benchmark.json").read_text())
    keys = list(SOLVERS)[1:]
    weights = {k: z["jacobian"] for k in keys}
    weights.update(face=z["face"], bubble=z["bubble"])
    for n, r in report.items():
        with np.load(DEST / f"fields_{n}.npz") as fields:
            base = fields["baseline"]
            for k in keys:
                data = r["comparison"][k]
                assert len(r["steps"][k]) == len(base) == 8
                diff = np.linalg.norm(fields[k] - base, axis=1) / np.linalg.norm(
                    base, axis=1
                )
                np.testing.assert_allclose(diff, data["change_vs_baseline"])
                assert max(diff) < 2e-6
                for q in ("energy_J", "force_N"):
                    vals = np.array([row[q] for row in r["steps"][k]])
                    ref = np.array([row[q] for row in r["steps"]["full"]])
                    old = np.array([row[q] for row in r["steps"]["baseline"]])
                    np.testing.assert_allclose(
                        abs(vals / ref - 1), data["relative_errors"][q]
                    )
                    np.testing.assert_allclose(vals, old, rtol=2e-6)
                assert all(row["relative_residual"] < 1e-8 for row in r["steps"][k])
    audit_cases(
        c,
        Material(c),
        weights,
        report,
        DEST,
        keys,
        lambda g, r: -g.n * PITCH * profile(g, r["shifted"]),
    )


if __name__ == "__main__":
    check()
