"""Refresh the full FEM timing and compare directly in alternating run order."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from blocks import pairs
from continuation import solve
from fast import Fast, lib
from leaf import geometry
from optimized import trajectory
from packed import Packed
from tissue import Model, error
from verify import validate


def main():
    mask, p, _ = geometry()
    w = np.load("density_rules.npz")["adaptive"]
    T = np.load("rotation_basis.npz")["T"]
    ref = np.load("optimized.npz")["full"]
    models = {}
    report = {}
    for k in ("full", "adaptive"):
        start = perf_counter()
        M = Model(len(mask), mask=mask) if k == "full" else Model(len(mask), T, 6, mask)
        plan = Fast(M) if k == "full" else Packed(M, w)
        if k == "adaptive" and lib and hasattr(lib, "create_ordered"):
            pairs(plan)
        models[k] = M, plan
        report[k] = dict(setup=perf_counter() - start, runs=[])
    for i in range(3):
        for k in (("full", "adaptive") if i % 2 == 0 else ("adaptive", "full")):
            M, plan = models[k]
            u, r = trajectory(M, plan, p) if k == "full" else solve(M, plan, p, 3)
            assert all(step["residual"] < 1.0e-9 for step in r["steps"])
            r["errors"] = [error(a, b) for a, b in zip(ref, u)]
            if k == "full":
                assert max(r["errors"]) < 1.0e-7
            if i == 0:
                r["min_det"] = [validate(v, M.centers) for v in u]
            report[k]["runs"].append(r)
            print(i, k, r["seconds"], r["errors"][-1], flush=True)
    for row in report.values():
        row["median"] = float(np.median([r["seconds"] for r in row["runs"]]))
    report["speedup"] = report["full"]["median"] / report["adaptive"]["median"]
    print(report["speedup"])
    Path("speed_full.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
