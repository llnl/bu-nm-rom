"""Interleaved cold trajectories, with identical field reconstruction and residual checks."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from blocks import pairs
from continuation import solve
from fast import Fast, lib
from leaf import geometry
from local import Local
from optimized import trajectory
from packed import Packed, native
from tissue import Model, error
from verify import compare


def run(repeats=5):
    mask, p, _ = geometry()
    w = np.load("density_rules.npz")["adaptive"]
    T = np.load("rotation_basis.npz")["T"]
    keys = ["baseline", "optimized", "all_fast", "predictor", "all"]
    report = dict(
        accelerate=bool(lib),
        packed_native=bool(native),
        points=int(np.count_nonzero(w)),
    )
    models = {}
    for k in keys:
        start = perf_counter()
        m = Model(len(mask), T, 6, mask)
        plan = (
            Fast(m)
            if k.startswith("all")
            else (Packed(m, w) if k == "optimized" else Local(m, w))
        )
        if k in ("optimized", "all_fast") and lib and hasattr(lib, "create_ordered"):
            pairs(plan)
        models[k] = m, plan
        report[k] = dict(setup=perf_counter() - start, runs=[])
    states = {}
    for i in range(repeats):
        for k in keys[i % len(keys) :] + keys[: i % len(keys)]:
            m, plan = models[k]
            if k in ("baseline", "all"):
                v, r = trajectory(m, plan, p)
            else:
                v, r = solve(m, plan, p, 3)
            if k in states:
                assert max(error(a, b) for a, b in zip(states[k], v)) < 1e-7
            assert all(s["residual"] < 1e-9 for s in r["steps"])
            states[k] = v
            report[k]["runs"].append(r)
            print(k, i, round(r["seconds"], 4), flush=True)
    for k in keys:
        row = report[k]
        row["median"] = float(np.median([r["seconds"] for r in row["runs"]]))
        row["errors"] = compare(states[k])
        ref = states["all" if k.startswith("all") else "baseline"]
        row["max_change"] = max(error(a, b) for a, b in zip(ref, states[k]))
        assert row["max_change"] < 1e-7
        print(k, row["median"], row["max_change"], row["errors"][-1], flush=True)
    Path("speed_results.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez("speed_fields.npz", U=states["optimized"])


if __name__ == "__main__":
    run()
