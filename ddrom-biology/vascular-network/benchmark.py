"""Train once and compare four solvers on the same grid and time schedule."""

import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from vascular_flow import Solver, balance, errors, pulse, train, tree


def main():
    out = Path("runs")
    out.mkdir(exist_ok=True)
    net, n, dt = tree(), 256, 1 / 160
    times = np.arange(1, 481) * dt
    drive = pulse(times)
    start = perf_counter()
    B, rule = train(n)
    report = {
        "vessels": len(net.area),
        "cells_per_vessel": n,
        "steps": len(times),
        "dt": dt,
        "saved_every": 4,
        "interior_modes": B.shape[1] - 2,
        "training_seconds": perf_counter() - start,
        "samples": len(rule[0]),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "python": platform.python_version(),
        "models": {},
    }
    previous = train(n, 10, 36)
    rows = report["models"]
    models = {}
    for name, args in [
        ("FEM", ()),
        ("HR10", previous),
        ("DD", (B,)),
        ("HR", (B, rule)),
    ]:
        start = perf_counter()
        solver = Solver(net, n, dt, *args)
        rows[name] = {
            "unknowns": solver.size,
            "setup_seconds": perf_counter() - start,
            "seconds": [],
        }
        models[name] = solver
        rows[name]["samples"] = len(args[1][0]) if len(args) == 2 else n + 1
        rows[name]["interior_modes"] = args[0].shape[1] - 2 if args else None
        solver.run(drive[:16], 4)
    names = list(models)
    data = {}
    for rep in range(12):
        offset = rep % len(names)
        for name in names[offset:] + names[:offset]:
            start = perf_counter()
            result = models[name].run(drive, 4)
            rows[name]["seconds"].append(perf_counter() - start)
            if rep == 0:
                data[name] = result
            else:
                for x, y in zip(result, data[name]):
                    np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
            del result
    Q, P = data["FEM"]
    for name, row in rows.items():
        q, p = data[name]
        row["median"] = float(np.median(row["seconds"]))
        row["speedup"] = rows["FEM"]["median"] / row["median"]
        row["max_fork_imbalance"] = float(balance(q))
        assert row["max_fork_imbalance"] < 1e-10
        row["errors"] = errors(net, data["FEM"], data[name])
        assert max(row["errors"].values()) < 0.01
    q, p = data["HR"]
    np.savez(
        out / "fields.npz",
        Q=Q,
        P=P,
        q=q,
        p=p,
        times=times[3::4],
        curves=net.curves,
        area=net.area,
    )
    np.savez(out / "basis.npz", B=B, ids=rule[0], weights=rule[1])
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
