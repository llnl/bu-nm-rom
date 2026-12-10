"""Compare trace preconditioners and continuation with a fresh full FEM solve."""

import argparse
import json
from time import perf_counter
import numpy as np
from run_jacobian import (
    Cell,
    Geometry,
    Model,
    Condensed,
    profile,
    OUT,
    kernel,
    native,
    kernels,
    backend,
)
from fast_global import FastGlobal, Recycled, TraceFactor, trace_backend

DEST = OUT / "global"
SOLVERS = dict(full=Model, baseline=Condensed, recycled=Recycled, optimized=FastGlobal)


def measure(n, shifted, repeats, z):
    c = Cell()
    g = Geometry(n, c)
    p = profile(g, shifted)
    steps = np.arange(1, 9) * 0.01
    args = ((z["face"], z["bubble"]), z["jacobian"])
    timings = {k: [] for k in SOLVERS}
    fields, rows = {}, {}
    keys = list(SOLVERS)
    for i in range(repeats):
        offset = i % len(keys)
        for key in keys[offset:] + keys[:offset]:
            start = perf_counter()
            m = SOLVERS[key](g, c, *(() if key == "full" else args))
            setup = perf_counter() - start
            u, r = m.solve(p, steps)
            elapsed = perf_counter() - start
            if key in fields:
                np.testing.assert_allclose(u, fields[key], rtol=1e-8, atol=1e-11)
            fields[key], rows[key] = u, r
            timings[key].append(
                dict(
                    setup_s=setup,
                    solve_s=elapsed - setup,
                    total_s=elapsed,
                    mixed=isinstance(getattr(m, "factor", None), TraceFactor),
                    restart=getattr(m, "restart", False),
                )
            )
            print(
                n,
                shifted,
                i,
                key,
                round(elapsed, 4),
                sum(row["iterations"] for row in r),
                flush=True,
            )
            del m
    med = {k: float(np.median([a["total_s"] for a in v])) for k, v in timings.items()}

    def rel(u, v):
        return (np.linalg.norm(u - v, axis=1) / np.linalg.norm(v, axis=1)).tolist()

    comparison = {}
    for k in keys[1:]:
        err = {
            q: [
                abs(a[q] / b[q] - 1) for a, b in zip(rows[k], rows["full"], strict=True)
            ]
            for q in ["force_N", "energy_J"]
        }
        err["displacement"] = rel(fields[k], fields["full"])
        comparison[k] = dict(
            relative_errors=err,
            change_vs_baseline=rel(fields[k], fields["baseline"]),
            speedup_vs_full=med["full"] / med[k],
            speedup_vs_baseline=med["baseline"] / med[k],
        )
    label = f"shifted_{n}" if shifted else str(n)
    np.savez(DEST / f"fields_{label}.npz", **fields)
    return label, dict(
        cells=n,
        shifted=shifted,
        timings=timings,
        median_s=med,
        steps=rows,
        comparison=comparison,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, nargs="+", default=[4, 6, 10])
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    if min(args.cells) < 2 or args.repeats < 1:
        ap.error("invalid size or repeats")
    DEST.mkdir(exist_ok=True)
    kernel()
    native()
    kernels()
    backend()
    trace_backend()
    z = np.load(OUT / "rules.npz")
    report = {}
    for n, shifted in [(n, False) for n in args.cells] + [(max(args.cells), True)]:
        label, result = measure(n, shifted, 1 if shifted else args.repeats, z)
        report[label] = result
        (DEST / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
