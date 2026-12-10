"""Alternating, end-to-end comparison with the same solver optimizations."""

import argparse
import json
from time import perf_counter
import numpy as np
from run_global import (
    Cell,
    Geometry,
    Model,
    FastGlobal,
    TraceFactor,
    OUT,
    DEST as PREVIOUS,
    profile,
    kernel,
    kernels,
    native,
    backend,
    trace_backend,
)
from fast_full import FastFull

DEST = PREVIOUS / "matched"


def errors(u, rows, v, reference):
    result = {
        q: [abs(x[q] / y[q] - 1) for x, y in zip(rows, reference, strict=True)]
        for q in ("force_N", "energy_J")
    }
    result["displacement"] = (
        np.linalg.norm(u - v, axis=1) / np.linalg.norm(v, axis=1)
    ).tolist()
    return result


def measure(n, shifted, repeats, z):
    label = f"shifted_{n}" if shifted else str(n)
    c = Cell()
    g = Geometry(n, c)
    p = profile(g, shifted)
    steps = np.arange(1, 9) * 0.01
    basis = z["face"], z["bubble"]
    w = z["jacobian"]
    timings = {"full": [], "ddfem": []}
    fields, rows, dimensions = {}, {}, {}
    for i in range(repeats):
        for key in list(timings)[:: (-1 if i % 2 else 1)]:
            start = perf_counter()
            m = FastFull(g, c) if key == "full" else FastGlobal(g, c, basis, w)
            setup = perf_counter() - start
            u, r = m.solve(p, steps, tol=1e-8)
            total = perf_counter() - start
            if key in fields:
                np.testing.assert_allclose(u, fields[key], atol=1e-11, rtol=1e-8)
            fields[key], rows[key] = u, r
            dimensions[key] = dict(
                free=len(m.free),
                trace=len(m.trace_indices()),
                points=8 * len(m.material.conn) if key == "full" else len(m.rule.w),
            )
            timings[key].append(
                dict(
                    setup_s=setup,
                    solve_s=total - setup,
                    total_s=total,
                    mixed=isinstance(m.factor, TraceFactor),
                    restart=m.restart,
                )
            )
            print(
                label,
                i,
                key,
                round(total, 4),
                sum(a["iterations"] for a in r),
                m.restart,
                flush=True,
            )
            del m
    ref = PREVIOUS / f"fields_{label}.npz"
    meta = PREVIOUS / "benchmark.json"
    prior = json.loads(meta.read_text()) if meta.exists() else {}
    if ref.exists() and label in prior:
        with np.load(ref) as data:
            reference = data["full"]
        reference_rows = prior[label]["steps"]["full"]
    else:
        reference, reference_rows = Model(g, c).solve(p, steps)
    comparison = {
        "ddfem": {
            "relative_errors": errors(
                fields["ddfem"], rows["ddfem"], fields["full"], rows["full"]
            )
        }
    }
    for key in timings:
        comparison.setdefault(key, {})["vs_original_fem"] = errors(
            fields[key], rows[key], reference, reference_rows
        )
    med = {k: float(np.median([a["total_s"] for a in v])) for k, v in timings.items()}
    np.savez(DEST / f"fields_{label}.npz", **fields, reference=reference)
    return label, dict(
        cells=n,
        shifted=shifted,
        dimensions=dimensions,
        timings=timings,
        median_s=med,
        speedup=med["full"] / med["ddfem"],
        steps=rows,
        reference_steps=reference_rows,
        comparison=comparison,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, nargs="+", default=[4, 6, 10])
    ap.add_argument("--repeats", type=int, default=4)
    args = ap.parse_args()
    if min(args.cells) < 2 or args.repeats < 1:
        ap.error("invalid size or repeats")
    DEST.mkdir(exist_ok=True, parents=True)
    kernel()
    native()
    kernels()
    backend()
    trace_backend()
    z = np.load(OUT / "rules.npz")
    report = {}
    for n, shifted in [(n, False) for n in args.cells] + [(max(args.cells), True)]:
        label, result = measure(n, shifted, args.repeats, z)
        report[label] = result
        (DEST / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
