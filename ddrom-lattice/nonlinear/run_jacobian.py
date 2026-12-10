"""Matched timing and an independent shifted-load test of four EQP rules."""

import argparse
import json
from time import perf_counter
import numpy as np
from model import Cell, Geometry, PITCH, Model, kernel
from condensed import Condensed, kernels
from hyper import native
from direct import backend
from jacobian_eqp import DEST, OUT

KEYS = ("librom", "jacobian", "force_only", "work_only")


def profile(g, shifted):
    if not shifted:
        return -g.profile("eccentric") / (0.001 * g.n * PITCH)
    x, y = (g.xyz[g.top, :2] / (g.n * PITCH)).T
    return 0.6 + 0.9 * np.exp(-((x - 0.35) ** 2 + (y - 0.64) ** 2) / 0.065)


def measure(n, z, repeats, shifted=False):
    c = Cell()
    g = Geometry(n, c)
    p = profile(g, shifted)
    steps = np.arange(1, 9) * 0.01
    basis = z["face"], z["bubble"]
    weights = {k: z[k] for k in KEYS}
    fields, curves = {}, {}
    if shifted:
        fields["full"], curves["full"] = Model(g, c).solve(p, steps)
    else:
        with np.load(DEST / f"fields_{n}.npz") as source:
            fields["full"] = source["full"]
        curves["full"] = json.loads((DEST / "benchmark.json").read_text())[str(n)][
            "steps"
        ]["full"]
    runs = {k: [] for k in KEYS}
    for i in range(repeats):
        offset = i % len(KEYS)
        for key in KEYS[offset:] + KEYS[:offset]:
            t = perf_counter()
            m = Condensed(g, c, basis, weights[key])
            setup = perf_counter() - t
            u, rows = m.solve(p, steps)
            elapsed = perf_counter() - t
            if key in fields:
                np.testing.assert_allclose(u, fields[key], atol=1e-11, rtol=1e-8)
            runs[key].append(
                dict(setup_s=setup, solve_s=elapsed - setup, total_s=elapsed)
            )
            fields[key], curves[key] = u, rows
            del m
        print(
            n,
            shifted,
            i + 1,
            [round(runs[k][-1]["total_s"], 4) for k in KEYS],
            flush=True,
        )
    results = {}
    for k in KEYS:
        err = np.linalg.norm(fields[k] - fields["full"], axis=1) / np.linalg.norm(
            fields["full"], axis=1
        )
        metrics = {
            q: [abs(a[q] / b[q] - 1) for a, b in zip(curves[k], curves["full"])]
            for q in ("force_N", "energy_J")
        }
        metrics["displacement"] = err.tolist()
        count = int(np.count_nonzero(weights[k]))
        results[k] = dict(
            points=count,
            point_evaluations=count
            * n**3
            * sum(row["evaluations"] for row in curves[k]),
            median_s=float(np.median([t["total_s"] for t in runs[k]])),
            relative_errors=metrics,
        )
    label = f"shifted_{n}" if shifted else str(n)
    np.savez(OUT / f"fields_{label}.npz", **fields)
    return dict(
        cells=n, shifted=shifted, timings=runs, steps=curves, comparison=results
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=int, nargs="+", default=[4, 6, 10])
    ap.add_argument("--repeats", type=int, default=4)
    args = ap.parse_args()
    if args.repeats < 1 or min(args.cells) < 2:
        ap.error("positive repeats and at least two cells per axis required")
    kernel()
    native()
    kernels()
    backend()
    z = np.load(OUT / "rules.npz")
    report = {}
    for n in args.cells:
        report[str(n)] = measure(n, z, args.repeats)
        (OUT / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    n = max(args.cells)
    report[f"shifted_{n}"] = measure(n, z, 1, True)
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
