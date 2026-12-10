"""Compare frozen quadrature rules with a fresh full-order reference."""

import argparse
import json
from time import perf_counter
import numpy as np
from model import Cell, Geometry, PITCH, Model, kernel
from direct import backend
from hyper import native
from condensed import Condensed, kernels
from eqp_fit import DEST

KEYS = ("full", "greedy", "librom", "lp", "hybrid")


def benchmark(n, repeats, archive):
    c = Cell()
    g = Geometry(n, c)
    basis = archive["face"], archive["bubble"]
    weights = {k: archive[k] for k in KEYS[1:]}
    profile = -g.profile("eccentric") / (0.001 * n * PITCH)
    steps = np.arange(1, 9) * 0.01
    runs = {k: [] for k in KEYS}
    states, curves = {}, {}
    for i in range(repeats):
        offset = i % len(KEYS)
        for key in KEYS[offset:] + KEYS[:offset]:
            t = perf_counter()
            m = Model(g, c) if key == "full" else Condensed(g, c, basis, weights[key])
            setup = perf_counter() - t
            u, rows = m.solve(profile, steps)
            elapsed = perf_counter() - t
            if key in states:
                np.testing.assert_allclose(u, states[key], atol=1e-11, rtol=1e-8)
            states[key], curves[key] = u, rows
            runs[key].append(
                dict(setup_s=setup, solve_s=elapsed - setup, total_s=elapsed)
            )
            del m
        print(n, i + 1, [round(runs[k][-1]["total_s"], 4) for k in KEYS], flush=True)
    med = {
        key: float(np.median([r["total_s"] for r in records]))
        for key, records in runs.items()
    }
    results = {}
    for key in KEYS[1:]:
        disp = np.linalg.norm(states[key] - states["full"], axis=1) / np.linalg.norm(
            states["full"], axis=1
        )
        errors = {
            k: [abs(a[k] / b[k] - 1) for a, b in zip(curves[key], curves["full"])]
            for k in ["force_N", "energy_J"]
        }
        errors["displacement"] = disp.tolist()
        results[key] = dict(
            relative_errors=errors,
            speedup_vs_full=med["full"] / med[key],
            speedup_vs_greedy=med["greedy"] / med[key],
        )
    np.savez(DEST / f"fields_{n}.npz", **states)
    return dict(timings=runs, median_total_s=med, steps=curves, comparison=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", type=int, default=[4, 6, 10])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if min(args.cells) < 2 or args.repeats < 1:
        parser.error("invalid cells or repeats")
    kernel()
    native()
    kernels()
    backend()
    archive = np.load(DEST / "rules.npz")
    report = {}
    for n in args.cells:
        report[n] = benchmark(n, args.repeats, archive)
        (DEST / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
