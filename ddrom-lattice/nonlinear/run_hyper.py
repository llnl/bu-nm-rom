"""Compare lattice solvers using identical tolerances, loading and output."""

import argparse
import json
from time import perf_counter
import numpy as np
from model import Cell, Geometry, Model, PITCH, OUT, kernel
from direct import backend
from hyper import Hyper, ROOT, native, training_matrix, rules

KEYS = ("full", "ddfem", "hyper")


def fit(c, basis):
    start = perf_counter()
    A = training_matrix(c, basis)
    w = next(rules(A, [208]))
    fit_error = np.linalg.norm(A @ (w - 1)) / np.linalg.norm(A.sum(axis=1))
    np.savez(ROOT / "rule.npz", weights=w, face=basis[0], bubble=basis[1])
    return w, dict(
        time_s=perf_counter() - start,
        relative_fit_error=float(fit_error),
        active=int(np.count_nonzero(w)),
        available=len(w),
        rows=len(A),
    )


def measure(g, c, basis, w, repeats, optimized=False):
    keys = KEYS
    if optimized:
        from condensed import Condensed

        keys = KEYS + ("condensed",)
    profile = -g.profile("eccentric") / (0.001 * g.n * PITCH)
    strains = np.arange(1, 9) * 0.01
    fields, curves, sizes = {}, {}, {}
    times = {key: [] for key in keys}
    for rep in range(repeats):
        shift = rep % len(keys)
        for key in keys[shift:] + keys[:shift]:
            start = perf_counter()
            if key == "condensed":
                m = Condensed(g, c, basis, w)
                trace_size = m.ntrace
            elif key == "hyper":
                m = Hyper(g, c, basis, w)
            else:
                m = Model(g, c, None if key == "full" else basis)
            setup = perf_counter() - start
            u, steps = m.solve(profile, strains)
            total = perf_counter() - start
            sizes[key] = len(m.free)
            times[key].append(dict(setup_s=setup, solve_s=total - setup, total_s=total))
            fields[key], curves[key] = u, steps
            del m
    med = {
        key: {name: float(np.median([t[name] for t in runs])) for name in runs[0]}
        for key, runs in times.items()
    }
    errors = {}
    for key in keys[1:]:
        errors[key] = []
        for i, (full, row) in enumerate(zip(curves["full"], curves[key])):
            ref = fields["full"][i]
            errors[key].append(
                dict(
                    displacement=float(
                        np.linalg.norm(fields[key][i] - ref) / np.linalg.norm(ref)
                    ),
                    reaction=abs(row["force_N"] / full["force_N"] - 1),
                    energy=abs(row["energy_J"] / full["energy_J"] - 1),
                )
            )
    speed = {k: med[k]["total_s"] / med["hyper"]["total_s"] for k in KEYS[:2]}
    extra = {}
    if optimized:
        extra["trace_free_dofs"] = trace_size
        extra["condensed_speedup_vs"] = {
            k: med[k]["total_s"] / med["condensed"]["total_s"] for k in KEYS
        }
    return (
        dict(
            **extra,
            free_dofs=sizes,
            steps=curves,
            timings=times,
            medians=med,
            relative_errors=errors,
            hyper_speedup_vs=speed,
            peak_shortening_fraction=float(strains[-1] * profile.max()),
        ),
        fields,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", type=int, nargs="+", default=[4, 6, 10])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--fit",
        action="store_true",
        help="refit using the existing POD basis and eight-cell snapshots",
    )
    parser.add_argument(
        "--condensed",
        action="store_true",
        help="include direct-gradient solver with condensed preconditioner",
    )
    args = parser.parse_args()
    dest = ROOT
    if args.condensed:
        if args.fit:
            parser.error("use the frozen quadrature and basis for this comparison")
        from condensed import kernels

        kernels()
        dest = ROOT / "condensed"
        dest.mkdir(parents=True, exist_ok=True)
    if args.repeats < 1 or min(args.cells) < 2:
        parser.error("positive repeats and at least two cells per side required")
    ROOT.mkdir(exist_ok=True)
    c = Cell()
    kernel()
    native()
    backend()
    if args.fit:
        archive = np.load(OUT / "basis.npz")
        basis = archive["face"], archive["bubble"]
        w, meta = fit(c, basis)
        (ROOT / "fit.json").write_text(json.dumps(meta, indent=2) + "\n")
    else:
        archive = np.load(ROOT / "rule.npz")
        basis = archive["face"], archive["bubble"]
        w = archive["weights"]
        meta = json.loads((ROOT / "fit.json").read_text())
    print(meta, flush=True)
    report = dict(fit=meta, tests={})
    for n in args.cells:
        result, fields = measure(
            Geometry(n, c), c, basis, w, args.repeats, args.condensed
        )
        report["tests"][n] = result
        np.savez(dest / f"fields_{n}.npz", **fields)
        (dest / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            n,
            result["medians"],
            result.get("condensed_speedup_vs", result["hyper_speedup_vs"]),
            result["relative_errors"]["condensed" if args.condensed else "hyper"][-1],
            flush=True,
        )


if __name__ == "__main__":
    main()
