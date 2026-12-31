"""Verify archived trajectory errors, retrain local modes or time a paired sweep."""

import argparse
import csv
import random
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from numba import njit
from threadpoolctl import threadpool_limits

from . import CASES, build, fit
from .problem import OUT, Native
from .training import export, verify_donor

TOL = 2.0e-10


@njit
def scores(u, fine, exact):
    out = np.zeros((len(u), 8))
    for k in range(len(u)):
        for i in range(u.shape[1]):
            for j in range(u.shape[2]):
                a = u[k, i, j]
                f = fine[k, i, j]
                e = exact[k, i, j]
                out[k, 0] += (a - f) ** 2
                out[k, 1] += (a - e) ** 2
                out[k, 2] += f * f
                out[k, 3] += e * e
                out[k, 4] += a
                out[k, 5] = max(a, out[k, 5])
                out[k, 6] = min(a, out[k, 6])
                out[k, 7] = max(e, out[k, 7])
    return out


def evaluate(u, fine, exact):
    if u.shape != fine.shape or u.dtype != np.float64:
        raise ValueError("Expected full time history on the native grid in FP64")
    v = scores(u, fine, exact)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite tracer solution")
    err = np.sqrt(v[:, :2] / v[:, 2:4])
    pooled = np.sqrt(v[:, :2].sum(axis=0) / v[:, 2:4].sum(axis=0))
    return {
        "fine": pooled[0],
        "exact": pooled[1],
        "initial": err[0, 0],
        "final_fine": err[-1, 0],
        "final_exact": err[-1, 1],
        "worst_fine": max(err[:, 0]),
        "worst_exact": max(err[:, 1]),
        "peak_error": max(abs(v[:, 5] / v[:, 7] - 1)),
        "mass_drift": max(abs(v[:, 4] / v[0, 4] - 1)),
        "minimum": min(v[:, 6]),
    }


def measure(case, calls, rows, rounds):
    """The accuracy pass is the first warmup, round zero the second."""
    seed = 670483 if case.name == "long" else 561773
    trials = {key: [] for key in calls}
    for i in range(rounds + 1):
        ids = list(calls)
        random.Random(seed + i).shuffle(ids)
        for key in ids:
            solve, initial = calls[key]
            start = perf_counter()
            output = solve(initial)
            elapsed = perf_counter() - start
            del output
            if i:
                trials[key].append(elapsed)
        if i:
            print(f"Completed paired round {i}/{rounds}", flush=True)
    reference = median(trials["fine-fourier"])
    for row in rows:
        data = trials[row["id"]]
        row.update({f"trial_{i}": t for i, t in enumerate(data, 1)})
        row.update(
            seconds=median(data),
            fastest=min(data),
            slowest=max(data),
            speedup=reference / median(data),
        )


def replay(case, uid=None, *, rounds=0):
    """Rebuild recorded configurations from patch sizes, ranks and error budgets."""
    with (OUT / case.name / "points.csv").open() as stream:
        records = {row["id"]: row for row in csv.DictReader(stream)}
    if uid is not None and uid not in records:
        raise ValueError(f"Unknown configuration {uid}")
    if rounds and uid:
        raise ValueError("Use a full paired sweep for timings")
    verify_donor()
    modes = fit(archived=True)
    fine = Native(case).run(case.field())
    exact = np.stack([case.field(t=t) for t in case.times])
    cache = {} if rounds else None
    inputs, calls, metrics = {}, {}, []
    for key, row in records.items():
        if uid and key != uid:
            continue
        n = int(row["n"])
        if n not in inputs:
            inputs[n] = case.field(n)
        initial = inputs[n]
        model = build(case, modes, row, cache=cache)
        if model.dofs != int(row["dofs"]) or getattr(model, "patches", 0) != int(
            row["patches"]
        ):
            raise ArithmeticError(f"Inconsistent model size for {key}")
        fields = model.run(initial)
        errors = evaluate(fields, fine, exact)
        for metric, value in errors.items():
            if not abs(value - float(row[metric])) < TOL:
                raise ArithmeticError(
                    f"{key} {metric} changed from {row[metric]} to {value}"
                )
        if row["method"] != "coarse" and errors["mass_drift"] > 2.0e-9:
            raise ArithmeticError(f"Excessive tracer mass drift for {key}")
        if row["parent"]:
            parent = row["parent"]
            solve = (
                calls[parent][0]
                if parent in calls
                else build(case, modes, records[parent]).run
            )
            delta = (fields - solve(initial)).reshape(len(fields), -1)
            change = np.linalg.norm(delta, axis=1).max() / np.linalg.norm(initial)
            if not change < float(row["budget"]) + TOL:
                raise ArithmeticError(f"Output budget exceeded for {key}")
            del delta
        del fields
        metrics.append(
            {**{k: row[k] for k in list(row)[:15]}, "dofs": model.dofs, **errors}
        )
        if rounds:
            calls[key] = model.run, initial
        if len(metrics) % 100 == 0:
            print(f"Verified {len(metrics)} configurations", flush=True)
    if not metrics:
        raise ValueError("Missing configurations")
    if rounds:
        del fine, exact
        measure(case, calls, metrics, rounds)
    return metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", choices=[*CASES, "train"])
    select = cli.add_mutually_exclusive_group()
    select.add_argument("--all", action="store_true")
    select.add_argument("--id", help="one configuration from the case points.csv")
    cli.add_argument(
        "--output",
        type=Path,
        help="new CSV for paired timings, or a new directory for train",
    )
    cli.add_argument("--rounds", type=int, default=9)
    cli.add_argument(
        "--verify", action="store_true", help="verify errors without timing"
    )
    args = cli.parse_args()
    if args.output and args.output.exists():
        cli.error("Choose a new output path to preserve the recorded study")
    if args.case == "train":
        if not args.output or args.all or args.id or args.verify:
            cli.error("Use train --output DIRECTORY")
        export(args.output)
        return
    if not (args.all or args.id):
        cli.error("Choose --all or --id CONFIG")
    if args.output and (args.verify or not args.all or args.rounds < 1):
        cli.error("Use --all --output FILE.csv [--rounds N] for a paired timing sweep")
    rows = replay(CASES[args.case], args.id, rounds=args.rounds if args.output else 0)
    if args.output:
        with args.output.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.id:
        r = rows[0]
        print(f"{args.id} native {r['fine']:.8%}, exact {r['exact']:.8%}")
    print(f"{args.case} verified {len(rows)} configurations")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
