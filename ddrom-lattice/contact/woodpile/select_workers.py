"""Check a complete 8x8 sweep and choose the fastest common worker count."""

import argparse
import csv
import json
import math
from pathlib import Path

COUNTS = (1, 2, 4, 8, 16, 32)


def summarize(data):
    cases = {(r["model"], r["threads"]): r for r in data}
    if len(data) != len(cases) or set(cases) != {
        (model, n) for model in ("fem", "ddfem") for n in COUNTS
    }:
        raise ValueError(
            "Expected one full and one reduced solve for each worker count"
        )
    if len({(r["host"], r["job"]) for r in data}) != 1:
        raise ValueError("The sweep must run on the same host and under one job")
    for r in data:
        if not (
            r["backend"] == "pardiso"
            and r["grid"] == "uniform2"
            and r["pitches"] == 8
            and r["levels"] == [0, 0.025, 0.05]
            and len(r["loads"]) == 3
            and all(map(math.isfinite, r["loads"]))
            and r["coordinates"] == (315562 if r["model"] == "fem" else 31126)
            and 0 < r["online_s"] < math.inf
            and 0 <= r["peak_residual"] < 2.05e-7
            and 0 <= r["load_change"] < 1e-5
            and 0 <= r["displacement_change"] < 1e-5
        ):
            raise ValueError(f"Invalid result for {r['model']}, {r['threads']} workers")
    rows = []
    for n in COUNTS:
        f, d = cases["fem", n], cases["ddfem", n]
        rows.append(
            dict(
                workers=n,
                fem_s=f["online_s"],
                dd_s=d["online_s"],
                combined_s=f["online_s"] + d["online_s"],
                fem_scaling=cases["fem", 1]["online_s"] / f["online_s"],
                dd_scaling=cases["ddfem", 1]["online_s"] / d["online_s"],
                model_speedup=f["online_s"] / d["online_s"],
                curve_error=math.dist(f["loads"], d["loads"]) / math.hypot(*f["loads"]),
                max_load_change=max(f["load_change"], d["load_change"]),
                max_field_change=max(
                    f["displacement_change"], d["displacement_change"]
                ),
                fem_evaluations=f["evaluations"],
                dd_evaluations=d["evaluations"],
            )
        )
    return rows, min(rows, key=lambda row: row["combined_s"])["workers"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.source.read_text())
    rows, workers = summarize(data)
    if args.output:
        with args.output.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(workers)
