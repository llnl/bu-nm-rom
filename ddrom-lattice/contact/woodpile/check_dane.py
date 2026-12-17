"""Recompute the published Dane metrics using only the saved numerical tables."""

import csv
import json
import math
from pathlib import Path
import sys

from select_workers import summarize


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/dane"


def read(name):
    return json.loads((DATA / name).read_text())


def table(name):
    with (DATA / name).open(newline="") as src:
        return list(csv.DictReader(src))


def close(x, y):
    assert math.isclose(float(x), float(y), rel_tol=1e-9, abs_tol=1e-12), (x, y)


def sweep():
    rows, n = summarize(read("scaling.json"))
    assert n == 32
    for row, saved in zip(rows, table("scaling.csv"), strict=True):
        for key, value in row.items():
            close(value, saved[key])
    for file in ("scaling.json", "scaling2.json"):
        records = read(file)
        for model in ("fem", "ddfem"):
            batch = [r for r in records if r["model"] == model]
            base = next(r for r in batch if r["threads"] == 1)
            assert {1, 8} <= {r["threads"] for r in batch}
            for r in batch:
                close(base["online_s"] / r["online_s"], r["speedup"])
                close(
                    math.dist(r["loads"], base["loads"]) / math.hypot(*base["loads"]),
                    r["load_change"],
                )
    print(f"Verified the scaling tables. Selected {n} cores for both trajectories.")


def compression():
    a = read("contact.json")
    v = read("validation.json")
    levels = json.loads((ROOT / "schedule.json").read_text())["requested_strains"]
    rows = table("independent.csv")
    assert len(rows) == 20 and levels[-1] == 0.5
    for level, row, state in zip(levels, rows, a["matched"], strict=True):
        close(row["strain"], level)
        close(state["strain"], level)
        for key, other in [
            ("full_N", "fem_N"),
            ("dd_N", "ddfem_N"),
            ("full_cumulative_seconds", "fem_s"),
            ("dd_cumulative_seconds", "ddfem_s"),
        ]:
            close(row[key], state[other])
        if level:
            close(row["displacement_error"], state["displacement_relative_error"])
        assert 0 <= float(row["full_reassembled_residual"]) < 2.05e-7
        assert min(float(row[k]) for k in ["full_min_J_bound", "dd_min_J_bound"]) > 0

    f, d = ([float(row[k]) for row in rows] for k in ("full_N", "dd_N"))
    error = math.dist(f, d) / math.hypot(*f)
    speed = float(rows[-1]["full_cumulative_seconds"]) / float(
        rows[-1]["dd_cumulative_seconds"]
    )
    close(speed, v["speedup"])
    close(speed, a["metrics"]["speedup"])
    close(error, v["relative_load_curve_error"])
    close(error, a["metrics"]["curve_error"])
    close(rows[-1]["displacement_error"], v["final_displacement_error"])
    close(
        max(r["equilibrium_residual"] for r in a["checks"]),
        v["dd_peak_projected_residual"],
    )
    assert v["dd_peak_projected_residual"] < 2.05e-7
    assert sum(r["added"] > 0 for r in a["checks"]) == v["updates"] == 8
    assert a["metrics"]["first_pairs"] == [[3, 5]]
    assert a["metrics"]["onset"] == v["dd_onset"]
    for model, label in [("fem", "full"), ("rom", "dd")]:
        assert a[model]["surface_intersections"] == v[label + "_intersections"] == 0
        assert a[model]["layer_pairs_at_last_load"] == [[1, 3], [3, 5]]
        lo, hi = v[label + "_onset"]
        assert 0 < hi - lo <= 0.001250000001
        assert (
            a[model]["first_contact_bracket"][0]
            <= lo
            < hi
            <= a[model]["first_contact_bracket"][1]
        )
    close(v["full_onset"][1], v["dd_onset"][0])
    print(
        f"Verified {len(rows)} load levels, {speed:.2f}x speed-up and {error:.3%} load-curve error."
    )


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable Python assertions for these checks.")
    sweep()
    compression()
