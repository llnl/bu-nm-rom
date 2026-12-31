"""Recompute 10% gates and check both independent timing series without a stopwatch."""

import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parent / "results"
SIZES = {"single": (581, 45, 12), "eight": (588, 52, 14), "long": (287, 52, 8)}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def samples(path, ids, rounds):
    times = {name: [None] * rounds for name in ids}
    positions = set()
    for row in read(path):
        trial, position = int(row["trial"]), int(row["position"])
        series, value = times[row["id"]], float(row["seconds"])
        assert 1 <= trial <= rounds and series[trial - 1] is None
        assert position > 0 and (trial, position) not in positions
        assert isfinite(value) and value > 0
        series[trial - 1] = value
        positions.add((trial, position))
    assert all(None not in series for series in times.values())
    return times


def front(rows, field):
    eligible = [p for p in rows if float(p[field]) <= 0.1]
    def dominates(a, b):
        x, y = float(a["seconds"]), float(a[field])
        u, v = float(b["seconds"]), float(b[field])
        return x <= u and y <= v and (x < u or y < v)
    return [p for p in eligible if not any(dominates(q, p) for q in eligible)]


def audit(folder):
    if not __debug__:
        raise RuntimeError("Verification requires enabled assertions")
    size, ncoarse, nfront = SIZES[folder.name]
    records = read(folder / "points.csv")
    by = {p["id"]: p for p in records}
    meta = json.loads((folder / "campaign.json").read_text())
    assert len(records) == len(by) == size == meta["counts"]["retained"]
    assert meta["global_training_runs"] == 0
    assert meta["trials"] == 9 and meta["confirmation"]["trials"] == 31
    assert all(p["num_threads"] == 1 for d in (meta, meta["confirmation"]) for p in d["pools"])
    primary = samples(folder / "timings.csv", by, 9)
    baseline = median(primary["fine-fourier"])
    for key, row in by.items():
        series = primary[key]
        assert series == [float(row[f"trial_{i}"]) for i in range(1, 10)]
        quantities = median(series), min(series), max(series), baseline / median(series)
        assert quantities == tuple(float(row[f]) for f in ("seconds", "fastest", "slowest", "speedup"))
        for field in ("fine", "exact"):
            assert isfinite(float(row[field])) and float(row[field]) >= 0
        if row["parent"]:
            assert row["parent"] in by and float(row["max_change"]) < float(row["budget"]) + 2e-10

    pairs = read(folder / "confirmation/results.csv")
    repeat_ids = {r[k] for r in pairs for k in ("candidate", "control")}
    # Extra entries in the repeat stream include comparisons outside this report.
    raw = folder / "confirmation/timings.csv"
    ids = {p["id"] for p in read(raw)}
    assert repeat_ids <= ids <= by.keys()
    repeats = samples(raw, ids, 31)
    for row in pairs:
        a, b = repeats[row["candidate"]], repeats[row["control"]]
        wins = sum(x < y for x, y in zip(a, b, strict=True))
        assert wins == int(row["wins"]) and int(row["trials"]) == 31
        assert (median(a), median(b)) == (float(row["candidate_s"]), float(row["control_s"]))
        assert str(median(a) < median(b) and wins >= 16) == row["confirmed_faster"]

    controls = [p for p in records if p["method"] == "coarse"]
    assert len(controls) == ncoarse
    review = [r for r in read(folder / "review.csv") if r["method"] == "lspg-pod"]
    checks = {(r["scope"], r["field"], r["control"]): r for r in review}
    assert len(review) == len(checks) == 4 * nfront
    for field in ("fine", "exact"):
        boundary = front(controls, field)
        assert len(boundary) == nfront
        for scope in ("layered", "combined"):
            pod = [p for p in records if p["method"] == "lspg-pod"
                   and (scope == "combined" or p["variant"] == scope)]
            for c in boundary:
                faster = [p for p in pod if float(p[field]) < float(c[field])
                          and float(p["seconds"]) < float(c["seconds"])]
                assert faster, (field, c["id"])
                best = min(faster, key=lambda p: (float(p["seconds"]), float(p[field]), p["id"]))
                r = checks[scope, field, c["id"]]
                assert r["witness"] == best["id"] and r["verified"] == "True"
                a, b = repeats[best["id"]], repeats[c["id"]]
                wins = sum(x < y for x, y in zip(a, b, strict=True))
                assert median(a) < median(b) and wins == int(r["wins"]) >= 16
                assert (median(a), median(b)) == (float(r["repeat_candidate_s"]), float(r["repeat_control_s"]))
        print(folder.name, field, nfront, "coarse points covered and confirmed by mixed POD")


if __name__ == "__main__":
    for case in SIZES:
        audit(RESULTS / case)
