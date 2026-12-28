"""Strict time and error comparisons for every non-dominated coarse metric point."""
from collections import Counter
import math
from statistics import median

FAMILIES = ("pod", "autoencoder")


def front(rows, metric):
    return [row for row in rows if not any(
        other["seconds"] <= row["seconds"] and other[metric] <= row[metric]
        and (other["seconds"] < row["seconds"] or other[metric] < row[metric])
        for other in rows
    )]


def pareto(rows, metrics, coarse_ids):
    """Witnesses may differ by metric and mesh, but a family must pass on its own."""
    controls = [r for r in rows if r["method"] == "coarse"]
    if Counter(r["id"] for r in controls) != Counter(coarse_ids):
        raise ValueError("A coarse control is missing or duplicated")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate measurement ID")
    for r in rows:
        if not (0 < r["min_seconds"] <= r["seconds"] <= r["max_seconds"] < math.inf
                and r["seconds"] == median([r[k] for k in ("t1", "t2", "t3")])
                and all(0. <= r[m] < math.inf for m in metrics)):
            raise ValueError(f"Invalid timings or physical errors for {r['id']}")
    results = []
    for metric in metrics:
        for coarse in front(controls, metric):
            row = dict(metric=metric, coarse=coarse["id"], coarse_error=coarse[metric],
                       coarse_seconds=coarse["seconds"], coarse_min_seconds=coarse["min_seconds"])
            for family in FAMILIES:
                better = [r for r in rows if r["method"] == family
                          and r["seconds"] < coarse["seconds"] and r[metric] < coarse[metric]]
                strict = [r for r in better if r["max_seconds"] < coarse["min_seconds"]]
                winner = min(better, key=lambda r: (r["seconds"], r[metric], r["id"]), default=None)
                separated = min(strict, key=lambda r: (r["max_seconds"], r[metric], r["id"]), default=None)
                row[family + "_witness"] = winner["id"] if winner else ""
                row[family + "_error"] = winner[metric] if winner else ""
                row[family + "_seconds"] = winner["seconds"] if winner else ""
                row[family + "_separated"] = separated["id"] if separated else ""
            results.append(row)
    totals = {family: dict(median=sum(bool(r[family + "_witness"]) for r in results),
                           separated=sum(bool(r[family + "_separated"]) for r in results),
                           total=len(results)) for family in FAMILIES}
    return results, totals


def report(base, spec, dest, rows, eligible, failures, reference, write_csv):
    from holdout_plan import read, sha, dump
    controls = [f"dg-{nx}x{nx // 4}" for nx in spec["coarse_meshes"]]
    coverage, totals = pareto(eligible, spec["metrics"], controls)
    fine = read(reference / "summary.json")
    for row in rows:
        row["development_speedup"] = spec["development_baseline_seconds"] / row["seconds"]
    dest.mkdir(parents=True)
    write_csv(dest / "all_points.csv", rows)
    write_csv(dest / "measurements.csv", eligible)
    write_csv(dest / "coverage.csv", coverage)
    complete = not failures and len(rows) == len(spec["methods"]) + len(controls)
    winners = [family for family, data in totals.items() if complete and data["median"] == data["total"]]
    separated = [family for family, data in totals.items() if complete and data["separated"] == data["total"]]
    result = dict(lock_sha256=sha(base / "lock.json"), archived_lock_sha256=spec["archived_lock_sha256"],
                  development_baseline_seconds=spec["development_baseline_seconds"],
                  heldout_fine_baseline_seconds=fine["wall_seconds"], fine_times=fine["timing_samples_seconds"],
                  completed_rows=len(rows), eligible_rows=len(eligible), failed=failures, complete=complete,
                  coverage=totals, fully_covered_by_median=bool(winners), median_families=winners,
                  fully_separated_families=separated,
                  output_hashes={p.name: sha(p) for p in dest.iterdir() if p.is_file()})
    dump(dest / "verified.json", result)
    print(totals)
    if failures:
        raise RuntimeError("Incomplete scoring. Inspect the failed workers before interpreting the gate.")
