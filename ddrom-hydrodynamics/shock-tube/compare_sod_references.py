"""Replay the archived Sod sweep for fine-DG errors; retain its interleaved timings."""

import csv
import json

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import relative_l1
from benchmark_tuned_autoencoder import build_cases
from pareto_sod import METHODS, OUT, frontier
from shock_tube import conserved, exact, primitive
from sod_elements import rollout

FIELDS = ("density", "velocity", "pressure")
POINTS = OUT / "sod-reference-points.csv"
MATCHES = OUT / "sod-front-matches.csv"


def write_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def archived_models():
    selection = json.loads((OUT / "ae-tuning-selection.json").read_text())
    with np.load(OUT / "ae-tuning-weights.npz") as weights:
        return {row["id"]: model for model, row in build_cases(selection, weights)}


def replay(report):
    n = report["common_cells"]
    centers = (np.arange(n) + 0.5) / n
    times = np.linspace(0, report["end_time"], report["times"])
    initial = conserved(exact(centers, 0))
    analytic = exact(centers, times[-1])
    models = archived_models()

    def final_field(row):
        t, states, balance = rollout(
            models[row["id"]], initial, row["steps"], len(times), times[-1]
        )
        np.testing.assert_allclose(t, times, rtol=0, atol=1e-14)
        if not np.max(np.abs(balance)) < 1e-10:
            raise ValueError(f"Conservation check failed for {row['id']}")
        field = primitive(states[-1])
        # Check the replay against all three previously published field errors.
        np.testing.assert_allclose(
            relative_l1(field, analytic), [row["error"][k] for k in FIELDS],
            rtol=1e-6, atol=1e-11, err_msg=row["id"],
        )
        return field

    baseline = next(r for r in report["configurations"] if r["id"] == report["baseline_id"])
    reference = final_field(baseline)
    points = []
    for row in report["configurations"]:
        if row["method"] not in METHODS or "seconds" not in row:
            continue
        field = reference if row is baseline else final_field(row)
        errors = relative_l1(field, reference)
        size = row.get("block_size")
        elements = row["native_cells"] // size if size else ""
        points.append({
            "id": row["id"], "method": row["method"], "native_cells": row["native_cells"],
            "cells_per_dd_element": size or "", "dd_elements": elements,
            "coordinates_per_field_per_dd_element": row["unknowns"] // (3 * elements) if elements else "",
            "steps": row["steps"], "seconds": row["seconds"], "speedup": row["speedup"],
            "q25_seconds": row["iqr_seconds"][0], "q75_seconds": row["iqr_seconds"][1],
            "exact_mean": row["error"]["mean"], "fine_mean": errors.mean(),
            **dict(zip(("fine_" + k for k in FIELDS), errors, strict=True)),
        })
    return points


def comparison(report, points):
    """Group measured configurations and build separate fronts for each reference."""
    eligible = [p for p in points if p["method"] != "DG" or int(p["native_cells"]) < report["common_cells"]]
    return eligible_fronts(eligible)


def eligible_fronts(points):
    """Build both reference fronts from an already eligible, single-campaign table."""
    groups = {method: [] for method in METHODS}
    for point in points:
        method = point["method"]
        groups[method].append({
            "id": point["id"], "seconds": float(point["seconds"]),
            "speedup": float(point["speedup"]),
            "q25": float(point["q25_seconds"]), "q75": float(point["q75_seconds"]),
            "error": {k: float(point[k + "_mean"]) for k in ("exact", "fine")},
        })
    fronts = {
        ref: {method: frontier(rows, ref) for method, rows in groups.items()}
        for ref in ("exact", "fine")
    }
    return groups, fronts


def coarse_matches(fronts):
    matches = []
    for ref, families in fronts.items():
        for coarse in families["DG"]:
            record = {"reference": ref, "coarse_id": coarse["id"]}
            for method in ("POD", "AE"):
                # The existing frontier is ordered from fastest to slowest.
                witness = next((
                    p for p in families[method]
                    if p["seconds"] < coarse["seconds"] and p["error"][ref] < coarse["error"][ref]
                ), None)
                record[method + "_id"] = witness["id"] if witness else ""
                record[method + "_separated_iqr"] = (
                    witness["q75"] < coarse["q25"] if witness else ""
                )
            matches.append(record)
    return matches


def main():
    report = json.loads((OUT / "ae-tuning-pareto.json").read_text())
    points = replay(report)
    _, fronts = comparison(report, points)
    write_table(POINTS, points)
    write_table(MATCHES, coarse_matches(fronts))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
