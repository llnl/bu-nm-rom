"""Replay the original and current three-family gates and retain the original coarse endpoints."""

import argparse
import csv
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
from threadpoolctl import threadpool_limits

from benchmark_quadrants import field_errors
from closing_mesh_study import AUDIT, CASE, CONTROL
from time_closing_mesh import AE, AE_DATA, FINE, TARGET_TIMES, TIMES, ident, inputs
from two_rate_study import ARCHIVE, DEFAULT_CACHE, DG, RESULTS, ROOT, reference, run
from worst_error_study import REPORT as REFINEMENT
from worst_error_study import SELECTED
from worst_error_study import label as refinement_label

OUTPUT = RESULTS / "two-rate-full-gate.json"


def load(path):
    return json.loads(path.read_text())


def records():
    original = load(ARCHIVE)
    new = load(TIMES)
    cases, specs = inputs()
    ae = load(AE_DATA)["settings"]
    historical = {}
    for s in original["settings"]:
        historical[ident(s)] = {
            "family": "DG" if s["method"] == DG else "POD",
            "cases": {
                c: {
                    "error_pct": 100 * float(np.mean(r["field_errors"])),
                    "seconds": r["seconds"],
                }
                for c, r in s["cases"].items()
            },
        }
    for r in ae.values():
        if (
            set(r["cases"]) != set(cases)
            or not 0 <= r["peak_ringing_pct"] < 2
            or any(
                not 0 <= v["error_pct"] <= 5
                or not v["seconds"]
                or min(v["seconds"]) <= 0
                for v in r["cases"].values()
            )
        ):
            raise ValueError("Ineligible archived AE comparator")
    retained = {k for k, v in historical.items() if v["family"] == "DG"}
    if retained != {k for k, v in specs.items() if v["method"] == DG}:
        raise ValueError("The coarse-DG menu changed")
    historical.update(
        {label: {"family": "AE", "cases": s["cases"]} for label, s in ae.items()}
    )
    if new["cases"] != cases or set(new["times"]) != set(specs) | {AE}:
        raise ValueError(
            "The full gate requires the complete coarse and POD menus and the frozen AE control"
        )
    current = {}
    for label, by_case in new["times"].items():
        if set(by_case) != set(cases) or any(
            len(v) != new["blocks"]
            or len(v) < 3
            or not np.isfinite(v).all()
            or min(v) <= 0
            for v in by_case.values()
        ):
            raise ValueError("Incomplete timing panel")
        s = specs.get(label)
        current[label] = {
            "family": historical[label]["family"]
            if label == AE
            else ("DG" if s["method"] == DG else "POD"),
            "cases": {},
        }
        for c, samples in by_case.items():
            e = (
                ae[label]["cases"][c]["error_pct"]
                if label == AE
                else 100 * float(np.mean(s["cases"][c]["field_errors"]))
            )
            current[label]["cases"][c] = {"error_pct": e, "seconds": samples}
    return historical, current, cases, original["reference_seconds"]


def scores(panel, cases):
    result = {}
    for label, r in panel.items():
        a = np.array([np.median(r["cases"][c]["seconds"]) for c in cases])
        result[label] = {
            "family": r["family"],
            "seconds": float(a.mean()),
            "error": max(r["cases"][c]["error_pct"] for c in cases),
        }
    return result


def refinement_panel(cases):
    """Build the fine-mesh panel from qualified trajectories and paired timing blocks."""
    data = load(REFINEMENT)
    env = data["environment"]
    if env["evaluation"] != cases or env["blocks"] < 3:
        raise ValueError("Incomplete fine-mesh timing campaign")
    panel = {}
    for spec in SELECTED:
        name = refinement_label(spec)
        group = {}
        for case in cases:
            (audit,) = (
                r
                for r in data["audit"]
                if refinement_label(r) == name and r["case"] == case
            )
            errors = np.asarray(audit["field_errors"])
            if not (
                errors.shape == (4,)
                and np.all(np.isfinite(errors))
                and errors.mean() <= 0.05
                and audit["observations"] == spec["steps"] + 1
                and 0 <= audit["peak_ringing"] < 0.02
                and min(audit["min_density_pressure"]) > 0
                and audit["balance_defect"] <= 1e-10
            ):
                raise ValueError(f"Ineligible fine-mesh trajectory: {name}, {case}")
            times = sorted(
                (r["block"], r["seconds"])
                for r in data["timings"]
                if refinement_label(r) == name and r["case"] == case
            )
            if [i for i, _ in times] != list(range(env["blocks"])) or not all(
                0 < v < np.inf for _, v in times
            ):
                raise ValueError(f"Incomplete fine-mesh timings: {name}, {case}")
            group[case] = {
                "error_pct": float(100 * errors.mean()),
                "seconds": [v for _, v in times],
            }
        panel[name] = {
            "family": "DG" if spec["method"] == DG else "POD",
            "cases": group,
        }
    return panel


def front(rows, family):
    group = {k: r for k, r in rows.items() if r["family"] == family}
    return sorted(
        (
            k
            for k, r in group.items()
            if not any(
                v["seconds"] <= r["seconds"]
                and v["error"] <= r["error"]
                and (v["seconds"] < r["seconds"] or v["error"] < r["error"])
                for v in group.values()
            )
        ),
        key=lambda k: group[k]["seconds"],
    )


def check_table(rows, scope, group, checker, directory):
    path = directory / f"{group}-{scope}.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "method", "seconds", "error"])
        for k, r in rows.items():
            w.writerow([k, r["family"], r["seconds"], r["error"]])
    if {r["family"] for r in rows.values()} != {"DG", "POD", "AE"}:
        raise ValueError("Missing method family in gate table")
    fronts = front(rows, "DG")
    winners = {}
    for target in fronts:
        b = rows[target]
        winners[target] = {}
        for family in ("POD", "AE"):
            better = [
                k
                for k, r in rows.items()
                if r["family"] == family
                and r["seconds"] < b["seconds"]
                and r["error"] < b["error"]
            ]
            winners[target][family] = min(
                better,
                key=lambda k: (rows[k]["seconds"], rows[k]["error"], k),
                default="",
            )
    counts = {
        family: sum(bool(v[family]) for v in winners.values())
        for family in ("POD", "AE")
    }
    status = 0 if any(count == len(fronts) for count in counts.values()) else 1
    witnesses = directory / f"{group}-{scope}-witnesses.csv"
    with witnesses.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["reference", "coarse_id", "POD", "AE"])
        w.writeheader()
        for target in fronts:
            w.writerow({"reference": "error", "coarse_id": target, **winners[target]})
    if checker is not None:
        proc = subprocess.run(
            [
                sys.executable,
                str(checker),
                str(path),
                "--coarse",
                "DG",
                "--reduced",
                "POD",
                "AE",
                "--errors",
                "error",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != status:
            raise ValueError(f"Independent gate disagrees on {scope}: {proc.stderr}")
        external = {
            r["coarse_id"]: {k: r[k] for k in ("POD", "AE")}
            for r in csv.DictReader(proc.stdout.splitlines())
        }
        if winners != external:
            raise ValueError(f"Independent witness lists disagree on {scope}")
    return {"status": status, "coarse_front": len(fronts), "coverage": counts}


def repeated_wins(rows, current, cases, target):
    eligible = []
    for k, r in rows.items():
        if (
            r["family"] != "POD"
            or r["error"] >= rows[target]["error"]
            or r["seconds"] >= rows[target]["seconds"]
        ):
            continue
        # Each resampling block timed all settings on the same eight shocks.
        candidate, control = (
            np.mean([current[label]["cases"][c]["seconds"] for c in cases], axis=0)
            for label in (k, target)
        )
        if np.all(candidate < control):
            eligible.append(k)
    return min(eligible, key=lambda k: rows[k]["seconds"], default=None)


CONFIRM = RESULTS / "two-rate-close-pairs.json"


def measure_close(cases, labels, cache):
    _, specs = inputs()
    controls = {c: reference(c, cache)[0] for c in cases}
    times = {k: {c: [] for c in cases} for k in labels}
    for c in cases:
        for k in labels:
            out = run(c, specs[k])
            np.testing.assert_allclose(
                field_errors(out[-1], controls[c]),
                specs[k]["cases"][c]["field_errors"],
                rtol=2e-10,
                atol=5e-13,
            )
            if out.shape != (25, 512, 512, 4):
                raise ValueError("Incorrect paired workload")
            del out
    rng = random.Random("two-rate close pairs " + str((cases, labels)))
    for _ in range(15):
        for c in rng.sample(cases, len(cases)):
            for k in rng.sample(labels, len(labels)):
                start = perf_counter()
                out = run(c, specs[k])
                elapsed = perf_counter() - start
                del out
                times[k][c].append(elapsed)
    return times


def confirm_times(times, cases, target, candidate):
    if set(times) != {target, candidate} or any(
        set(times[k]) != set(cases) for k in times
    ):
        raise ValueError("Invalid matched confirmation panel")
    a, b = (np.array([times[k][c] for c in cases]) for k in (candidate, target))
    if (
        a.shape != b.shape
        or a.shape != (len(cases), 15)
        or not (
            np.isfinite(a).all() and np.isfinite(b).all() and np.minimum(a, b).min() > 0
        )
    ):
        raise ValueError("Incomplete paired timings")
    n = a.shape[1]
    wins = int((a.mean(axis=0) < b.mean(axis=0)).sum())
    p = sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n
    ratio = float(np.median(b, axis=1).mean() / np.median(a, axis=1).mean())
    return {
        "candidate": candidate,
        "pairs": n,
        "faster_pairs": wins,
        "speedup": ratio,
        "sign_test_p": p,
        "pass": p < 0.05 and ratio > 1,
    }


def compare_target():
    data = load(TARGET_TIMES)
    _, specs = inputs()
    if data["cases"] != [CASE] or data["blocks"] < 9:
        raise ValueError("Target confirmation requires nine or more blocks")
    target = ident(CONTROL)
    base = specs[target]["cases"][CASE]
    coarse = np.array(data["times"][target][CASE])
    rows = []
    for k, by_case in data["times"].items():
        if k == target:
            continue
        rr = specs[k]["cases"][CASE]
        samples = np.array(by_case[CASE])
        if (
            len(samples) != len(coarse)
            or len(samples) != data["blocks"]
            or not np.isfinite(samples).all()
        ):
            raise ValueError("Unpaired target measurement")
        ratio = coarse / samples
        rows.append(
            {
                "id": k,
                "seconds": float(np.median(samples)),
                "error_pct": 100 * float(np.mean(rr["field_errors"])),
                "peak_ringing_pct": 100 * rr["peak_ringing"],
                "observations": rr["observations"],
                "faster_pairs": int((ratio > 1).sum()),
                "pairs": len(ratio),
                "paired_speedup_range": [float(min(ratio)), float(max(ratio))],
                "speedup": float(np.median(coarse) / np.median(samples)),
            }
        )
    base_error = 100 * float(np.mean(base["field_errors"]))
    winners = [
        r
        for r in rows
        if r["error_pct"] < base_error
        and r["seconds"] < np.median(coarse)
        and r["faster_pairs"] >= data["blocks"] - 1
        and r["peak_ringing_pct"] < 2
    ]
    return {
        "control_id": target,
        "case": CASE,
        "control_ms": 1000 * float(np.median(coarse)),
        "control_error_pct": base_error,
        "control_peak_ringing_pct": 100 * base["peak_ringing"],
        "candidates": rows,
        "winner": min(winners, key=lambda r: r["seconds"])["id"] if winners else None,
    }


def plot(panels, reference_seconds, output, *, show_ae=True):
    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.3 * len(panels), 4.2), layout="constrained"
    )
    baseline = np.mean(list(reference_seconds.values()))
    for ax, (title, panel) in zip(axes, panels, strict=True):
        rows = scores(panel, list(reference_seconds))
        for m, color, marker, name in (
            ("DG", "#694778", "s", "Coarse DG"),
            ("POD", "#13776e", "o", "Two-rate POD/DG"),
            ("AE", "#a75519", "^", "POD/AE"),
        ):
            rr = [r for r in rows.values() if r["family"] == m]
            if not rr or (m == "AE" and not show_ae):
                continue
            keys = front(rows, m)
            fr = [rows[k] for k in keys]
            ax.scatter(
                [baseline / r["seconds"] for r in rr],
                [r["error"] for r in rr],
                s=15,
                alpha=0.25,
                c=color,
                marker=marker,
            )
            ax.plot(
                [baseline / r["seconds"] for r in fr],
                [r["error"] for r in fr],
                c=color,
                marker=marker,
                ms=4,
                mfc="white",
                label=name,
            )
            if title == "Fine-mesh sweep":
                key = min(keys, key=lambda k: rows[k]["error"])
                endpoint = rows[key]
                mesh = next(s["mesh"] for s in SELECTED if refinement_label(s) == key)
                ax.annotate(
                    f"{mesh}²",
                    (baseline / endpoint["seconds"], endpoint["error"]),
                    xytext=(6, -3) if m == "DG" else (-5, 6),
                    ha="left" if m == "DG" else "right",
                    va="top" if m == "DG" else "bottom",
                    textcoords="offset points",
                    color=color,
                    fontsize=9,
                )
        ax.set(xscale="log", title=title, xlabel="Speedup over archived 512² DG")
        ticks = [
            v
            for v in (10, 15, 20, 30, 50, 75, 100, 200, 300)
            if ax.get_xlim()[0] <= v <= ax.get_xlim()[1]
            and (v not in (15, 30, 75) or title == "Fine-mesh sweep")
        ]
        ax.set_xticks(ticks, labels=list(map(str, ticks)))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(alpha=0.15, which="both")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Worst final four-field relative L¹ error (%)")
    axes[0].legend(frameon=False)
    fig.savefig(output, dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checker",
        type=Path,
        help="Also cross-check every table with the installed Pareto preflight checker",
    )
    p.add_argument(
        "--remeasure-close",
        action="store_true",
        help="Collect 15 new paired trials for median wins with overlapping timing blocks",
    )
    p.add_argument("--reference-dir", type=Path, default=DEFAULT_CACHE)
    a = p.parse_args()
    source, current, cohort, refs = records()
    refined = refinement_panel(cohort)
    out = ROOT / "runs" / "two-rate-full-gate"
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (ARCHIVE, FINE, AE_DATA, AUDIT, TIMES, TARGET_TIMES, REFINEMENT)
        },
        "scope": {},
        "target": compare_target(),
    }
    fresh_hash = report["sha256"][TIMES.name]
    extra = {"full_timing_sha256": fresh_hash, "timings": {}}
    if not a.remeasure_close and CONFIRM.exists():
        extra = load(CONFIRM)
        if extra["full_timing_sha256"] != fresh_hash:
            raise ValueError("New full timings require new paired measurements")
    passed = bool(report["target"]["winner"])
    for scope in ["cohort", *cohort]:
        cs = cohort if scope == "cohort" else [scope]
        old, new = (scores(panel, cs) for panel in (source, current))
        archived = check_table(old, scope, "original", a.checker, out)
        fresh = check_table(new, scope, "current", a.checker, out)
        endpoints = set(front(old, "DG")) | set(front(new, "DG"))
        chosen = {k: repeated_wins(new, current, cs, k) for k in sorted(endpoints)}
        checked = {}
        for target in (k for k, v in chosen.items() if v is None):
            candidates = [
                k
                for k, r in new.items()
                if r["family"] == "POD"
                and r["seconds"] < new[target]["seconds"]
                and r["error"] < new[target]["error"]
            ]
            if not candidates:
                continue
            candidate = min(candidates, key=lambda k: (new[k]["seconds"], k))
            table = extra["timings"].setdefault(scope, {})
            if a.remeasure_close:
                table[target] = measure_close(cs, [target, candidate], a.reference_dir)
            if target in table:
                checked[target] = confirm_times(table[target], cs, target, candidate)
                if checked[target]["pass"]:
                    chosen[target] = candidate
        fine_rows = scores(refined, cs)
        fine_wins = {
            target: repeated_wins(fine_rows, refined, cs, target)
            for target in front(fine_rows, "DG")
        }
        ok = (
            fresh["status"] == 0
            and fresh["coverage"]["POD"] == fresh["coarse_front"]
            and all(chosen.values())
            and bool(fine_wins)
            and all(fine_wins.values())
        )
        passed = passed and ok
        report["scope"][scope] = {
            "original": archived,
            "current": fresh,
            "fine_mesh_paired_witnesses": fine_wins,
            "protected_endpoint_witnesses": chosen,
            "independent_close_pairs": checked,
            "pass": ok,
        }
        print(
            scope,
            "fresh",
            fresh["coverage"],
            "/",
            fresh["coarse_front"],
            "confirmed",
            sum(v is not None for v in chosen.values()),
            "/",
            len(chosen),
        )
    if a.remeasure_close:
        CONFIRM.write_text(json.dumps(extra, indent=1, allow_nan=False) + "\n")
    if CONFIRM.exists():
        report["sha256"][CONFIRM.name] = hashlib.sha256(
            CONFIRM.read_bytes()
        ).hexdigest()
    report["pass"] = bool(passed)
    OUTPUT.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    plot(
        [
            ("Original sweep", source),
            ("Broad mesh sweep", current),
            ("Fine-mesh sweep", refined),
        ],
        refs,
        RESULTS / "two-rate-full-gate.png",
    )
    return 0 if passed else 1


if __name__ == "__main__":
    with threadpool_limits(1):
        sys.exit(main())
