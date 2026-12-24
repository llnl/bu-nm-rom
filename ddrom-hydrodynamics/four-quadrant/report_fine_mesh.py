"""Archive the fine-mesh experiment and plot its matched runtime/error comparison."""

import argparse
import hashlib
import json
import platform

import matplotlib.pyplot as plt
import numpy as np
from fine_mesh_study import (
    CONTROLS,
    MESHES,
    STEPS,
    WORK,
    key,
    screened_settings,
    timed_settings,
)
from two_rate_pod import MODES
from two_rate_study import ARCHIVE, DG, POD, RESULTS, front, summarize

REPORT = RESULTS / "two-rate-fine-mesh.json"


def read_run(name):
    return json.loads((WORK / f"{name}.json").read_text())


def archive():
    old = json.loads(ARCHIVE.read_text())
    cases = old["cohort"]
    screens, audits, timings = (read_run(s) for s in ("screen", "audit", "timings"))
    screen_map = {(key(s), s["case"]): s for s in screens}
    expected_screen = {
        ((POD, mesh, steps), case)
        for mesh in MESHES
        for steps in STEPS
        for case in cases
    }
    if len(screen_map) != len(screens) or set(screen_map) != expected_screen:
        raise ValueError("Incomplete mesh and step sweep")
    old_controls = {key(r): r["cases"] for r in old["settings"] if r["method"] == DG}
    certified = screened_settings(screens, old)
    eligible = {key(s) for s in timed_settings(audits, cases)}
    samples = {}
    for r in timings:
        k = (key(r), r["case"])
        series = samples.setdefault(k, {})
        if r["block"] in series or not 0 < r["seconds"] < np.inf:
            raise ValueError("Invalid or duplicated timing sample")
        series[r["block"]] = r["seconds"]
    audits_by_setting = {(key(r), r["case"]): r for r in audits}
    expected = {(key(s), c) for s in certified for c in cases}
    if (
        len(audits_by_setting) != len(audits)
        or set(audits_by_setting) != expected
        or set(samples) != {(k, c) for k in eligible for c in cases}
    ):
        raise ValueError("Incomplete paired cases")
    repeats = max(max(v) for v in samples.values()) + 1
    if repeats < 3 or any(set(v) != set(range(repeats)) for v in samples.values()):
        raise ValueError("Incomplete timing blocks")

    settings = []
    for spec in certified:
        k = key(spec)
        records = {}
        for c in cases:
            a = audits_by_setting[k, c].copy()
            for col in ("case", "method", "mesh", "steps"):
                a.pop(col)
            control = old_controls[k][c] if k[0] == DG else screen_map[k, c]
            np.testing.assert_allclose(
                a["field_errors"], control["field_errors"], rtol=2e-10, atol=5e-13
            )
            if k[0] == DG:
                np.testing.assert_allclose(
                    a["peak_ringing"], control["peak_ringing"], rtol=0, atol=1e-11
                )
            if a["observations"] != k[2] + 1:
                raise ValueError("Incomplete per-step audit")
            if k in eligible:
                a["seconds"] = [samples[k, c][i] for i in range(repeats)]
            records[c] = a
        settings.append({**spec, "eligible": k in eligible, "cases": records})

    return {
        "cohort": cases,
        "reference_seconds": old["reference_seconds"],
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ARCHIVE, MODES)
        },
        "screen": {
            "meshes": list(MESHES),
            "steps": list(STEPS),
            "rows": screens,
            "criterion": "All eight final fields finite and lower worst four-field mean relative L1 error than 252² DG. Null denotes solver failure or nonfinite final fields.",
        },
        "protocol": {
            "final_time": 0.25,
            "patch_side": 6,
            "POD_rank_per_field": 4,
            "threshold": 0.2,
            "reclassify_every": 6,
            "reference": "512² DG(0), SSPRK2, 1152 steps. Compare conserved cell averages on 512² cells, then score primitive fields.",
            "qualification": "Positive density and pressure and boundary-corrected conservation defect <= 1e-10; excess central density-line TV < 2% on 128² cells at initialization and every fine step.",
            "timing": f"{repeats} serial, warmed blocks; one BLAS thread; randomized settings within randomized shocks. Includes initial state construction, advance, and 25 complete 512² fields. Separate numerical certification.",
            "cpu": platform.machine(),
            "os": platform.system(),
            "os_release": platform.release(),
            "old_reference_times": "Archived timings used only when expressing speedup over 512² DG. Direct target comparisons use fresh paired timings.",
        },
        "settings": settings,
    }


def summarize_pairs(report):
    cases = report["cohort"]
    specs = [s for s in report["settings"] if s["eligible"]]
    pairs = []
    for b in specs:
        if b["method"] != DG:
            continue
        for a in specs:
            if a["method"] != POD:
                continue
            aa, bb = (
                np.array([s["cases"][c]["seconds"] for c in cases]) for s in (a, b)
            )
            ea, eb = (
                np.array([np.mean(s["cases"][c]["field_errors"]) for c in cases])
                for s in (a, b)
            )
            ma, mb = np.median(aa, axis=1), np.median(bb, axis=1)
            by_block = bb.sum(axis=0) / aa.sum(axis=0)
            pairs.append(
                {
                    "dg_mesh": b["mesh"],
                    "pod_mesh": a["mesh"],
                    "pod_steps": a["steps"],
                    "lower_error_and_faster_cases": int(((ea < eb) & (ma < mb)).sum()),
                    "worst_error_lower": bool(ea.max() < eb.max()),
                    "direct_speedup": float(mb.sum() / ma.sum()),
                    "case_speedup_range": [
                        float((mb / ma).min()),
                        float((mb / ma).max()),
                    ],
                    "block_speedup_range": [
                        float(by_block.min()),
                        float(by_block.max()),
                    ],
                    "faster_pairs": int((aa < bb).sum()),
                    "total_pairs": aa.size,
                }
            )
    return pairs


def historical_coverage(data, original):
    """Credit only head-to-head comparisons measured in the same timing campaign."""
    specs = [s for s in data["settings"] if s["eligible"]]
    controls = {s["mesh"]: s for s in specs if s["method"] == DG}
    pods = [s for s in specs if s["method"] == POD]
    result = {}
    for case, previous in original["preflight"].items():
        missing = []
        for ident in previous["coarse_points_without_POD_witness"]:
            _, _, mesh, steps = ident.split("|")
            control = controls.get(int(mesh))
            covered = False
            if control is not None and int(steps) == control["steps"]:
                for pod in pods:
                    cs = data["cohort"] if case == "cohort" else [case]
                    p, d = (
                        np.array([s["cases"][c]["seconds"] for c in cs])
                        for s in (pod, control)
                    )
                    pe, de = (
                        max(np.mean(s["cases"][c]["field_errors"]) for c in cs)
                        for s in (pod, control)
                    )
                    if (
                        pe < de
                        and np.median(p, axis=1).mean() < np.median(d, axis=1).mean()
                        and np.all(p.sum(axis=0) < d.sum(axis=0))
                    ):
                        covered = True
                        break
            if not covered:
                missing.append(ident)
        result[case] = {
            "original_front_size": previous["coarse_front"],
            "remaining": missing,
        }
    return result


def plot(data):
    rows = summarize(
        {**data, "settings": [s for s in data["settings"] if s["eligible"]]}
    )
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for method, color, marker in ((POD, "#08756b", "o"), (DG, "#674778", "s")):
        group = [r for r in rows if r["method"] == method]
        f = front(group)
        ax.scatter(
            [r["mean_ms"] for r in group],
            [r["error"] for r in group],
            s=30,
            c=color,
            alpha=0.27,
            marker=marker,
        )
        ax.plot(
            [r["mean_ms"] for r in f],
            [r["error"] for r in f],
            marker=marker,
            color=color,
            markerfacecolor="white",
            label=method,
        )
        for r in group:
            if method == DG or (r["mesh"], r["steps"]) == (294, 384):
                ax.annotate(
                    f"{r['mesh']}²",
                    (r["mean_ms"], r["error"]),
                    xytext=(5, 8),
                    textcoords="offset points",
                    fontsize=9,
                    color=color,
                )
    ax.margins(x=0.09, y=0.16)
    ax.set(
        title="Finer POD/DG meshes against the three coarse-DG targets",
        xlabel="Mean of eight per-shock median runtimes (ms)",
        ylabel="Worst final four-field relative L¹ error (%)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.22)
    ax.legend(frameon=False)
    fig.savefig(RESULTS / "two-rate-fine-mesh.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-runs",
        action="store_true",
        help="Rebuild the report from the completed sweep, audits and timing blocks",
    )
    args = parser.parse_args()
    if args.from_runs:
        data = archive()
        data["target_comparisons"] = summarize_pairs(data)
        data["historical_front_coverage"] = historical_coverage(
            data, json.loads(ARCHIVE.read_text())
        )
        REPORT.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    else:
        data = json.loads(REPORT.read_text())
    plot(data)
    for mesh in CONTROLS:
        pairs = [
            r
            for r in data["target_comparisons"]
            if r["dg_mesh"] == mesh
            and r["lower_error_and_faster_cases"] == len(data["cohort"])
            and r["block_speedup_range"][0] > 1
        ]
        print(
            mesh,
            max(pairs, key=lambda r: r["direct_speedup"])
            if pairs
            else "No verified all-shock speed and accuracy win",
        )
