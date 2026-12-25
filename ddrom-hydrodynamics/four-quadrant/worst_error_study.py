"""Compare fixed two-rate POD/DG configurations on the eight archived shocks."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_quadrants import field_errors
from fine_mesh_study import WORK, audit_setting, dense_lines, setting
from two_rate_pod import MODES
from two_rate_study import (
    ARCHIVE,
    DEFAULT_CACHE,
    DG,
    POD,
    RESULTS,
    ROOT,
    reference,
    run,
)

OUTPUT = ROOT / "runs" / "two-rate-worst-error"
CALIBRATION = [f"shock_{n}" for n in range(426001, 426005)]
CONTROL = setting(DG, 264, 288)
PREVIOUS = setting(POD, 312, 384)
# Frozen after the four calibration shocks, before the eight-shock comparison.
SELECTED = [
    CONTROL,
    PREVIOUS,
    {**setting(POD, 336, 384), "threshold": 0.08},
    setting(POD, 348, 384),
    {**setting(POD, 348, 384), "threshold": 0.08},
    setting(DG, 348, 384),
    {**setting(POD, 384, 576), "threshold": 0.08},
    setting(DG, 384, 576),
    # Refine the POD/DG mesh once more at fixed steps and threshold to
    # challenge the finer uniform DG control at a comparable solve cost.
    {**setting(POD, 456, 576), "threshold": 0.08},
]


def label(s):
    return f"{s['method']} {s['mesh']}/{s['steps']}" + (
        f" threshold={s['threshold']}" if "threshold" in s else ""
    )


def patch_usage(case, spec):
    """Average active coefficients over the fine steps that actually advance."""
    counts = []

    def observe(step, _field, mask, _defect):
        if step < spec["steps"]:
            counts.append(np.count_nonzero(mask))

    run(case, spec, frames=2, observer=observe)
    if len(counts) != spec["steps"]:
        raise ValueError("Incomplete shock-patch counts")
    patches = (spec["mesh"] // 6) ** 2
    active = np.mean(counts) * 36 + (patches - np.mean(counts)) * 4
    return {
        "case": case,
        "patches": patches,
        "mean_dg_patch_fraction": np.mean(counts) / patches,
        "mean_active_coefficients_per_field": active,
    }


def save(name, data):
    OUTPUT.mkdir(exist_ok=True, parents=True)
    path = OUTPUT / (name + ".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(path)


def measure(case, spec, frames):
    start = perf_counter()
    q = run(case, spec, frames=frames)
    return perf_counter() - start, q


def screen(cache):
    # Select using separate shock seeds. All settings share the learned 6×6 basis.
    menu = [CONTROL, PREVIOUS]
    for mesh, steps in [(336, 384), (348, 384), (360, 384), (384, 384), (384, 576)]:
        for threshold in (0.08, 0.2, 0.32):
            menu.append({**setting(POD, mesh, steps), "threshold": threshold})
    rng = np.random.default_rng(91534)
    rows = []
    for spec in (CONTROL, PREVIOUS):
        run(CALIBRATION[0], spec)
    for case in CALIBRATION:
        final, _ = reference(case, cache)
        for idx in rng.permutation(len(menu)):
            spec = menu[idx]
            row = {"case": case, **spec}
            try:
                seconds, q = measure(case, spec, 25)
                errors = field_errors(q[-1], final)
                if not np.isfinite(errors).all():
                    raise ValueError("Nonfinite errors")
                row.update(seconds=seconds, field_errors=errors)
                del q
            except ValueError as exc:
                if str(exc) not in (
                    "Inadmissible Euler flux trace",
                    "Nonfinite errors",
                ):
                    raise
                row["failure"] = str(exc)
            rows.append(row)
        save("calibration", rows)
        print(case, "screened", flush=True)


def audit(cases, cache):
    WORK.mkdir(exist_ok=True, parents=True)
    rows = []
    for case in cases:
        final, _ = reference(case, cache)
        lines = dense_lines(case, cache)
        for spec in SELECTED:
            try:
                row = audit_setting(case, spec, final, lines)
            except ValueError as exc:
                if str(exc) not in (
                    "Inadmissible Euler flux trace",
                    "Nonphysical native state",
                    "Nonfinite pressure",
                ):
                    raise
                row = {**spec, "case": case, "failure": str(exc)}
            rows.append(row)
        save("audit", rows)
        print(case, "audited", flush=True)


def time_panel(cases, cache, blocks):
    rows = json.loads((OUTPUT / "audit.json").read_text())
    eligible = []
    for spec in SELECTED:
        group = [r for r in rows if label(r) == label(spec)]
        if sorted(r["case"] for r in group) != sorted(cases):
            raise ValueError("Incomplete accuracy audit")
        if all(
            "failure" not in r
            and r["observations"] == spec["steps"] + 1
            and np.isfinite(r["field_errors"]).all()
            and r["peak_ringing"] < 0.02
            and min(r["min_density_pressure"]) > 0
            and r["balance_defect"] <= 1e-10
            for r in group
        ):
            eligible.append(spec)
    lookup = {(label(r), r["case"]): r for r in rows}
    refs = {case: reference(case, cache)[0] for case in cases}
    for spec in eligible:
        run(cases[0], spec)
    samples = []
    for b in range(blocks):
        rng = np.random.default_rng(72781 + b)
        for case in rng.permutation(cases).tolist():
            for idx in rng.permutation(len(eligible)):
                s = eligible[idx]
                elapsed, q = measure(case, s, 25)
                if b == 0:
                    if q.shape != (25, 512, 512, 4):
                        raise ValueError("Incorrect output workload")
                    np.testing.assert_allclose(
                        field_errors(q[-1], refs[case]),
                        lookup[label(s), case]["field_errors"],
                        rtol=2e-10,
                        atol=5e-13,
                    )
                del q
                samples.append({**s, "case": case, "block": b, "seconds": elapsed})
        save("timings", samples)
        print("timed block", b + 1, "of", blocks, flush=True)
    meta = {
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "threads": 1,
        "frames": 25,
        "end": 0.25,
        "reference_mesh": 512,
        "reference_ssprk2_steps": 1152,
        "calibration": CALIBRATION,
        "evaluation": cases,
        "blocks": blocks,
        "basis_sha256": hashlib.sha256(MODES.read_bytes()).hexdigest(),
        "reference_field_sha256": {
            c: hashlib.sha256(q.tobytes()).hexdigest() for c, q in refs.items()
        },
    }
    save("environment", meta)


REPORT = RESULTS / "two-rate-worst-error.json"


def package():
    data = {
        s: json.loads((OUTPUT / f"{s}.json").read_text())
        for s in ("environment", "calibration", "audit", "timings")
    }
    env = data["environment"]
    scored = {}
    for spec in SELECTED:
        name = label(spec)
        by_case = {r["case"]: r for r in data["audit"] if label(r) == name}
        samples = [r for r in data["timings"] if label(r) == name]
        if not samples:
            continue
        case_errors, medians = {}, []
        for case in env["evaluation"]:
            times = sorted(
                (r["block"], r["seconds"]) for r in samples if r["case"] == case
            )
            if [b for b, _ in times] != list(range(env["blocks"])):
                raise ValueError(f"Missing or duplicate timing for {name} on {case}")
            case_errors[case] = 100 * float(np.mean(by_case[case]["field_errors"]))
            medians.append(float(np.median([t for _, t in times])))
        limiting = max(case_errors, key=case_errors.get)
        scored[name] = {
            **spec,
            "error_by_case_pct": case_errors,
            "worst_case": limiting,
            "worst_error_pct": case_errors[limiting],
            "mean_case_median_seconds": np.mean(medians),
            "peak_ringing_pct": 100 * max(r["peak_ringing"] for r in by_case.values()),
        }
        if spec["method"] == POD and spec["mesh"] in (348, 456):
            scored[name]["patch_usage_on_worst_case"] = patch_usage(limiting, spec)
    data["scores"] = scored
    REPORT.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")


def plot():
    import matplotlib.pyplot as plt

    data = json.loads(REPORT.read_text())
    cases = data["environment"]["evaluation"]
    scores = data["scores"]
    pairs = [
        (CONTROL, {**setting(POD, 348, 384), "threshold": 0.08}),
        (setting(DG, 384, 576), {**setting(POD, 456, 576), "threshold": 0.08}),
    ]
    fig, axes = plt.subplots(
        1, 2, sharex=True, sharey=True, figsize=(9.4, 4.2), layout="constrained"
    )
    for ax, pair in zip(axes, pairs, strict=True):
        values = [
            [scores[label(s)]["error_by_case_pct"][c] for c in cases] for s in pair
        ]
        y = np.arange(len(cases))
        ax.hlines(y, *values, colors="#c0c9d2", linewidth=1.8)
        for s, v, color, marker in zip(
            pair, values, ["#b95726", "#166894"], ["o", "D"], strict=True
        ):
            method = "DG" if s["method"] == DG else "POD/DG"
            ax.scatter(
                v,
                y,
                color=color,
                marker=marker,
                s=30,
                label=f"{method} {s['mesh']}²",
                zorder=3,
            )
        ax.set_title(f"{pair[0]['mesh']}² DG comparison", loc="left")
        ax.set_xlabel("Final relative L¹ error (%)")
        ax.set_yticks(y, cases)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.06), frameon=False, ncol=2)
    axes[0].set_ylim(len(cases) - 0.5, -0.5)
    axes[0].set_xlim(left=0)
    fig.savefig(REPORT.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["screen", "audit", "time", "report", "plot"])
    p.add_argument("--reference-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--blocks", type=int, default=5)
    args = p.parse_args()
    with threadpool_limits(1):
        cohort = json.loads(ARCHIVE.read_text())["cohort"]
        if args.stage == "screen":
            screen(args.reference_dir)
        elif args.stage == "audit":
            audit(cohort, args.reference_dir)
        elif args.stage == "time":
            if args.blocks < 3:
                p.error("At least three timing blocks are required")
            time_panel(cohort, args.reference_dir, args.blocks)
        else:
            if args.stage == "report":
                package()
            plot()
