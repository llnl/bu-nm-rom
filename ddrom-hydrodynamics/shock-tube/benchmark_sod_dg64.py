"""Independent Sod sweep around the 64-element, 32-step DG(1) control."""

import argparse
import copy
import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from autoencoder import Gate
from benchmark import relative_l1
from benchmark_sod_endpoints import confirm_pairs, mean_output_cases
from benchmark_sod_recovery import new_cases, run, tuned_gate
from compare_sod_references import archived_models, eligible_fronts, write_table
from continuous_elements import BatchedDG0, BatchedLinearDG, ContinuousGate, ContinuousPOD
from pareto_sod import OUT
from plot_sod_endpoint_assembly import plot_assemblies
from shock_tube import conserved, exact, primitive
from sod_elements import TABULATED_SILU
from sod_endpoint_elements import common_output, endpoint_rollout
from tune_autoencoder import SCALES

STEM = "sod-dg64"
PARENT = "AE-endpoint-e64-b2-t32-s4-a1-m1"
TARGET = "DG-endpoint-e64-b2-t32"
LOOKUP = "lut-" + PARENT
COMPACT = "AE-dg64-rational-b2-f0.9375-t40"
FAST = "AE-dg64-rational-b2-f1-t28"
PREVIOUS = "sod-ae-small-confirmatory"
TITLE = "Sod shock tube   ·   64-element DG comparison"


def dg64_cases(n):
    cases = mean_output_cases(n)
    # Matched activation ablations retain the donor weights, mesh and time grid.
    for solver, row in cases.copy():
        native = solver.model
        if not (type(native) is ContinuousGate and native.activation == 2
                and row["elements"] <= 64 and row["steps"] <= 40):
            continue
        model = copy.copy(native)
        model.activation = TABULATED_SILU
        cases.append((common_output(model, n), dict(row, id="lut-" + row["id"],
                      campaign="tabulated", activation="silu-cubic")))

    steps = (26, 28, 30, 32, 36, 40)

    def add(model, method, variant, bins, fraction, counts):
        solver = common_output(model, n)
        for count in counts:
            name = f"{method}-dg64-{variant}-b{bins}-f{fraction:g}-t{count}"
            row = dict(id=name, method=method, campaign="dg64", elements=64, steps=count,
                       native_cells=model.cells, output_bins_per_element=bins, trace_fraction=fraction)
            if method == "AE":
                row.update(fit_cells=4, coordinates_per_field=1, activation=variant,
                           threshold=model.threshold)
            cases.append((solver, row))

    selection = json.loads((OUT / "ae-tuning-selection.json").read_text())
    with np.load(OUT / "pareto-weights.npz") as compact, np.load(OUT / "ae-tuning-weights.npz") as weights:
        key = "targeted64_s4_rational_h4_"
        rational = Gate(*(compact[key + k] for k in ("hidden", "bias", "output")),
                        float(compact[key + "offset"]), "rational")
        silu, info = tuned_gate(4, 1, selection, weights)
        # The original controls already include uncontracted 32- and 40-step runs.
        extra_steps = tuple(s for s in steps if s not in (32, 40))
        add(BatchedDG0(64, contact=True), "DG", "constant", 1, 1.0, extra_steps)
        for fraction in (1.0, 0.9375):
            for bins in (1, 2, 4):
                if bins > 1:
                    dg = BatchedLinearDG(64, 64 * bins)
                    dg.trace_fraction = fraction
                    add(dg, "DG", "linear", bins, fraction, extra_steps if fraction == 1.0 else steps)
                    pod = ContinuousPOD(256, compact["original16_s4_mode"], output_cells=64 * bins)
                    pod.trace_fraction = fraction
                    add(pod, "POD", "modal", bins, fraction,
                        extra_steps if fraction == 1.0 and bins == 4 else steps)
                for label, gate, scales, steepness, threshold in (
                    ("rational", rational, compact["scales"], 10.0, 0.02),
                    ("silu-cubic", silu, SCALES, info["spec"]["steepness"], info["threshold"]),
                ):
                    model = ContinuousGate(64 * bins, bins, scales, gate, steepness=steepness)
                    model.threshold, model.trace_fraction = threshold, fraction
                    counts = steps
                    if label == "silu-cubic":
                        model.activation = TABULATED_SILU
                        if bins > 1 and fraction == 1.0:
                            counts = extra_steps
                    add(model, "AE", label, bins, fraction, counts)
    return cases


def audit():
    report = json.loads((OUT / f"{STEM}-campaign.json").read_text())
    rows = {r["id"]: r for r in report["configurations"]}
    old = json.loads((OUT / f"{PREVIOUS}-campaign.json").read_text())
    for r in old["configurations"]:
        current = rows[r["id"]]
        for ref in ("exact_fields", "fine_fields"):
            for field, value in r[ref].items():
                np.testing.assert_allclose(current[ref][field], value, rtol=1e-8, atol=1e-12,
                                           err_msg=r["id"])
    n, frames, end = report["common_cells"], report["times"], report["end_time"]
    x = (np.arange(n) + 0.5) / n
    initial = conserved(exact(x, 0))
    models = archived_models()
    models.update({r["id"]: m for m, r in new_cases(n) + dg64_cases(n)})
    with (OUT / f"{STEM}-points.csv").open() as stream:
        groups, fronts = eligible_fronts(csv.DictReader(stream))
    paired = {(TARGET, k) for k in (PARENT, LOOKUP, COMPACT, FAST)}
    # Include the two 32-element DG controls with conflicting timings in the last sweep.
    for dg_name in ("DG-endpoint-e32-b4-t24", "DG-endpoint-e32-b4-t32"):
        for name in ("lut-AE-endpoint-e32-b2-t20-s2-a1-m1", "lut-AE-endpoint-e32-b4-t24-s2-a1-m1"):
            paired.add((dg_name, name))
    for ref, families in fronts.items():
        for dg in families["DG"]:
            accurate = [a for a in groups["AE"] if a["error"][ref] < dg["error"][ref]]
            if not accurate:
                continue
            faster = [a for a in accurate if a["seconds"] < dg["seconds"]]
            if not faster or not any(a["q75"] < dg["q25"] for a in faster):
                # Choose by full-sweep results before sampling the independent pairs.
                pool = faster or accurate
                for metric in ("seconds", "q75"):
                    paired.add((dg["id"], min(pool, key=lambda a: a[metric])["id"]))
                for name in ("AE-small-rational-e8-b1-s4-t4", "AE-small-rational-e16-b1-s4-t8",
                             FAST, LOOKUP, COMPACT):
                    if any(a["id"] == name for a in pool):
                        paired.add((dg["id"], name))

    def fields(name):
        times, states, budgets = endpoint_rollout(models[name], initial, rows[name]["steps"], frames, end)
        np.testing.assert_allclose(times, np.linspace(0, end, frames), rtol=0, atol=1e-14)
        if np.max(np.abs(budgets)) >= 1e-10:
            raise ValueError(f"Conservation defect for {name}")
        return primitive(states[1:])

    fine = fields(report["baseline_id"])
    analytic = np.stack([exact(x, t) for t in np.linspace(0, end, frames)[1:]])
    targets = []
    geometries = []
    for name in (TARGET, PARENT, LOOKUP, COMPACT, FAST):
        trial = fields(name)
        result = dict(id=name)
        for ref, truth in (("fine", fine), ("exact", analytic)):
            errors = relative_l1(trial, truth).mean(axis=1)
            np.testing.assert_allclose(errors[-1], rows[name][ref+"_mean"], atol=1e-12)
            result[ref+"_mean"] = errors[-1]
            result[ref+"_trajectory_mean"] = errors.mean()
        result["seconds"] = rows[name]["seconds"]
        targets.append(result)
        if name in (LOOKUP, COMPACT):
            label = "Four-cell donor · tabulated SiLU" if name == LOOKUP else "Four-cell donor · compact rational gate"
            geometries.append((label, rows[name], models[name], trial[-1, :, 0]))
    plot_assemblies(geometries, x, fine[-1, :, 0], OUT / f"{STEM}-assembly.png")
    write_table(OUT / f"{STEM}-targets.csv", targets)
    for name in sorted({name for pair in paired for name in pair}):
        endpoint_rollout(models[name], initial, rows[name]["steps"], frames, end)
    result = confirm_pairs(paired, models, rows, initial, frames, end, seed=714047, trials=128)
    control = confirm_pairs([(PARENT, LOOKUP)], models, rows, initial, frames, end, seed=714049, trials=128)
    record = control["pairs"][0]
    result["activation_control"] = dict(
        exact_id=PARENT, tabulated_id=LOOKUP, seed=control["seed"],
        tabulated_faster_trials=record["ae_faster_trials"],
        exact_minus_tabulated_seconds_q25_median_q75=record["dg_minus_ae_seconds_q25_median_q75"],
        trials=[dict(exact_first=t["dg_first"], exact=t["dg"], tabulated=t["ae"]) for t in record["trials"]],
    )
    (OUT / f"{STEM}-pairs.json").write_text(json.dumps(result, indent=1) + "\n")


def plot_timing_check():
    """Show the matched timing differences for the four target comparisons."""
    with (OUT / f"{STEM}-targets.csv").open() as stream:
        targets = {r["id"]: r for r in csv.DictReader(stream)}
    pairs = json.loads((OUT / f"{STEM}-pairs.json").read_text())["pairs"]
    records = {r["ae_id"]: r for r in pairs if r["coarse_id"] == TARGET}
    selected = [(PARENT, "Direct SiLU · 32 steps"), (LOOKUP, "Tabulated SiLU · 32 steps"),
                (COMPACT, "Rational gate · 40 steps"), (FAST, "Rational gate · 28 steps")]
    fig, (ax, summary) = plt.subplots(1, 2, sharey=True, figsize=(10, 3.5),
                                      gridspec_kw={"width_ratios": (2.0, 1)})
    fig.subplots_adjust(left=0.205, right=0.975, top=0.76, bottom=0.24, wspace=0.06)
    fig.suptitle("Paired runs against 64-element, 32-step DG(1)", x=0.02, ha="left",
                 weight="bold", fontsize=15, color="#193340")
    baseline = 100 * float(targets[TARGET]["fine_mean"])
    fig.text(0.02, 0.84, f"128 pairs per model · DG final error against fine DG {baseline:.3f}%",
             color="#475963")
    for i, (name, _) in enumerate(selected):
        row = records[name]
        lo, mid, hi = 1e6 * np.array(row["dg_minus_ae_seconds_q25_median_q75"])
        color = "#007a6c" if mid > 0 else "#4d678b"
        ax.hlines(i, lo, hi, color=color, linewidth=4)
        ax.plot(mid, i, "o", ms=7, color=color)
        summary.text(0.25, i, f'{100 * float(targets[name]["fine_mean"]):.3f}%', ha="center", va="center")
        summary.text(0.76, i, f'{row["ae_faster_trials"]}/128', ha="center", va="center")
    ax.axvline(0, ls="--", color="#71858b", lw=1)
    ax.set_yticks(range(len(selected)), [label for _, label in selected])
    ax.set_ylim(len(selected)-0.5, -0.5)
    ax.set_xlabel("DG runtime minus autoencoder runtime (µs)   →   AE faster")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#cbd4d6", alpha=0.35)
    ax.set_axisbelow(True)
    summary.axis("off")
    summary.text(0.25, 1.03, "Fine-DG error", transform=summary.transAxes, ha="center", weight="bold")
    summary.text(0.76, 1.03, "AE faster", transform=summary.transAxes, ha="center", weight="bold")
    fig.text(0.02, 0.035, "Dots show median paired differences. Bars span the 25th to 75th percentiles.",
             fontsize=10, color="#475963")
    fig.savefig(OUT / f"{STEM}-timings.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true", help="Reuse sweep timings and rerun the paired audit.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if not args.audit_only:
            run(extra_cases=dg64_cases, solve=endpoint_rollout, stem=STEM, repeats=21, seed=163819, title=TITLE)
        audit()
        plot_timing_check()
