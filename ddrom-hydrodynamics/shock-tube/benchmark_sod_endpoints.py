"""Remeasure the full Sod comparison with additional low-cost AE configurations."""

import argparse
import csv
import json
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import relative_l1
from benchmark_sod_recovery import new_cases, run, tuned_gate
from compare_sod_references import archived_models, eligible_fronts, write_table
from continuous_elements import BatchedDG0, BatchedLinearDG, ContinuousGate, ContinuousPOD
from pareto_sod import OUT
from plot_sod_endpoint_assembly import plot_assemblies
from shock_tube import conserved, exact, primitive
from sod_endpoint_elements import common_output, endpoint_rollout
from tune_autoencoder import SCALES
from visualize_pareto import render_fronts


def endpoint_cases(n):
    cases = []

    def add(model, family, blocks, bins, steps, *, fit=None, acoustic=1.0, material=1.0):
        solver = common_output(model, n)
        for count in steps:
            label = f"{family}-endpoint-e{blocks}-b{bins}-t{count}"
            if family == "DG" and acoustic != 1.0:
                label += f"-a{acoustic:g}"
            if fit is not None:
                label += f"-s{fit}-a{acoustic:g}-m{material:g}"
            settings = dict(id=label, method=family, elements=blocks, native_cells=model.cells,
                            output_bins_per_element=bins, steps=count, campaign="endpoint")
            if family == "DG" and bins > 1:
                settings["trace_fraction"] = acoustic
            if fit is not None:
                settings.update(fit_cells=fit, trace_fraction=acoustic, material_fraction=material)
            cases.append((solver, settings))

    selection = json.loads((OUT / "ae-tuning-selection.json").read_text())
    with np.load(OUT / "ae-tuning-weights.npz") as weights, np.load(OUT / "pareto-weights.npz") as pod:
        for blocks in (8, 16, 32, 64):
            steps = [s for s in (4, 8, 12, 16, 20, 24, 32, 40) if s >= 0.45 * blocks]
            add(BatchedDG0(blocks, contact=True), "DG", blocks, 1, steps)
            for bins in (2, 4):
                cells = blocks * bins
                add(BatchedLinearDG(blocks, cells), "DG", blocks, bins, steps)
                if bins == 4:
                    add(ContinuousPOD(cells, pod["original16_s4_mode"]), "POD", blocks, bins, steps)
                for fit in (2, 4):
                    gate, info = tuned_gate(fit, 1, selection, weights)
                    model = ContinuousGate(cells, bins, SCALES, gate, steepness=info["spec"]["steepness"])
                    model.threshold = info["threshold"]
                    add(model, "AE", blocks, bins, steps, fit=fit)

        for blocks in (256, 320, 384, 512):
            steps = [s for s in (120, 160, 200, 240, 280, 320, 400) if s >= 0.43 * blocks]
            bins = 8
            cells = blocks * bins
            add(BatchedDG0(blocks, contact=True), "DG", blocks, 1, steps)
            for fraction in (1.0, 0.875, 0.9375, 0.96875):
                control = BatchedLinearDG(blocks, cells)
                control.trace_fraction = fraction
                add(control, "DG", blocks, bins, steps, acoustic=fraction)
            add(ContinuousPOD(cells, pod["original16_s8_mode"]), "POD", blocks, bins, steps)
            for fit in (2, 4):
                gate, info = tuned_gate(fit, 1, selection, weights)
                for acoustic, material in ((0.875, 0.875), (0.9375, 0.9375), (0.96875, 0.96875),
                                           (0.9375, 0.75), (0.96875, 0.75), (1.0, 0.875)):
                    model = ContinuousGate(cells, bins, SCALES, gate, steepness=info["spec"]["steepness"])
                    model.threshold = info["threshold"]
                    model.trace_fraction = acoustic
                    model.material_fraction = material
                    add(model, "AE", blocks, bins, steps, fit=fit, acoustic=acoustic, material=material)
    return cases


STEM = "sod-ae-endpoints"
TITLE = "Sod shock tube   ·   autoencoder endpoint study"
TARGETS = (
    "DG-size-1123", "DG-size-1124", "DG-cell-constant-e64-s0-k1-f1.00000-t80",
    "DG-polynomial-e256-s0-k2-f0.87500-t240",
)


def confirm_pairs(pairs, models, settings, initial, frames, end, *, seed=90217):
    """Balance solver order within each pair and interleave pairs across rounds."""
    rng = np.random.default_rng(seed)
    pairs = sorted(pairs)
    dg_first = {pair: rng.permutation(32) < 16 for pair in pairs}
    records = {pair: {"coarse_id": pair[0], "ae_id": pair[1], "trials": []} for pair in pairs}
    for i in range(32):
        for j in rng.permutation(len(pairs)):
            pair = pairs[j]
            first = bool(dg_first[pair][i])
            times = {}
            for name in (pair if first else reversed(pair)):
                start = perf_counter()
                output = endpoint_rollout(models[name], initial, settings[name]["steps"], frames, end)
                times[name] = perf_counter() - start
                del output
            records[pair]["trials"].append(dict(dg_first=first, dg=times[pair[0]], ae=times[pair[1]]))
    for record in records.values():
        differences = [r["dg"] - r["ae"] for r in record["trials"]]
        record["ae_faster_trials"] = sum(delta > 0 for delta in differences)
        record["dg_minus_ae_seconds_q25_median_q75"] = np.percentile(differences, [25, 50, 75]).tolist()
    return dict(seed=seed, pairs=list(records.values()))


def audit_targets(confirm=False):
    """Compare the original four controls even when one has left the coarse front."""
    report = json.loads((OUT / f"{STEM}-campaign.json").read_text())
    settings = {r["id"]: r for r in report["configurations"]}
    with (OUT / f"{STEM}-points.csv").open() as stream:
        groups, fronts = eligible_fronts(csv.DictReader(stream))
    # Every previous competitor stays eligible and must reproduce both errors.
    with (OUT / "sod-local-points.csv").open() as stream:
        for old in csv.DictReader(stream):
            current = settings[old["id"]]
            for key in ("fine_mean", "exact_mean"):
                np.testing.assert_allclose(current[key], float(old[key]), rtol=1e-6,
                                           atol=1e-11, err_msg=old["id"])
    render_fronts(groups, fronts, OUT / f"{STEM}-fronts.png", TITLE)
    n, frames, end = report["common_cells"], report["times"], report["end_time"]
    models = archived_models()
    models.update({row["id"]: model for model, row in new_cases(n) + endpoint_cases(n)})
    x = (np.arange(n) + 0.5) / n
    initial = conserved(exact(x, 0))

    def fields(name):
        times, states, budgets = endpoint_rollout(models[name], initial, settings[name]["steps"], frames, end)
        np.testing.assert_allclose(times, np.linspace(0, end, frames), rtol=0, atol=1e-14)
        if not np.max(np.abs(budgets)) < 1e-10:
            raise ValueError(f"Conservation check failed for {name}")
        return primitive(states[1:])

    refs = {"fine": fields(report["baseline_id"]),
            "exact": np.stack([exact(x, t) for t in np.linspace(0, end, frames)[1:]])}
    results = []
    pairs = set()
    selections = []
    dg_by_id = {r["id"]: r for r in groups["DG"]}
    for name in TARGETS:
        dg = dg_by_id[name]
        dg_fields = fields(name)
        for ref, truth in refs.items():
            accurate = [r for r in groups["AE"] if r["error"][ref] < dg["error"][ref]]
            best = min(accurate, key=lambda r: r["seconds"], default=None)
            if confirm and best:
                pairs.add((name, best["id"]))
            dg_trajectory = relative_l1(dg_fields, truth).mean(axis=1)
            np.testing.assert_allclose(dg_trajectory[-1], dg["error"][ref], rtol=1e-8)
            row = dict(coarse_id=name, reference=ref,
                       on_current_front=any(r["id"] == name for r in fronts[ref]["DG"]),
                       coarse_error=dg["error"][ref], coarse_seconds=dg["seconds"],
                       coarse_q25=dg["q25"], coarse_q75=dg["q75"],
                       coarse_mean_over_times=float(dg_trajectory.mean()),
                       ae_id="", ae_error="", ae_seconds="", ae_q25="", ae_q75="",
                       strict_win=False, separated_iqr="", ae_mean_over_times="")
            if best:
                ae_trajectory = relative_l1(fields(best["id"]), truth).mean(axis=1)
                np.testing.assert_allclose(ae_trajectory[-1], best["error"][ref], rtol=1e-8)
                row.update(ae_id=best["id"], ae_error=best["error"][ref], ae_seconds=best["seconds"],
                           ae_q25=best["q25"], ae_q75=best["q75"],
                           strict_win=best["seconds"] < dg["seconds"],
                           separated_iqr=best["q75"] < dg["q25"],
                           ae_mean_over_times=float(ae_trajectory.mean()))
            results.append(row)
        if name in (TARGETS[0], TARGETS[-1]):
            fastest = min((r for r in groups["AE"] if r["error"]["fine"] < dg["error"]["fine"]),
                          key=lambda r: r["seconds"])
            ae_id = fastest["id"]
            label = "Fast DG(0) target" if name == TARGETS[0] else "0.27471% fine-DG target"
            selections.append((label, settings[ae_id], models[ae_id], fields(ae_id)[-1, :, 0]))
    plot_assemblies(selections, x, refs["fine"][-1, :, 0])
    write_table(OUT / f"{STEM}-targets.csv", results)
    if confirm:
        # Include the fastest new coarse point even when the four original
        # targets have left the front. Confirm both accuracy references.
        for ref in refs:
            fastest = min(fronts[ref]["DG"], key=lambda r: r["seconds"])
            accurate = [r for r in groups["AE"] if r["error"][ref] < fastest["error"][ref]]
            if accurate:
                pairs.add((fastest["id"], min(accurate, key=lambda r: r["seconds"])["id"]))
        close_pairs = set()
        uncovered = set()
        covers_all = True
        for ref, families in fronts.items():
            for dg in families["DG"]:
                matches = [r for r in groups["AE"] if r["seconds"] < dg["seconds"]
                           and r["error"][ref] < dg["error"][ref]]
                if not matches:
                    covers_all = False
                    accurate = [r for r in groups["AE"] if r["error"][ref] < dg["error"][ref]]
                    if accurate:
                        uncovered.add((dg["id"], min(accurate, key=lambda r: r["seconds"])["id"]))
                elif not any(r["q75"] < dg["q25"] for r in matches):
                    close_pairs.add((dg["id"], min(matches, key=lambda r: r["seconds"])["id"]))
        if covers_all:
            pairs.update(close_pairs)
        for name in sorted({name for pair in pairs | uncovered for name in pair}):
            fields(name)
        confirmation = confirm_pairs(pairs, models, settings, initial, frames, end)
        confirmation["uncovered"] = confirm_pairs(uncovered - pairs, models, settings,
                                                  initial, frames, end, seed=90219)
        path = OUT / f"{STEM}-confirmation.json"
        path.write_text(json.dumps(confirmation, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="Replay the targets using saved timings.")
    parser.add_argument("--confirm", action="store_true", help="Retime the target pairs on a replay.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if not args.report_only:
            run(extra_cases=endpoint_cases, solve=endpoint_rollout, stem=STEM, title=TITLE)
        audit_targets(confirm=args.confirm or not args.report_only)
