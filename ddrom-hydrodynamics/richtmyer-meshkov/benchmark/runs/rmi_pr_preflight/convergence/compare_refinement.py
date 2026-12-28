"""Compare full-order RMI refinements on common space and time grids."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from run_refinement import REFERENCE, ROOT, digest, json_record, tag


SCORING = ROOT / "runs/rmi_dg_fine_20261225"
DONOR_TOOLS = ROOT / "runs/rmi_dg_eqp_20261225"
sys.path[:0] = [str(SCORING), str(SCORING / "audit"), str(DONOR_TOOLS)]
from persistent_folds import compare_height, diagnose, track
from score import amp, fields, lift, overlap


METRICS = ("density", "velocity", "concentration", "vorticity",
           "interface_amplitude", "mixing_layer_concentration")
REFERENCE_KEY = (1536, .25)
ARCHIVE_KEY = (768, .50)
TESTS = {
    "spatial_fixed_nominal_dt": [((384, .125), (768, .25)), ((768, .25), (1536, .50))],
    "spatial_smaller_nominal_dt": [((768, .125), (1536, .25))],
    "temporal_n768": [((768, .50), (768, .25)), ((768, .25), (768, .125))],
    "temporal_n1536": [((1536, .50), (1536, .25))],
}


class Run:
    def __init__(self, directory):
        self.directory = directory
        self.summary = json.loads((directory / "summary.json").read_text())
        self.cfg = self.summary["config"]
        self.nx = self.cfg["nx"]
        self.ny = self.cfg["ny"]
        self.dx = self.cfg["width"] / self.nx
        self.dy = self.cfg["height"] / self.ny
        if directory == REFERENCE:
            path = directory / "trajectory.npz"
            if digest(path) != self.summary["trajectory_sha256"]:
                raise ValueError("Archived trajectory bytes changed")
            with np.load(path, allow_pickle=False) as arrays:
                self.times = arrays["times"]
                states = arrays["states"]
                np.testing.assert_array_equal(states[:, :self.ny//2], states[:, self.ny//2:])
                self.period = states[:, :self.ny//2]
            self.stage = {}
        else:
            path = directory / "period-states.npy"
            stage = directory / "stage-evidence.npz"
            if (digest(path) != self.summary["period_states_sha256"]
                    or digest(stage) != self.summary["stage_evidence_sha256"]):
                raise ValueError(f"Trajectory or stage evidence changed in {directory}")
            self.period = np.load(path, allow_pickle=False, mmap_mode="r")
            with np.load(stage, allow_pickle=False) as arrays:
                self.times = arrays["times"]
                self.stage = dict(steps=len(arrays["steps"]), max_dt=float(arrays["steps"].max()),
                                  median_dt=float(np.median(arrays["steps"])))
        np.testing.assert_allclose(self.times, np.linspace(0., 5.2, 105), rtol=0., atol=1e-14)
        if self.period.shape != (len(self.times), self.ny//2, self.nx, 5):
            raise ValueError(f"Unexpected periodic array shape: {directory}")

    def readout(self, index, ym, xm):
        native = fields(self.period[index], self.dx, self.dy)
        # Full-domain mode two restricts to mode one on its exact half-height period.
        amplitude = amp(native["concentration"], self.dx, self.cfg["mode"]//2)
        return {key: lift(value, ym, xm) for key, value in native.items()} | {"interface_amplitude": amplitude}

    def folded_rows(self):
        # Match the original FP32 full-domain threshold arithmetic.
        fraction = (self.period[..., 4] / self.period[..., 0]).astype(np.float32)
        full = np.concatenate((fraction, fraction), axis=1)
        _, _, _, mask, branches = diagnose(full, self.dx, self.dy)
        return mask, branches


def end_branches(case, reference, saved, n):
    mask, branches = saved[case]
    other_mask, other_branches = saved[reference]
    # Use common y cell centers to compare branches only where both runs fold.
    ordinates = (np.arange(n) + .5) / n
    ix = (ordinates * mask.shape[1]).astype(int)
    jx = (ordinates * other_mask.shape[1]).astype(int)
    active = mask[-1, ix] & other_mask[-1, jx]
    end = len(mask) - 1
    shifts = []
    unmatched = 0
    for i, j in zip(ix[active], jx[active], strict=True):
        left, right = branches[end, i], other_branches[end, j]
        if len(left) != len(right):
            unmatched += 1
            continue
        for a, b in zip(left, right, strict=True):
            shifts.extend(abs(x-y) for x, y in zip((*a["x_bounds"], a["turn_x"]),
                                                    (*b["x_bounds"], b["turn_x"]), strict=True))
    return dict(terminal_max_axial_shift=max(shifts, default=None),
                shared_terminal_sample_rows=int(active.sum()), unmatched_branch_rows=unmatched)


def evaluation(runs):
    highest = runs[REFERENCE_KEY]
    maps = {key: (overlap(run.ny//2, highest.ny//2), overlap(run.nx, highest.nx))
            for key, run in runs.items()}
    tests = [(study, a, b) for study, pairs in TESTS.items() for a, b in pairs]
    tests += [("against_finest", key, REFERENCE_KEY) for key in runs if key != REFERENCE_KEY]
    names = [(study, tag(*a), tag(*b)) for study, a, b in tests]
    interaction = ("space_time_interaction", "two_by_two_contrast", tag(*REFERENCE_KEY))
    accumulators = {name: {m: ([], []) for m in METRICS} for name in (*names, interaction)}
    for i in range(len(highest.times)):
        streams = {key: run.readout(i, *maps[key]) for key, run in runs.items()}
        mask = (streams[REFERENCE_KEY]["concentration"] >= .05) & (streams[REFERENCE_KEY]["concentration"] <= .95)

        def accumulate(name, primary, diff):
            for metric in METRICS:
                if metric == "mixing_layer_concentration":
                    delta = diff["concentration"][mask]
                    val = primary["concentration"][mask]
                else:
                    delta = diff[metric]
                    val = primary[metric]
                numer, denom = accumulators[name][metric]
                numer.append(float(np.sum(delta * delta)))
                denom.append(float(np.sum(val * val)))

        for name, (_, a, b) in zip(names, tests, strict=True):
            x, y = streams[a], streams[b]
            accumulate(name, y, {field: x[field] - value for field, value in y.items()})
        a, b, c, d = (streams[key] for key in ((1536, .50), (1536, .25), (768, .25), (768, .125)))
        accumulate(interaction, b, {key: a[key] - value - (c[key] - d[key]) for key, value in b.items()})

    def errors(series):
        return {metric: float(100 * np.sqrt(np.trapezoid(numer, highest.times) / np.trapezoid(denom, highest.times)))
                for metric, (numer, denom) in series.items()}

    rows = [dict(study=study, candidate=a, reference=b, **errors(series))
            for (study, a, b), series in accumulators.items()]
    return rows, accumulators


def figures(rows, fold_rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def series(study):
        return [row for row in rows if row["study"] == study]

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharex=False)
    for axis, metric in zip(axes.flat, METRICS, strict=True):
        spatial = series("spatial_fixed_nominal_dt")
        temporal = series("temporal_n768")
        labels = ["384→768", "768→1536", "768\n.50→.25", "768\n.25→.125", "1536\n.50→.25"]
        values = [row[metric] for row in spatial + temporal + series("temporal_n1536")]
        axis.bar(range(len(values)), values, color=["#206483"] * 2 + ["#9b5821"] * 3)
        axis.set_yscale("log")
        axis.set_xticks(range(len(labels)), labels, fontsize=8)
        axis.set_title(metric.replace("_", " ").capitalize(), loc="left", fontsize=11)
        axis.grid(axis="y", alpha=.23)
        axis.set_axisbelow(True)
    axes[0, 0].set_ylabel("Relative space–time error (%)")
    axes[1, 0].set_ylabel("Relative space–time error (%)")
    fig.suptitle("Richtmyer–Meshkov full DG refinement through t = 5.2", fontsize=16, x=.075, ha="left")
    fig.text(.075, .905, "Spatial comparisons in blue, CFL comparisons in orange. The first two bars hold nominal physical dt fixed.",
             fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(destination/"convergence.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    matched = {}
    for row in fold_rows:
        key = tuple(row["mesh"]), tuple(row["row_counts_by_time"])
        matched.setdefault(key, []).append(int(row["case"].split("-c")[1]) / 1000)
    for ((nx, ny), counts), cfl in matched.items():
        label = f"{nx} × {ny}  ·  CFL " + ", ".join(f"{c:g}" for c in sorted(cfl))
        ax.plot(np.linspace(0., 5.2, 105), np.array(counts) / ny, label=label, lw=1.65)
    ax.set(xlim=(0., 5.2), xlabel="Time", ylabel="Persistent folded transverse height",
           title="Persistent tracer overturn across full DG refinements")
    ax.grid(alpha=.22)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(destination/"folds.png", dpi=170)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--replay-baseline", action="store_true",
                     help="Compare with the replayed n768-c500 run")
    args = cli.parse_args()
    keys = {a for pairs in TESTS.values() for pair in pairs for a in pair}
    runs = {
        key: Run(REFERENCE if key == ARCHIVE_KEY and not args.replay_baseline else args.runs / tag(*key))
        for key in sorted(keys)
    }
    with threadpool_limits(1):
        rows, accumulators = evaluation(runs)
        fold_data = {key: run.folded_rows() for key, run in runs.items()}
    fold_rows = []
    highest = runs[REFERENCE_KEY]
    fine_mask = fold_data[REFERENCE_KEY][0]
    for key, run in runs.items():
        mask, _ = fold_data[key]
        fold_rows.append(dict(case=tag(*key), mesh=[run.nx, run.ny], native_ny=run.ny,
                              **track(run.times, mask, run.dy), **compare_height(run.times, fine_mask, mask, 1.),
                              **end_branches(key, REFERENCE_KEY, fold_data, highest.ny)))
    args.output.mkdir(parents=True)
    with (args.output / "discrepancies.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_record(args.output / "folds.json", fold_rows)
    record = {"baseline_timing_seconds": 8.245348957832903, "accuracy_reference": tag(*REFERENCE_KEY),
              "comparison_grid": [highest.nx, highest.ny], "times": highest.times.tolist(),
              "domain": [4., 1.], "common_support": "Exact overlap of native piecewise-constant derived fields on the 1536 × 384 mesh",
              "vorticity": "Centered native derivatives with periodic y, then overlap onto the common grid",
              "mixing_layer": "Fixed mask where finest-run tracer is between .05 and .95",
              "norm": "Relative space-time L2 with trapezoidal time integration",
              "records": {tag(*key): {"path": str(run.directory), "summary_sha256": digest(run.directory/"summary.json"),
                                      "config": run.cfg, "stage": run.stage} for key, run in runs.items()},
              "discrepancies": rows, "frame_squared_norms": [
                  dict(study=kind, candidate=a, reference=b, metrics=series)
                  for (kind, a, b), series in accumulators.items()]}
    json_record(args.output / "details.json", record)
    figures(rows, fold_rows, args.output)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
