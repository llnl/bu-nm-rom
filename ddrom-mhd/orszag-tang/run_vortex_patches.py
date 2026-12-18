"""Native MHD fields with shared POD on smaller, nonoverlapping DD patches."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from vortex_native import NativeCase, SAVE_DT, TEST, TRAIN
from ot_patches import PatchDecoder, PatchProjection, fit_patch_pod
from run_vortex_tiled import rollout, stats


def cases(root, tiled=False, cells=512):
    """The sweep uses opposite parameter corners for training and holds out i01_j00."""
    if tiled:
        return tuple([NativeCase(root, n, k, cells) for n, k in split] for split in (TRAIN, TEST))
    return ([NativeCase(root, 1, k, cells, frames=101) for k in (0, 120)],
            [NativeCase(root, 1, 11, cells, frames=101)])


def compare(case, pod, out, predict_frames, replay=False):
    """Separate time integration from offline least-squares fits of withheld snapshots."""
    if not 0 <= predict_frames < case.frames:
        raise ValueError("Invalid number of predictive output intervals")
    intervals = case.intervals()
    initial = case.frame(0)
    model = case.model
    rom = PatchDecoder(model, initial, pod)
    projector = PatchProjection(rom)
    stem = f"{case.n}_{case.index:03d}_p{case.patch}_r{pod.rank}"
    summary = dict(case=case.folder.name, cells_per_vortex=case.cells, patch=case.patch,
                   patches=model.shape[0], rank=pod.rank, reduced_dofs=rom.size,
                   full_dofs=initial.size, end_time=(case.frames-1)*SAVE_DT,
                   requested_outputs=predict_frames)
    if replay:
        q = initial
        for dt in intervals[0]:
            q = model.step(q, dt)
        native = case.frame(1)
        err = np.linalg.norm(q-native)/np.linalg.norm(native)
        summary.update(replay_cycles=len(intervals[0]), replay_error=float(err))
        if not err < 1e-10:
            raise RuntimeError(f"DD replay error {err} exceeds tolerance")
    coordinates = [np.zeros(rom.size)]
    for info, state, z in rollout(projector, intervals[:predict_frames]):
        if state is None:
            summary["failure"] = info
            break
        coordinates.append(z)
    accepted = len(coordinates)-1
    summary.update(accepted_outputs=accepted, last_prediction_time=accepted*SAVE_DT)
    np.savez_compressed(out / f"prediction_{stem}.npz", z=coordinates,
                        time=np.arange(accepted+1)*SAVE_DT)

    # Every withheld frame is read for reporting only after the forecast.
    rows = []
    for j in range(1, case.frames):
        truth = case.frame(j)
        best, _ = projector.project(truth)
        row = dict(frame=j, time=j*SAVE_DT)
        row.update({"fit_"+k: v for k, v in stats(model, best, truth).items()})
        if j <= accepted:
            predicted = rom.decode_global(coordinates[j]).reshape(model.shape)
            row.update(stats(model, predicted, truth))
            drift = (predicted-initial).mean(axis=(0, 2, 3))
            row.update(density_drift=drift[0], energy_drift=drift[3])
        rows.append(row)
    summary.update(final_fit_error=rows[-1]["fit_relative_error"],
                   mean_fit_error=float(np.mean([r["fit_relative_error"] for r in rows])),
                   peak_fit_error=max(r["fit_relative_error"] for r in rows),
                   invalid_fits=sum(not r["fit_admissible"] for r in rows),
                   peak_fit_div_b=max(r["fit_max_div_b"] for r in rows))
    if accepted:
        summary["last_prediction_error"] = rows[accepted-1]["relative_error"]
    with (out / f"diagnostics_{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / f"summary_{stem}.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary


def run(root, *, binary=None, patches=(16, 32), rank=20, budget=None, stride=5,
        predict_frames=1, replay=False, tiled=False, cells=512):
    train, test = cases(root, tiled, cells)
    if not patches or rank < 1 or stride < 1:
        raise ValueError("Expected positive patch sizes, rank and training stride")
    plan = {}
    for patch in patches:
        per_unit = replace(train[0], patch=patch).model.shape[0] // train[0].n**2
        if budget is not None and (budget < per_unit or budget % per_unit):
            raise ValueError("Budget per vortex must be a multiple of the number of patches")
        plan[patch] = sorted({rank, budget//per_unit} if budget is not None else {rank})
        if max(plan[patch]) > 5*patch**2:
            raise ValueError("Rank exceeds local feature count")
    for case in train + test:
        if binary:
            case.generate(binary)
        print(case.folder.name, case.check_initial(), flush=True)
    out = root / ("tiled" if tiled else "sweep") / f"stride_{stride}"
    out.mkdir(parents=True, exist_ok=True)
    # Keep the short comparison available after a full forecast attempt.
    diagnostics = out / "forecast" if predict_frames == test[0].frames-1 else out
    diagnostics.mkdir(exist_ok=True)
    results = []
    for patch, ranks in plan.items():
        training = [replace(case, patch=patch) for case in train]
        basis = fit_patch_pod(training, max(ranks), stride)
        for r in ranks:
            pod = basis.truncate(r)
            pod.save(out / f"pod_p{patch}_r{r}.npz")
            for case in test:
                result = compare(replace(case, patch=patch), pod, diagnostics, predict_frames,
                                 replay=replay and r == ranks[0])
                print(json.dumps(result), flush=True)
                results.append(result)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/vortex512"))
    parser.add_argument("--binary", type=Path, help="Generate fresh ot_parameterized runs first")
    parser.add_argument("--cells", type=int, default=512, help="native cells per unit length")
    parser.add_argument("--patches", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--rank", type=int, default=20)
    parser.add_argument("--budget", type=int, help="also fit equal total DOFs per unit vortex")
    parser.add_argument("--stride", type=int, default=5, help="training output stride")
    parser.add_argument("--predict-frames", type=int, default=1, help="VL2 intervals from t=0")
    parser.add_argument("--replay", action="store_true", help="verify full DD through t=0.01")
    parser.add_argument("--tiled", action="store_true", help="use the 3x3 to 6x6 cases instead")
    run(**vars(parser.parse_args()))
