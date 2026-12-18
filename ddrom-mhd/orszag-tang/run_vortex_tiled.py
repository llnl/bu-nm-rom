"""Transfer a shared curl POD from 3x3 MHD cases to withheld native runs."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu

from vortex import layouts, pressure
from vortex_native import FRAMES, SAVE_DT, TEST, TRAIN, NativeCase
from ot_admissibility import Admissibility
from ot_pod import fit_shared_pod
from ot_rom import OTDDROMModel


class Projection:
    """Solve the explicit VL2 least-squares problem with a fixed DD decoder."""

    def __init__(self, rom):
        self.rom = rom
        v = rom.decoder
        self.factor = splu((v.T @ v).tocsc())

    def project(self, state):
        """Minimize ||reference + V z - state|| in the six conserved/face fields."""
        delta = self.rom.fom._state(state).ravel() - self.rom.reference
        z = self.factor.solve(self.rom.decoder.T @ delta)
        return self.rom.decode_global(z).reshape(state.shape), z


def stats(model, state, truth):
    rho = float(state[:, 0].min())
    p = float(pressure(model, state).min()) if rho > 0 else None
    return dict(relative_error=float(np.linalg.norm(state-truth)/np.linalg.norm(truth)),
                min_density=rho, min_pressure=p, max_div_b=float(abs(model.div_b(state)).max()),
                admissible=bool(rho > 0 and p > 0))


def rollout(projection, intervals, correction=None, *, subcycle=False):
    """Yield output frames until the first invalid candidate. No test fields enter here."""
    model = projection.rom.fom
    state = projection.rom.reference.reshape(model.shape)
    cycle, time, retries = 0, 0.0, 0
    for frame, steps in enumerate(intervals, 1):
        pending = [(float(dt), 0) for dt in reversed(steps)]
        while pending:
            dt, depth = pending.pop()
            try:
                candidate = model.step(state, dt)
            except ValueError as exc:
                if "Athena++ floor" not in str(exc):
                    raise
                if subcycle and depth < 4:
                    # No state has been accepted. Replace this failed attempt by
                    # two half steps with the same combined output interval.
                    pending.extend([(dt/2, depth+1)] * 2)
                    retries += 1
                    continue
                yield dict(cycle=cycle+1, time=time+dt, retries=retries,
                           failure="VL2 stage reached a floor"), None, None
                return
            cycle += 1
            time += dt
            state, z = projection.project(candidate)
            if correction is not None:
                state, z = correction.correct(state, z)
            rho = float(state[:, 0].min())
            p = float(pressure(model, state).min()) if rho > 0 else None
            if rho <= 0 or p <= 0:
                yield dict(cycle=cycle, time=time, retries=retries, failure="inadmissible projection",
                           min_density=rho, min_pressure=p), None, None
                return
        yield dict(frame=frame, cycle=cycle, time=time, retries=retries), state, z


def evaluate(case, pod, out, *, replay=False, positivity=False, subcycle=False):
    model = case.model
    intervals = case.intervals()
    initial = case.frame(0)
    summary = dict(case=case.folder.name, rank=pod.rank, initial=case.check_initial())
    projector = Projection(OTDDROMModel(model, initial, pod))
    correction = Admissibility(projector) if positivity else None
    # Complete the predictive run first. Save the accepted reduced coordinates only.
    history, coords = {}, [np.zeros(projector.rom.reduced_layout.size)]
    for info, state, z in rollout(projector, intervals, correction, subcycle=subcycle):
        if state is None:
            summary["failure"] = info
            break
        history[info["frame"]] = info
        coords.append(z)
    summary["accepted_outputs"] = len(history)
    stem = f"{case.n}_{case.index:03d}_r{pod.rank}"
    if positivity:
        stem += "_positive"
        summary.update(corrected_steps=correction.steps, correction_iterations=correction.iterations,
                       density_bound=correction.density, pressure_bound=correction.pressure)
    if subcycle:
        stem += "_subcycle"
        summary["bisections"] = info["retries"]
    np.savez_compressed(out / f"prediction_{stem}.npz", z=coords, initial=initial,
                        time=np.arange(len(coords))*SAVE_DT)
    # Independent diagnostics. Never reset the ROM using a withheld state.
    rows, q = [], initial
    for j, steps in enumerate(intervals, 1):
        truth = case.frame(j)
        projected, _ = projector.project(truth)
        row = dict(frame=j, time=j*SAVE_DT)
        for name, value in stats(model, projected, truth).items():
            row["best_" + name] = value
        if j in history:
            prediction = projector.rom.decode_global(coords[j]).reshape(model.shape)
            row.update(stats(model, prediction, truth))
            drift = (prediction-initial).mean(axis=(0, 2, 3))
            row.update(density_drift=drift[0], mx_drift=drift[1], my_drift=drift[2],
                       energy_drift=drift[3])
        if replay:
            for dt in steps:
                q = model.step(q, dt)
            row.update(replay_error=float(np.linalg.norm(q-truth)/np.linalg.norm(truth)),
                       replay_max_abs=float(abs(q-truth).max()))
        rows.append(row)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (out / f"diagnostics_{stem}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary.update(best_final_error=rows[-1]["best_relative_error"],
                   best_peak_error=max(r["best_relative_error"] for r in rows),
                   invalid_best_frames=sum(not r["best_admissible"] for r in rows))
    if history:
        summary["last_output_error"] = rows[len(history)-1]["relative_error"]
        summary["peak_error"] = max(r["relative_error"] for r in rows[:len(history)])
        summary["peak_div_b"] = max(r["max_div_b"] for r in rows[:len(history)])
        summary["max_abs_mean_drift"] = max(abs(r[k]) for r in rows[:len(history)]
                                           for k in ("density_drift", "mx_drift", "my_drift", "energy_drift"))
    if replay:
        summary["peak_replay_error"] = max(r["replay_error"] for r in rows)
        summary["final_replay_error"] = rows[-1]["replay_error"]
    (out / f"summary_{stem}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run(root, *, rank=20, replay=False, positivity=False, subcycle=False):
    root = Path(root)
    train = [NativeCase(root, *key) for key in TRAIN]
    for case in train:
        if layouts(case.n)[1][case.index] != "train":
            raise ValueError("Unexpected training split")
        case.check_initial()
    snapshots = [[case.frame(j) for j in range(0, FRAMES, 10)] for case in train]
    pod = fit_shared_pod(train[0].model, snapshots, rank)
    pod.save(root / f"tiled_r{rank}.npz")
    for key in TEST:
        case = NativeCase(root, *key)
        if layouts(case.n)[1][case.index] != "test":
            raise ValueError("Unexpected test split")
        result = evaluate(case, pod, root, replay=replay, positivity=positivity, subcycle=subcycle)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/vortex"))
    parser.add_argument("--rank", type=int, default=20, help="shared modes per unit tile")
    parser.add_argument("--replay", action="store_true", help="also advance the full DD model")
    parser.add_argument("--positivity", action="store_true", help="enforce reduced density/pressure bounds")
    parser.add_argument("--subcycle", action="store_true", help="bisect failed VL2 attempts up to four times")
    run(**vars(parser.parse_args()))
