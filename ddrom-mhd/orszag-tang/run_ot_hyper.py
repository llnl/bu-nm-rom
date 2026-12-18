"""Validation sweep, fixed-configuration benchmarks and reproducible hyper-ROM diagnostics."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import process_time

import numpy as np

from vortex_native import NativeCase
from ot_baselines import native_baseline
from ot_hyper import Config, HyperROM, load_trial
from ot_labels import AUTOENCODER, POD
from run_vortex_tiled import stats
from run_ot_pareto import summarize, write_csv


def case_at(root, index, patch=None):
    if index in (0, 120, 11, 60):
        return NativeCase(root/"vortex512", 1, index, 512, patch, 101)
    return NativeCase(root/"hyper/data", 1, index, 512, patch, 11)


def evaluate(case, folder, cfg, frames, repeats=1, save=None):
    q0, truth, model = case.frame(0), case.frame(frames), case.model
    trial = load_trial(folder, cfg, case.index)
    setup = process_time()
    rom = HyperROM(model, q0, cfg, *trial)
    setup = process_time()-setup
    name = f"p{cfg.patch}_r{cfg.rank}_{cfg.network}_d{cfg.dimension}_w{cfg.windows}_s{cfg.steps}"
    family = POD if cfg.network == "linear" else AUTOENCODER
    row = dict(name=name, family=family, case=case.index, time=.01*frames, setup=setup,
               **{("requested_steps" if k == "steps" else k): v for k, v in asdict(cfg).items()})
    times = []
    for _ in range(repeats):
        start = process_time()
        q, z, info, history = rom.forecast(frames, collect=True)
        times.append(process_time()-start)
        if info["status"] != "ok":
            row.update(status="failed", reason=info["reason"], reached=info["time"])
            return row
    row.update(info)
    row["time"] = .01*frames
    # Report the minima across all accepted steps as well as the terminal minima.
    fields = stats(model, q, truth)
    row.update(path_min_density=row["min_density"], path_min_pressure=row["min_pressure"])
    row.update(fields)
    if not fields["admissible"] or row["path_min_density"] < .1 or row["path_min_pressure"] < .04:
        raise RuntimeError("Accepted a state outside the required positivity bounds")
    drift = (q-q0).mean(axis=(0, 2, 3))
    row.update(cpu=float(np.median(times)), samples=times, density_drift=float(drift[0]),
               energy_drift=float(drift[3]), coordinates=z.size,
               window_fraction=len(rom.sampler.origins)*16/model.nx**2,
               predictor_fraction=len(rom.sampler.origins)*81/model.nx**2)
    if save:
        np.savez_compressed(save/f"{name}_{case.index:03d}.npz", z=np.stack(history),
                            origins=rom.sampler.origins, config=json.dumps(asdict(cfg)))
    return row


def validation(root, models, out, frames):
    rows = []
    for folder in sorted(models.glob("p*_r*")):
        info = json.loads((folder/"training.json").read_text())
        p, r = info["patch"], info["rank"]
        case = case_at(root, 40, p)
        nets = ["linear", "silu2", "tanh1", "sigmoid3", "sparse", "band"]
        specs = [(12, 32, 2), (20, 64, 3), (20, 96, 8)] if frames == 1 else [
            (24, 48, 3), (32, 80, 4), (40, 96, 6), (56, 128, 8)]
        if frames > 1 and p == 16:
            specs.extend([(32, 48, 4), (30, 64, 4)])
        for d, w, s in specs:
            for net in nets:
                cfg = Config(p, r, net, d, w, s, 1)
                rows.append(evaluate(case, models, cfg, frames))
        if frames == 1:
            for net in ("linear", "sparse"):
                cfg = Config(p, r, net, 0, 1 if p == 8 else 4, 4, 1, 1.e-4)
                rows.append(evaluate(case, models, cfg, frames))
        write_csv(out/"validation.csv", rows)
        print("validation", folder.name, len(rows), flush=True)


def baselines(binary, root, tests, frames, repeats, out):
    rows = []
    for index in tests:
        case = case_at(root, index)
        case.check_initial()
        truth = case.frame(frames)
        for n in [512, 256, 128, 64]:
            q, count, times, transfer = native_baseline(binary, case, n, repeats, frames)
            cpu = float(np.median(np.array(times)+transfer))
            if n == 512:
                base = cpu
            values = stats(case.model, case.model.from_fom_state(q), truth)
            row = dict(name=f"Athena++ {n}", family="Athena++", case=index, time=.01*frames,
                       status="ok" if values["admissible"] else "failed", steps=count, cpu=cpu,
                       speedup=base/cpu, samples=times, transfer=transfer, **values)
            rows.append(row)
            write_csv(out/"native.csv", rows)
            print(index, n, row["relative_error"], cpu, flush=True)
    (out/"native.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")


def benchmark(config, root, models, tests, frames, repeats, out):
    rows = json.loads((out/"native.json").read_text())
    base = {r["case"]: r["cpu"] for r in rows if r["name"] == "Athena++ 512"}
    if (set(tests) != set(base) or len(tests) != len(set(tests))
            or any(r["time"] != .01*frames for r in rows)):
        raise ValueError("Unpaired native timings")
    for entry in json.loads(config.read_text()):
        cfg = Config(**entry)
        for i in tests:
            row = evaluate(case_at(root, i, cfg.patch), models, cfg, frames, repeats, out)
            if row["status"] == "ok":
                row["speedup"] = base[i]/row["cpu"]
            rows.append(row)
            print(i, row["name"], row.get("relative_error"), row.get("speedup"), flush=True)
            write_csv(out/"measurements.csv", rows)
    summary = summarize(rows, tests)
    write_csv(out/"pareto.csv", summary)
    (out/"study.json").write_text(json.dumps(dict(tests=tests, frames=frames, measurements=rows,
        summary=summary), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["validation", "baselines", "benchmark"])
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--models", type=Path, default=Path("results/hyper/models"))
    parser.add_argument("--out", type=Path, default=Path("results/hyper/short"))
    parser.add_argument("--tests", type=int, nargs="+", default=[24, 79])
    parser.add_argument("--frames", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--binary", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.repeats < 1:
        parser.error("Need positive repeat count")
    if args.action == "validation":
        validation(args.root, args.models, args.out, args.frames)
    elif args.action == "baselines":
        if not args.binary:
            parser.error("Supply --binary for native baselines")
        baselines(args.binary, args.root, args.tests, args.frames, args.repeats, args.out)
    else:
        if not args.config:
            parser.error("Supply --config for paired forecasts")
        benchmark(args.config, args.root, args.models, args.tests, args.frames, args.repeats, args.out)
