"""Paired POD-DDFEM, autoencoder DDFEM and original Athena++ forecasts on native OT data."""
import argparse
import csv
import json
from pathlib import Path
from time import process_time

import numpy as np

from vortex import pressure
from vortex_native import NativeCase, SAVE_DT
from ot_baselines import native_baseline
from ot_graph import Graph, GraphProjection
from ot_labels import AUTOENCODER, POD, forecast_file
from ot_patches import PatchDecoder, PatchProjection
from ot_pod import SharedPOD, _curl_features
from ot_windows import PositiveStep, Windows
from run_vortex_tiled import stats


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def models(directory, patch, rank, tests):
    stem = directory / f"p{patch}_r{rank}"
    graph = Graph.load(stem.with_suffix(".graph.npz"))
    basis = SharedPOD.load(stem.with_suffix(".pod.npz"))
    if graph.rank != rank or graph.meta["patch"] != patch:
        raise ValueError("Wrong graph for requested patch and rank")
    if set(graph.meta["train"]).intersection(tests):
        raise ValueError("Training and test trajectories must be disjoint")
    return basis, graph


def predict(case, basis, graph, nonlinear, repeats, forecast_frames=1, positive=False):
    """Advance without native state injection. Each repeat starts at the same IC."""
    m = case.model
    q0 = case.frame(0)
    if not 1 <= forecast_frames < case.frames:
        raise ValueError("Invalid forecast horizon")
    schedule = np.concatenate(case.intervals()[:forecast_frames])
    setup = process_time()
    if nonlinear:
        projection = GraphProjection(m, q0, basis, graph)
        decode = projection.decode
    else:
        projection = PatchProjection(PatchDecoder(m, q0, basis.truncate(graph.rank)))
        def decode(x):
            return projection.rom.decode_global(x).reshape(m.shape)
    if positive:
        windows = Windows(m, [(0, 0)])
    setup = process_time()-setup
    timings = []
    diagnostics = dict(status="ok", setup_cpu=setup)
    for _ in range(repeats):
        q = q0
        z = np.zeros(m.shape[0]*graph.rank)
        start = process_time()
        if positive:
            guard = PositiveStep(windows)
            guard.check_initial(q)
        for cycle, dt in enumerate(schedule, 1):
            try:
                target = m.step(q, dt)
                previous = z
                if nonlinear:
                    q, z = projection.project(target, z)
                else:
                    q, z = projection.project(target)
                if positive:
                    q, z = guard.accept(decode, previous, z, q)
                elif not (q[:, 0].min() > 0 and pressure(m, q).min() > 0):
                    raise FloatingPointError("Nonpositive density or pressure")
            except (ValueError, FloatingPointError, RuntimeError) as exc:
                diagnostics.update(status="failed", failed_step=cycle, reason=str(exc),
                                   failed_time=float(schedule[:cycle].sum()))
                return None, None, diagnostics
        timings.append(process_time()-start)
    diagnostics.update(steps=len(schedule), solver_cpu_samples=timings, lift_cpu_samples=[0.]*repeats)
    if positive:
        diagnostics.update(limited=guard.limited, min_factor=guard.min_factor)
    if nonlinear:
        diagnostics.update(gn_per_step=projection.iterations/projection.steps,
                           cg_per_step=projection.cg_iterations/projection.steps,
                           max_relative_gradient=projection.max_rel_gradient)
    return m.to_fom_state(q), z, diagnostics


def measure(row, state, truth, reference, base_cpu):
    if state is None:
        return row
    model = reference.model
    q = model.from_fom_state(state)
    fields = stats(model, q, truth)
    drift = (q-reference.frame(0)).mean(axis=(0, 2, 3))
    times = np.array(row["solver_cpu_samples"]) + row["lift_cpu_samples"]
    cpu = float(np.median(times))
    row.update(fields, density_drift=float(drift[0]), energy_drift=float(drift[3]),
               cpu=cpu, speedup=base_cpu/cpu)
    if not fields["admissible"]:
        row["status"] = "failed"
    return row


def summarize(rows, tests):
    """Equal-case RMS relative L2 and ratio of total paired CPU costs."""
    summary = []
    for name in dict.fromkeys(row["name"] for row in rows):
        points = [row for row in rows if row["name"] == name]
        if (len(points) != len(tests) or {row["case"] for row in points} != set(tests)
                or any(row["status"] != "ok" for row in points)):
            continue
        cpu = sum(r["cpu"] for r in points)
        summary.append(dict(name=name, family=points[0]["family"], cases=len(points),
                            error=float(np.sqrt(np.mean([r["relative_error"]**2 for r in points]))),
                            cpu=cpu, speedup=sum(r["cpu"]*r["speedup"] for r in points)/cpu))
    for p in summary:
        p["pareto"] = not any(
            q["error"] <= p["error"] and q["speedup"] >= p["speedup"]
            and (q["error"] < p["error"] or q["speedup"] > p["speedup"]) for q in summary)
    return summary


def reconstruct(case, basis, graph, stride):
    """Pure encoder-decoder diagnostics. Never used to advance the forecast."""
    m = case.model
    q0 = case.frame(0)
    dec = PatchDecoder(m, q0, basis)
    rows = []
    for j in range(stride, case.frames, stride):
        q = case.frame(j)
        x = _curl_features(m, q-q0).reshape(m.shape[0], -1)
        z = x @ basis.basis[:, :graph.rank]
        coeff = graph.lift(z)
        row = dict(case=case.index, patch=case.patch, time=j*SAVE_DT)
        for label in ("nm", "ls"):
            if label == "ls":
                coeff[:, graph.rank:] = 0.
            pred = dec.decode_global(coeff.ravel()).reshape(m.shape)
            row.update({label+"_"+k: v for k, v in stats(m, pred, q).items()})
        rows.append(row)
    return rows


def patch_ranks(patches, rank, budget):
    if not patches or len(set(patches)) != len(patches):
        raise ValueError("Expected unique patch sizes")
    plan = {}
    for p in patches:
        if p < 4 or 512 % p:
            raise ValueError("Each patch must divide the 512 grid")
        count = (512//p)**2
        if budget is not None and (budget < count or budget % count):
            raise ValueError("Budget must be a positive multiple of each patch count")
        r = rank if budget is None else budget//count
        if not 1 <= r <= 5*p*p:
            raise ValueError("Invalid local rank")
        plan[p] = r
    return plan


def run(root, output, binary, tests, patches, rank, coarse, repeats, native_repeats, fit_stride,
        budget=None, model_dir=None, forecast_frames=1, positive=False):
    if (not tests or len(set(tests)) != len(tests) or min(repeats, native_repeats) < 1
            or any(n < 4 or n >= 512 or 512 % n for n in coarse) or not 0 <= fit_stride <= 100
            or len(coarse) != len(set(coarse)) or not 1 <= forecast_frames <= 100):
        raise ValueError("Invalid test list, grid sizes or repeat count")
    output.mkdir(exist_ok=True, parents=True)
    ranks = patch_ranks(patches, rank, budget)
    trained = {p: models(model_dir or output/"models", p, r, tests) for p, r in ranks.items()}
    end_time = forecast_frames*SAVE_DT
    rows, fits = [], []
    for index in tests:
        case = NativeCase(root, 1, index, 512, frames=101)
        case.check_initial()
        truth = case.frame(forecast_frames)
        for n in [512]+coarse:
            q, count, times, lifts = native_baseline(binary, case, n, native_repeats, forecast_frames)
            if n == 512:
                base_cpu = float(np.median(times))
            row = dict(name=f"Athena++ {n}", family="Athena++", case=index, time=end_time,
                       cells=n, status="ok", steps=count, solver_cpu_samples=times, lift_cpu_samples=lifts)
            rows.append(measure(row, q, truth, case, base_cpu))
            print(index, row["name"], row["relative_error"], row["speedup"], flush=True)
        for p, (basis, graph) in trained.items():
            target = NativeCase(root, 1, index, 512, p, 101)
            r = ranks[p]
            for nonlinear in (False, True):
                family = AUTOENCODER if nonlinear else POD
                state, z, metrics = predict(target, basis, graph, nonlinear, repeats, forecast_frames,
                                            positive)
                row = dict(name=f"{family} {p}", family=family, case=index, time=end_time,
                           cells=512, patch=p, rank=r, dofs=target.model.shape[0]*r, **metrics)
                rows.append(measure(row, state, truth, case, base_cpu))
                if state is not None:
                    np.savez_compressed(forecast_file(output, family, index, p, r), z=z)
                print(index, row["name"], row.get("relative_error"), row.get("speedup"),
                      row.get("reason",""), flush=True)
                write_csv(output/"forecasts.csv", rows)
            if fit_stride:
                fits.extend(reconstruct(target, basis, graph, fit_stride))
                write_csv(output/"reconstructions.csv", fits)
    summary = summarize(rows, tests)
    write_csv(output/"pareto.csv", summary)
    (output/"study.json").write_text(json.dumps(dict(tests=tests, patches=patches, ranks=ranks,
        budget=budget, forecast_frames=forecast_frames, coarse=coarse, repeats=repeats, positive=positive,
        native_repeats=native_repeats,
        fit_stride=fit_stride, models={p:g.meta for p, (_, g) in trained.items()},
        forecasts=rows, summary=summary), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("results/vortex512"))
    parser.add_argument("--output", type=Path, default=Path("results/pareto"))
    parser.add_argument("--tests", type=int, nargs="+", default=[11, 60])
    parser.add_argument("--patches", type=int, nargs="+", default=[8, 16, 32])
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--rank", type=int, default=20)
    size.add_argument("--budget", type=int, help="Total DD unknowns, distributed over all patches")
    parser.add_argument("--model-dir", type=Path, help="Defaults to OUTPUT/models")
    parser.add_argument("--positive", action="store_true", help="Backtrack on the reduced manifold")
    parser.add_argument("--forecast-frames", type=int, default=1, help="Intervals of 0.01, up to 100")
    parser.add_argument("--coarse", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--native-repeats", type=int, default=3)
    parser.add_argument("--fit-stride", type=int, default=5)
    run(**vars(parser.parse_args()))
