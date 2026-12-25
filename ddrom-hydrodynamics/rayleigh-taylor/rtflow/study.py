"""Reproduce the unit-square donors and the width-four RT benchmark."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy import linalg

from .crossmesh import Grid, Scorer
from .dd import DDModel, Decoder, LocalTile
from .fem import FEM
from .step_schedule import compile_schedule, march_schedule
from .train import ANALYTIC, analytic_shape_functions, crops, leading_modes, read_manifest, sha256


PHYSICS = {"nu": .001, "kappa": .001, "gprime": 1.}
DELTA = .04
HORIZON = 6.
SAVE_DT = .1
TARGET = {"width": 4, "center": .5,
          "modes": [[3, .011, .37], [5, .009, -1.12], [8, .006, 1.46], [11, .004, 2.14]]}
HERE = Path(__file__).resolve().parent


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_hashes(*names):
    return {name: sha256(HERE / name) for name in names}


def step_count(duration, dt):
    if not np.isfinite((duration, dt)).all() or min(duration, dt) <= 0:
        raise ValueError("The horizon and time step must be positive and finite")
    count = round(duration / dt)
    if count < 1 or not np.isclose(count * dt, duration, rtol=0., atol=1e-13):
        raise ValueError("The time horizon and output interval must be positive multiples of dt")
    return count


def archive_run(output, case, horizon, family, metadata, frames, fem):
    times, velocity, scalar = (np.asarray(values) for values in zip(*frames))
    np.testing.assert_allclose(times, np.arange(step_count(horizon, SAVE_DT) + 1) * SAVE_DT,
                               rtol=0, atol=2e-12)
    if not (np.isfinite(velocity).all() and np.isfinite(scalar).all()):
        raise ArithmeticError("The solver produced a nonfinite state")
    mass = scalar @ fem.scalar_weights
    drift = float(np.max(np.abs(mass - mass[0])))
    weak_divergence = float(np.max(np.abs(fem.B @ velocity.T)))
    if drift > 5e-10 or weak_divergence > 1e-9:
        raise ArithmeticError("The solver failed the scalar mass or velocity divergence check")
    archive = output / "trajectory.npz"
    archive_dtype = "float64" if family in ("fine_fem", "donor") else "float32"
    velocity, scalar = velocity.astype(archive_dtype, copy=False), scalar.astype(archive_dtype, copy=False)
    np.savez(archive, times=times, u=velocity, c=scalar)
    report = {**metadata, "case": case, "family": family, "T": horizon, "save_dt": SAVE_DT,
              "physics": PHYSICS, "delta": DELTA, "platform": platform.platform(),
              "numerical_threads": 1, "trajectory_sha256": sha256(archive),
              "saved_frames": len(times), "invariants_passed": True, "archive_dtype": archive_dtype,
              "scalar_mass_max_abs_drift": drift, "max_abs_discrete_velocity_divergence": weak_divergence}
    write_json(output / "summary.json", report)
    return report


def install_loads(fem, backend, build_dir):
    if backend == "numpy":
        return {"kernel": "numpy", "quadrature_exactness_degree": 6}
    if backend == "fused":
        from .fast_loads import compile_fast_loads, install_fast_loads

        library = build_dir / "rt_fused_kernel.so"
        compile_fast_loads(library)
        return install_fast_loads(fem, library)
    if backend == "degree5":
        from .fast_loads_degree5 import compile_degree5_loads, install_degree5_loads

        library = build_dir / "rt_degree5_kernel.so"
        compile_degree5_loads(library)
        return install_degree5_loads(fem, library)
    from .fast_loads_orbit import compile_orbit_loads, install_orbit_loads

    library = build_dir / "rt_orbit_kernel.so"
    compile_orbit_loads(library)
    return install_orbit_loads(fem, library)


def solve_fem(output, case, horizon, family="coarse_fem", loads="numpy"):
    dt = case["dt"]
    save_every, steps = step_count(SAVE_DT, dt), step_count(horizon, dt)
    step_count(horizon, SAVE_DT)
    output.mkdir(parents=True)
    start = perf_counter()
    fem = FEM(case["n"], width=case["width"], **PHYSICS)
    initial = fem.initial(case["modes"], delta=DELTA, center=case["center"])
    with TemporaryDirectory(prefix="rt-fem-") as build:
        load_kernel = install_loads(fem, loads, Path(build))
        fem._linear_solvers(1., dt)
        if steps > 1:
            fem._linear_solvers(1.5, dt)
        setup = perf_counter() - start
        start = perf_counter()
        with np.errstate(over="raise", invalid="raise"):
            frames = [(t, u, c) for t, u, c, _ in fem.march(dt, horizon, save_every, initial)]
        elapsed = perf_counter() - start
    return archive_run(output, case, horizon, family, {
        "setup_seconds": setup, "online_seconds": elapsed, "load_kernel": load_kernel,
        "source_sha256": source_hashes("fem.py", "study.py"),
    }, frames, fem)


def donor_plan(n, dt, seed):
    populations = (("train", 8), ("validation", 2), ("test", 2))
    children = iter(np.random.SeedSequence(seed).spawn(sum(count for _, count in populations)))
    donors = []
    for split, count in populations:
        for index in range(count):
            parent_seed = int(next(children).generate_state(1, dtype=np.uint64)[0])
            rng = np.random.default_rng(parent_seed)
            magnitudes = rng.uniform(.65, 1.35, 3) * [.015, .006, .003]
            phases = rng.uniform(-np.pi, np.pi, 3)
            donors.append({"id": f"{split}-{index + 1:02d}", "split": split, "seed": parent_seed,
                           "n": n, "width": 1, "dt": dt, "center": float(rng.uniform(.465, .535)),
                           "modes": [[k, float(a), float(p)]
                                     for k, (a, p) in enumerate(zip(magnitudes, phases), start=1)]})
    return donors


def _donor(output, parent, horizon):
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        report = solve_fem(output / parent["id"], parent, horizon, family="donor")
    print(f"{parent['id']} through t={horizon:g} in {report['online_seconds']:.3f} s", flush=True)
    return {**parent, "path": f"{parent['id']}/trajectory.npz", "trajectory_sha256": report["trajectory_sha256"]}


def generate_donors(output, n, dt, seed, workers, horizon):
    step_count(SAVE_DT, dt)
    step_count(horizon, SAVE_DT)
    if n < 2 or workers < 1 or seed < 0:
        raise ValueError("Require a mesh with n >= 2, at least one worker, and a nonnegative seed")
    parents = donor_plan(n, dt, seed)
    output.mkdir(parents=True)
    write_json(output / "plan.json", parents)
    if workers == 1:
        samples = [_donor(output, parent, horizon) for parent in parents]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(_donor, output, p, horizon) for p in parents]
            samples = [job.result() for job in jobs]
    manifest = {"n": n, "width": 1, "seed": seed, "T": horizon, "save_dt": SAVE_DT, "physics": PHYSICS,
                "plan_sha256": sha256(output / "plan.json"), "donors": samples,
                "source_sha256": source_hashes("fem.py", "study.py")}
    write_json(output / "manifest.json", manifest)
    return manifest


def _fit_pod(tile, train, learned):
    isometry = tile.complete_basis()
    coordinates = tile.Mii @ isometry
    analytic, factor = linalg.qr(coordinates.T @ analytic_shape_functions(tile, tile.m), mode="economic")
    if np.min(np.abs(np.diag(factor))) <= 1e-12:
        raise ValueError("The projected analytic directions are dependent")
    if learned + ANALYTIC > isometry.shape[1]:
        raise ValueError("Requested rank exceeds the trace-free interior dimension")
    samples = train @ coordinates
    residual = samples - (samples @ analytic) @ analytic.T
    pod, spectrum = leading_modes(residual, learned)
    pod -= analytic @ (analytic.T @ pod)
    pod, _ = linalg.qr(pod, mode="economic")
    basis = isometry @ np.column_stack((pod, analytic))
    mass_defect = np.max(np.abs(basis.T @ (tile.Mii @ basis) - np.eye(basis.shape[1])))
    divergence_defect = np.max(np.abs(tile.Bii @ basis))
    if max(mass_defect, divergence_defect) > 1e-10:
        raise ArithmeticError("The local POD does not satisfy the mass or divergence constraints")
    return basis, {"basis_mass_orthogonality_max_abs": float(mass_defect),
                   "basis_interior_divergence_max_abs": float(divergence_defect),
                   "pod_energy_per_mode": spectrum.tolist()}


def train_pod(args):
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh training directory: {args.output}")
    started = perf_counter()
    signature = sha256(args.manifest)
    manifest = read_manifest(args.manifest)
    n, m = manifest["donors"][0]["n"], args.tile
    if n % m:
        raise ValueError("The patch size must divide the donor mesh")
    tile = LocalTile(m, n, scalar_weight=args.scalar_weight)
    fem = FEM(n, width=1, **manifest["physics"])
    origins = np.array([(x + phase, y) for phase in (0, m // 2)
                        for y in range(0, n, m) for x in range(0, n, m)])
    values = np.concatenate([crops(tile, fem, origins, d, args.manifest.parent)
                             for d in manifest["donors"] if d["split"] == "train"])
    basis, diagnostics = _fit_pod(tile, values, args.rank)
    if sha256(args.manifest) != signature:
        raise ValueError("Donor manifest changed during training")
    args.output.mkdir(parents=True)
    model = args.output / "model.npz"
    np.savez(model, basis=basis, n=n, m=m, scalar_weight=tile.scalar_weight, learned=args.rank, analytic=ANALYTIC)
    report = {"m": m, "n": n, "learned": args.rank, "analytic": ANALYTIC,
              "scalar_mass_weight": tile.scalar_weight, "physics": manifest["physics"],
              "model_sha256": sha256(model), "donor_manifest_sha256": signature,
              "donor_parents": manifest["donors"], "crop_origins_xy_cells": origins.tolist(),
              "training": {"algorithm": "constrained joint-mass POD", "training_rows": len(values)},
              "spaces": diagnostics, "wall_seconds": perf_counter() - started,
              "source_sha256": source_hashes("fem.py", "dd.py", "train.py", "study.py")}
    write_json(args.output / "model.json", report)
    return report


def solve_dd(args):
    horizon = args.horizon
    step_count(horizon, SAVE_DT)
    if args.schedule:
        schedule = args.schedule
        compile_schedule(horizon, SAVE_DT, schedule)
        dt = SAVE_DT / schedule[-1][-1]
    else:
        schedule, dt = None, args.dt
        step_count(SAVE_DT, dt)
    info = read_json(args.model / "model.json")
    weights = args.model / "model.npz"
    if sha256(weights) != info["model_sha256"] or info["physics"] != PHYSICS:
        raise ValueError("Model checksum or physics differs from the recorded training run")
    if args.family == "autoencoder" and not info["training"].get("converged"):
        raise ValueError("The autoencoder must meet its training convergence gate")
    with np.load(weights, allow_pickle=False) as stored:
        basis = stored["basis"]
        if (any(int(stored[key]) != info[key] for key in ("m", "n", "learned", "analytic"))
                or basis.ndim != 2 or basis.shape[1] != info["learned"] + info["analytic"]
                or float(stored["scalar_weight"]) != info["scalar_mass_weight"]):
            raise ValueError("Model dimensions or scalar weight differ from the training manifest")
    args.output.mkdir(parents=True)
    case = {**TARGET, "n": info["n"], "dt": dt}
    start = perf_counter()
    fem = FEM(case["n"], width=case["width"], **PHYSICS)
    tile = LocalTile(info["m"], info["n"], scalar_weight=info["scalar_mass_weight"])
    decoder = Decoder.from_npz(weights) if args.family == "autoencoder" else None
    dd = DDModel(fem, tile, basis, decoder)
    initial = fem.initial(case["modes"], delta=DELTA, center=case["center"])
    unaccounted_setup = perf_counter() - start - dd.assembly_seconds
    with TemporaryDirectory(prefix="rt-dd-") as build:
        start = perf_counter()
        load_kernel = install_loads(fem, args.loads, Path(build))
        trace = {"kernel": "sparse-lu"}
        if args.trace == "fourier":
            from .fast_trace_fourier import fourier_trace_provider, trace_factor_metadata

            dd._trace_factor = fourier_trace_provider(dd)
            trace = trace_factor_metadata()
        elif args.trace == "ordered":
            from .fast_trace_low_pivot import factor_trace_low_pivot, trace_factor_metadata

            dd._trace_factor = factor_trace_low_pivot
            trace = trace_factor_metadata()
        unaccounted_setup += perf_counter() - start
        generator = (dd.march(dt, horizon, step_count(SAVE_DT, dt), initial) if schedule is None
                     else march_schedule(dd, horizon, SAVE_DT, schedule, initial))
        frames = []
        with np.errstate(over="raise", invalid="raise"):
            for t, u, c, _ in generator:
                if np.abs(c).max() > 1. or np.abs(u).max() > 5.:
                    raise FloatingPointError(f"Runaway solution at saved t={t:.6g}")
                frames.append((t, u, c))
    return archive_run(args.output, case, horizon, args.family, {
        "setup_seconds": dd.setup_seconds + unaccounted_setup, "online_seconds": dd.online_seconds,
        "patch_cells": [tile.m, tile.m], "tiles_rows_columns": [fem.n // tile.m, fem.nx // tile.m],
        "learned_rank": info["learned"], "analytic_rank": info["analytic"], "model_sha256": sha256(weights),
        "schedule": schedule, "load_kernel": load_kernel, "trace_kernel": trace,
        "source_sha256": source_hashes("fem.py", "dd.py", "step_schedule.py", "study.py"),
    }, frames, fem)


def score(reference, candidate, output):
    fine, coarse = [read_json(path / "summary.json") for path in (reference, candidate)]
    for directory, metadata in ((reference, fine), (candidate, coarse)):
        if sha256(directory / "trajectory.npz") != metadata["trajectory_sha256"]:
            raise ValueError(f"Trajectory checksum mismatch: {directory}")
        if metadata["physics"] != PHYSICS or not metadata["invariants_passed"]:
            raise ValueError(f"Invalid RT physics or diagnostics: {directory}")
    for key in ("width", "center", "modes"):
        if fine["case"][key] != coarse["case"][key]:
            raise ValueError(f"Candidate and reference initial conditions differ at {key}")
    width = fine["case"]["width"]
    with np.load(reference / "trajectory.npz", allow_pickle=False) as stored:
        scorer = Scorer(Grid(fine["case"]["n"], width), *(stored[key] for key in ("times", "u", "c")))
    errors = scorer.score_archive(candidate / "trajectory.npz", coarse["case"]["n"])
    report = {"errors": errors, "fine_reference": fine, "candidate": coarse,
              "speedup": fine["online_seconds"] / coarse["online_seconds"]}
    write_json(output, report)
    return report
