"""Reproduce the tutorial's matched timing comparison on the rank-8 heat problem."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

from diffusion import FEM, Reduced, Settings, learn_basis, local_training, p1_norm_squared
from diffusion import sha256 as file_sha256
from diffusion import target_profiles
from optimized_solvers import ModalReduced, PrepackedReduced


METHODS = ("fom", "dense", "modal", "prepacked_dense")
ROTATIONS = tuple(METHODS[i:] + METHODS[:i] for i in range(len(METHODS)))
TRIAL_ORDERS = ROTATIONS + tuple(order[::-1] for order in ROTATIONS)
TIMING_PAIRS = (
    ("fom", "dense"), ("fom", "modal"), ("fom", "prepacked_dense"),
    ("dense", "modal"), ("dense", "prepacked_dense"), ("prepacked_dense", "modal"),
)
AGREEMENT_ATOL = 2e-10


def trajectory(initializer, step, decode, settings, nodes):
    """Initialize, advance, and materialize all saved fields in an owned array."""
    state = initializer()
    frames = np.empty((settings.steps // settings.save_every + 1, nodes))
    frames[0] = decode(state)
    for index in range(1, settings.steps + 1):
        state = step(state)
        if index % settings.save_every == 0:
            frames[index // settings.save_every] = decode(state)
    return frames


def comparison(actual, reference, h):
    diff = actual - reference
    numerator = p1_norm_squared(diff, h)
    denominator = p1_norm_squared(reference, h)
    return {
        "maximum_nodal_absolute_difference": float(np.max(np.abs(diff))),
        "initial_maximum_nodal_absolute_difference": float(np.max(np.abs(diff[0]))),
        "final_maximum_nodal_absolute_difference": float(np.max(np.abs(diff[-1]))),
        "peak_relative_l2": float(np.sqrt(np.max(numerator / denominator))),
        "aggregate_evolved_relative_l2": float(np.sqrt(numerator[1:].sum() / denominator[1:].sum())),
    }


def array_sha256(values):
    """Hash the values in little-endian float64 row order."""
    return sha256(np.asarray(values, dtype="<f8").tobytes()).hexdigest()


def run(output, trials):
    if trials < 1:
        raise ValueError("Use at least one timed trial per method")
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")

    # Keep the video workload fixed if the standalone tutorial defaults evolve.
    settings = Settings(
        tiles=128, elements=512, rank=8, diffusivity=0.03, dt=0.002, steps=1200,
        training_parents=24, training_seed=1400, save_every=20,
    )
    nodes = settings.tiles * settings.elements + 1
    h = 1 / settings.elements
    saved_steps = list(range(0, settings.steps + 1, settings.save_every))

    with threadpool_limits(limits=1):
        pool_configuration = threadpool_info()
        if any(pool["num_threads"] != 1 for pool in pool_configuration):
            raise RuntimeError("A detected BLAS or OpenMP pool exceeded the one-thread limit")

        start = perf_counter()
        local_x = np.linspace(0, 1, settings.elements + 1)
        lifts = np.column_stack((1 - local_x, local_x))
        snapshots, parents = local_training(settings, local_x, lifts)
        training_seconds = perf_counter() - start
        start = perf_counter()
        basis, _ = learn_basis(snapshots, settings.rank)
        pod_seconds = perf_counter() - start
        np.testing.assert_array_equal(basis[[0, -1]], 0)

        start = perf_counter()
        x = np.linspace(0, settings.tiles, nodes)
        sine, _, amplitudes, modes = target_profiles(x, settings)
        initial = sine @ amplitudes
        np.testing.assert_array_equal(initial[[0, -1]], 0)
        transform = np.column_stack((lifts, basis))
        input_seconds = perf_counter() - start

        start = perf_counter()
        full = FEM(nodes - 1, h, settings.diffusivity, settings.dt)
        setup = {"fom": perf_counter() - start}
        solvers = {}
        for name, create in (("dense", Reduced), ("prepacked_dense", PrepackedReduced),
                             ("modal", ModalReduced)):
            start = perf_counter()
            solvers[name] = create(transform, settings.tiles, h, settings.diffusivity, settings.dt)
            setup[name] = perf_counter() - start

        methods = {
            "fom": (lambda: initial[1:-1].copy(), full.step, lambda u: np.r_[0., u, 0.]),
        }
        for name, solver in solvers.items():
            methods[name] = (lambda solver=solver: solver.project(initial),
                             solver.step, solver.reconstruct)

        def execute(method):
            return trajectory(*methods[method], settings, nodes)

        # Two full warm passes in opposite orders, including reconstruction.
        for order in (METHODS, METHODS[::-1]):
            for method in order:
                execute(method)

        orders = [TRIAL_ORDERS[i % len(TRIAL_ORDERS)] for i in range(trials)]
        times = {method: [] for method in METHODS}
        frames = {}
        for order in orders:
            for method in order:
                start = perf_counter()
                completed = execute(method)
                elapsed = perf_counter() - start
                times[method].append(elapsed)
                frames[method] = completed

        for method, fields in frames.items():
            if fields.shape != (len(saved_steps), nodes) or not np.isfinite(fields).all():
                raise ValueError(f"{method} returned an invalid sequence of fields")
            np.testing.assert_array_equal(fields[:, [0, -1]], 0)
            np.testing.assert_array_equal(fields[0, ::settings.elements], initial[::settings.elements])

        same_basis_pairs = (
            ("modal", "dense"), ("prepacked_dense", "dense"), ("modal", "prepacked_dense"),
        )
        accuracy = {}
        for method, reference in same_basis_pairs:
            label = f"{method}_vs_{reference}"
            metrics = comparison(frames[method], frames[reference], h)
            if metrics["maximum_nodal_absolute_difference"] > AGREEMENT_ATOL:
                raise ValueError(f"Same-basis trajectory agreement failed: {label}")
            accuracy[label] = metrics
        for method in METHODS[1:]:
            accuracy[f"{method}_vs_fom"] = comparison(frames[method], frames["fom"], h)

    median = {method: float(np.median(samples)) for method, samples in times.items()}
    ratios = {
        f"{reference}_over_{method}": median[reference] / median[method]
        for reference, method in TIMING_PAIRS
    }
    paired = {
        f"{reference}_over_{method}": (np.array(times[reference]) / times[method]).tolist()
        for reference, method in TIMING_PAIRS
    }
    source = Path(__file__).resolve()
    result = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "tiles": settings.tiles,
            "elements_per_tile": settings.elements,
            "local_interior_rank": settings.rank,
            "diffusivity": settings.diffusivity,
            "dt": settings.dt,
            "steps": settings.steps,
            "saved_steps": saved_steps,
            "fom_free_coordinates": nodes - 2,
            "reduced_free_coordinates": settings.tiles * (settings.rank + 1) - 1,
            "saved_fields": len(saved_steps),
            "nodal_values_per_field": nodes,
            "initial_sine_modes": modes.tolist(),
            "initial_sine_amplitudes": amplitudes.tolist(),
            "pod_training_seeds": [parent["seed"] for parent in parents],
            "training_snapshots": len(snapshots),
            "blas_threads": 1,
            "warm_passes_per_method": 2,
            "timed_trials_per_method": trials,
        },
        "method_names": {
            "fom": "Full P1 FEM with a factored tridiagonal solve",
            "dense": "Basic DD-FEM with dense interior Cholesky solves",
            "modal": "Modal DD-FEM with diagonal interior updates",
            "prepacked_dense": "Prepacked DD-FEM with a dense condensed RHS map",
        },
        "scope": {
            "included": "Initialization from the same fine nodal field, including trace-preserving "
                        "mass projection for DD-FEM, all backward Euler steps, and full-grid fields "
                        "materialized in memory at each saved time.",
            "excluded": "Input and training data generation, POD, solver setup, warmup, accuracy "
                        "verification, and file I/O.",
            "speedup_definition": "Ratio of per-method median warm times.",
            "aggregate_error": "Relative P1 L² error pooled over the saved fields after t=0.",
        },
        "offline_seconds": {"local_training": training_seconds, "pod": pod_seconds,
                            "global_initial_field_and_transform": input_seconds},
        "trial_orders": orders,
        "trial_seconds": times,
        "median_seconds": median,
        "one_time_solver_setup_seconds": setup,
        "ratios_of_medians": ratios,
        "paired_trial_speedups": paired,
        "comparison": accuracy,
        "agreement_absolute_tolerance": AGREEMENT_ATOL,
        "platform": platform.platform(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threadpools": pool_configuration,
        "hashes_sha256": {
            "files": {name: file_sha256(source.with_name(name))
                      for name in (source.name, "diffusion.py", "optimized_solvers.py")},
            "initial_float64_little_endian": array_sha256(initial),
            "basis_float64_little_endian": array_sha256(basis),
            "training_snapshots_float64_little_endian": array_sha256(snapshots),
        },
    }
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    (output / "results.json").write_text(report, encoding="utf-8")
    print(json.dumps({"median_seconds": median, "ratios_of_medians": ratios,
                      "comparison": accuracy, "output": str(output)}, indent=2), flush=True)
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory for results.json")
    parser.add_argument("--trials", type=int, default=12, help="Timed trials per method (video uses 12)")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    run(args.output.resolve(), args.trials)


if __name__ == "__main__":
    main()
