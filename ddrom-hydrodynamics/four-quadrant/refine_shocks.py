"""Isolate training coverage, reconstruction and subcell size in the four-shock example."""

import argparse
import json
import platform
from time import perf_counter

import numpy as np
from benchmark_quadrants import (
    END,
    FRAMES,
    ROOT,
    SEED,
    STEPS,
    N,
    field_errors,
    shock_metrics,
)
from euler2d import CONFIG3, centers, conserved, four_quadrants, pool, primitive, solve
from limited_decoder import LimitedDecoder
from local_models import (
    GROUP,
    WIDTH,
    TileDecoder,
    extract_tiles,
    local_cases,
    training_halos,
)
from threadpoolctl import threadpool_limits
from train_activation import rows, train_models

RESULTS = ROOT / "results"
REDUCED_STEPS = STEPS // 4


def patches(fields):
    tiles = np.concatenate(
        [extract_tiles(q[WIDTH : 3 * WIDTH, WIDTH : 3 * WIDTH]) for q in fields]
    )
    halos = np.concatenate([training_halos(q) for q in fields])
    return tiles, halos


def local_rows(count, seed, scale, targeted=False):
    # Summarize trajectories individually to bound memory as the corpus grows.
    data = [
        rows(*patches(fields), scale)[0]
        for fields, _ in local_cases(count, seed, 4 * WIDTH / N, targeted=targeted)
    ]
    return tuple(np.concatenate(col) for col in zip(*data))


def enlarged_training():
    start = perf_counter()
    local = [patches(fields) for fields, _ in local_cases(64, SEED, 4 * WIDTH / N)]
    train, scale = rows(*(np.concatenate(col) for col in zip(*local)))
    del local
    validation = local_rows(12, 32491, scale)
    test = local_rows(12, 71029, scale)
    setup = perf_counter() - start
    for label, targeted in [("abundant", False), ("enriched", True)]:
        start = perf_counter()
        extra = local_rows(128, 18037, scale, targeted)
        combined = tuple(np.concatenate(pair) for pair in zip(train, extra))
        generation = perf_counter() - start
        start = perf_counter()
        weights, report = train_models(combined, validation, test, kinds=("rational",))
        report.update(
            original_cases=64,
            extra_cases=128,
            extra_seed=18037,
            targeted=targeted,
            training_tiles=192 * 13 * 4,
            training_seconds=perf_counter() - start,
            generation_seconds=setup + generation,
            validation_seed=32491,
            test_seed=71029,
        )
        np.savez(RESULTS / f"{label}-weights.npz", **weights)
        (RESULTS / f"{label}-training.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )


def spatial_variation(rho, reference):
    """Positive excess per-line density TV, summed over rows and columns of the central square."""
    n = rho.shape[-1]
    box = np.s_[n // 5 : n - n // 5, n // 5 : n - n // 5]
    q, r = rho[..., box[0], box[1]], reference[..., box[0], box[1]]
    excess, total = 0.0, 0.0
    for axis in (-2, -1):
        qtv = abs(np.diff(q, axis=axis)).sum(axis=axis)
        rtv = abs(np.diff(r, axis=axis)).sum(axis=axis)
        excess += np.maximum(qtv - rtv, 0).sum(axis=-1)
        total += rtv.sum(axis=-1)
    return excess / np.maximum(total, 1e-14)


def rotated_quadrants(n, angle, cx, cy):
    x, y = centers(n)
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    xp = c * (x - cx) + s * (y - cy)
    yp = -s * (x - cx) + c * (y - cy)
    w = CONFIG3[(xp >= 0).astype(int) + 2 * (yp >= 0)].copy()
    u, v = w[..., 1].copy(), w[..., 2].copy()
    w[..., 1], w[..., 2] = c * u - s * v, s * u + c * v
    return conserved(w)


def measure(compare_training=False):
    with np.load(RESULTS / "weights.npz") as f:
        weights = dict(f)
    methods = {
        "full": (None, 1, STEPS),
        "raw64": (TileDecoder("rational", weights), GROUP, REDUCED_STEPS),
        "limited64_group2": (LimitedDecoder(weights), 2, REDUCED_STEPS),
        "classical_group2": (LimitedDecoder(weights, learned=False), 2, REDUCED_STEPS),
    }
    if compare_training:
        with np.load(RESULTS / "abundant-weights.npz") as abundant:
            methods["raw192_plain"] = (
                TileDecoder("rational", abundant),
                GROUP,
                REDUCED_STEPS,
            )
        with np.load(RESULTS / "enriched-weights.npz") as enriched:
            methods.update(
                {
                    "raw192_targeted": (
                        TileDecoder("rational", enriched),
                        GROUP,
                        REDUCED_STEPS,
                    ),
                    "limited192_group4": (
                        LimitedDecoder(enriched, size=4),
                        4,
                        REDUCED_STEPS,
                    ),
                    "limited192_group2": (LimitedDecoder(enriched), 2, REDUCED_STEPS),
                }
            )
    initial = four_quadrants(N)
    for model, size, steps in methods.values():
        solve(initial, model, size, 3, 2, 3 * END / steps)
    # Rotate order and include the same full output/conservation accounting in every timer.
    times = {key: [] for key in methods}
    traj, budgets = {}, {}
    names = list(methods)
    for rep in range(len(names)):
        for key in names[rep:] + names[:rep]:
            model, size, steps = methods[key]
            start = perf_counter()
            q, b = solve(initial, model, size, steps, FRAMES, END)
            times[key].append(perf_counter() - start)
            if rep == 0:
                traj[key], budgets[key] = q, b
    ref, _ = solve(four_quadrants(2 * N), None, 1, 2 * STEPS, FRAMES, END)
    ref = np.stack([pool(frame, 2) for frame in ref])
    # A second refinement helps distinguish matching DG diffusion from physical accuracy.
    finer, _ = solve(four_quadrants(4 * N), None, 1, 4 * STEPS, 2, END)
    finer = pool(finer[-1], 4)
    full = traj["full"]
    full_time = np.median(times["full"])
    stats = {}
    for key, q in traj.items():
        size = methods[key][1]
        v = spatial_variation(q[..., 0], ref[..., 0])
        stats[key] = {
            "steps": methods[key][2],
            "coordinates": 4 * (N // size) ** 2,
            "seconds": times[key],
            "median_seconds": float(np.median(times[key])),
            "speedup": full_time / np.median(times[key]),
            "final_L1_vs_128": field_errors(q[-1], full[-1]),
            "final_L1_vs_256": field_errors(q[-1], ref[-1]),
            "final_L1_vs_512": field_errors(q[-1], finer),
            "shock": shock_metrics(q[-1]),
            "center_excess_tv_final": v[-1],
            "center_excess_tv_time_mean": v[1:].mean(),
            "min_density_pressure": primitive(q)[..., [0, 3]]
            .min(axis=(0, 1, 2))
            .tolist(),
            "max_abs_balance": abs(budgets[key]).max(axis=0).tolist(),
        }
    subset = ["full", "raw64", "limited64_group2", "classical_group2"]
    if compare_training:
        subset.extend(["raw192_targeted", "limited192_group2"])
    basename = "refinement" if compare_training else "selected"
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    np.savez_compressed(
        runs / f"{basename}.npz",
        time=np.linspace(0, END, FRAMES),
        refined=ref[..., 0].astype("float32"),
        **{key: traj[key][..., 0].astype("float32") for key in subset},
    )
    transfer = {}
    for angle, cx, cy in [(17, 0.47, 0.53), (-26, 0.54, 0.46)]:
        ini = rotated_quadrants(N, angle, cx, cy)
        reference, _ = solve(
            rotated_quadrants(2 * N, angle, cx, cy), None, 1, 2 * STEPS, 2, END
        )
        reference = pool(reference[-1], 2)
        record = {}
        for key in subset:
            model, size, steps = methods[key]
            q, b = solve(ini, model, size, steps, 2, END)
            record[key] = {
                "final_L1_vs_256": field_errors(q[-1], reference),
                "center_excess_tv": spatial_variation(q[-1, ..., 0], reference[..., 0]),
                "max_abs_balance": float(abs(b).max()),
            }
        transfer[str(angle)] = {"center": [cx, cy], "methods": record}
    report = {
        "selected_model": "limited64_group2",
        "methods": stats,
        "refined_shock": shock_metrics(ref[-1]),
        "finest_shock": shock_metrics(finer),
        "transfer": transfer,
        "repeats": len(names),
        "fine_cells": N,
        "steps_full": STEPS,
        "frames": FRAMES,
        "end": END,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "blas_threads": 1,
        "primitive_order": ["density", "x velocity", "y velocity", "pressure"],
    }
    (RESULTS / f"{basename}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--compare-training",
        action="store_true",
        help="Also train and benchmark the two 192-case comparison sets.",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.compare_training:
            enlarged_training()
        measure(args.compare_training)
