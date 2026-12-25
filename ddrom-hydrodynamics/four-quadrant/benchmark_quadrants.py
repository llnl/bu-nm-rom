"""Reproduce the held-out four-shock benchmark, reference study and animation data."""

import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numba
import numpy as np
from euler2d import CONFIG3, centers, conserved, four_quadrants, pool, primitive, solve
from local_models import (
    GROUP,
    SIDE,
    WIDTH,
    TileDecoder,
    extract_tiles,
    fit_pod,
    local_cases,
    training_halos,
)
from threadpoolctl import threadpool_limits
from train_activation import rows, train_models

ROOT = Path(__file__).resolve().parent
N, END, STEPS, FRAMES = 128, 0.25, 288, 25
CASES, SEED, REPEATS = 64, 8473, 5


def field_errors(q, reference):
    w, ref = primitive(q), primitive(reference)
    return (abs(w - ref).sum(axis=(0, 1)) / abs(ref).sum(axis=(0, 1))).tolist()


def shock_cut(q):
    n = q.shape[0]
    x = (np.arange(n) + 0.5) / n
    y_index = int(0.92 * n)
    use = (x >= 0.16) & (x <= 0.51)
    return x[use], q[y_index, use, 0]


def shock_metrics(q):
    x, y = shock_cut(q)
    lo, hi = CONFIG3[2, 0], CONFIG3[3, 0]

    def crossings(frac):
        level = lo + frac * (hi - lo)
        ids = np.flatnonzero((y[:-1] < level) & (y[1:] >= level))
        return x[ids] + (x[ids + 1] - x[ids]) * (level - y[ids]) / (
            y[ids + 1] - y[ids]
        ), ids

    middle, ids = crossings(0.5)
    width = x50 = None
    if len(middle):
        x50 = middle[np.argmax(y[ids + 1] - y[ids])]
        left, _ = crossings(0.1)
        right, _ = crossings(0.9)
        left, right = left[left < x50], right[right > x50]
        if len(left) and len(right):
            width = (right.min() - left.max()) * N
    return {
        "x50": x50,
        "width_10_90_cells": width,
        "midpoint_crossings": len(middle),
        "excess_TV_over_jump": (abs(np.diff(y)).sum() - abs(y[-1] - y[0])) / (hi - lo),
    }


def oblique_check(models):
    # Reuse the repository's analytic 1D Sod solution sampled along the wave normal.
    sys.path.insert(0, str(ROOT.parent / "shock-tube"))
    try:
        from shock_tube import exact
    finally:
        sys.path.pop(0)
    out = {}
    normal = np.array([np.cos(np.pi / 6), np.sin(np.pi / 6)])
    end = 0.06

    def rotated(distance, t):
        r, s, p = (
            exact(distance.ravel(), t, x0=0.0)
            .reshape(*distance.shape, 3)
            .transpose(2, 0, 1)
        )
        return conserved(np.stack([r, s * normal[0], s * normal[1], p], axis=-1))

    for n in [64, 128]:
        x, y = centers(n)
        distance = (x - 0.5) * normal[0] + (y - 0.5) * normal[1]

        initial, ref = rotated(distance, 0), rotated(distance, end)
        # Compare the interior, away from where the oblique front meets the open boundary.
        inside = np.s_[n // 4 : 3 * n // 4, n // 4 : 3 * n // 4]
        for name, model in [("full_dg", None), *models.items()]:
            u, _ = solve(initial, model, GROUP if model else 1, n // 2, 2, end)
            w = primitive(u[-1][inside])
            out[f"{name}_{n}"] = {
                "relative_L1": field_errors(u[-1][inside], ref[inside]),
                "max_abs_tangential_velocity": float(
                    abs(-normal[1] * w[..., 1] + normal[0] * w[..., 2]).max()
                ),
            }
    return out


def benchmark():
    runs, results = ROOT / "runs", ROOT / "results"
    runs.mkdir(exist_ok=True)
    results.mkdir(exist_ok=True)
    # Warm up the flux kernel before measuring local data generation.
    solve(four_quadrants(16), None, 1, 4, 2, 0.003)
    start = perf_counter()
    clips, clip_times, splits = [], [], []
    design = {"train": (CASES, SEED), "validation": (12, 32491), "test": (12, 71029)}
    field_scale = None
    for split, (count, seed) in design.items():
        samples, halos = [], []
        for i, (fields, end) in enumerate(local_cases(count, seed, 4 * WIDTH / N)):
            if split == "train" and i < 2:
                clips.append(fields)
                clip_times.append(np.linspace(0, end, len(fields)))
            for q in fields:
                halos.extend(training_halos(q))
                samples.extend(extract_tiles(q[WIDTH : 3 * WIDTH, WIDTH : 3 * WIDTH]))
        tiles = np.array(samples)
        data, field_scale = rows(tiles, np.array(halos), field_scale)
        splits.append(data)
        if split == "train":
            training_tiles = tiles
    generation = perf_counter() - start
    start = perf_counter()
    pod, energy, condition, chosen = fit_pod(training_tiles)
    pod_seconds = perf_counter() - start
    start = perf_counter()
    weights, training = train_models(*splits)
    ae_seconds = perf_counter() - start
    weights["pod"] = pod
    training["local_splits"] = {
        k: {"cases": v[0], "seed": v[1]} for k, v in design.items()
    }
    (results / "training.json").write_text(
        json.dumps(training, indent=2, allow_nan=False) + "\n"
    )
    np.savez(results / "weights.npz", **weights)
    models = {k: TileDecoder(k, weights) for k in ["pod", "tanh", "rational"]}
    np.savez_compressed(
        runs / "local.npz",
        fields=np.array(clips, dtype="float32"),
        times=clip_times,
        **{
            k: np.array(
                [[m(pool(q, GROUP)) for q in clip] for clip in clips], dtype="float32"
            )
            for k, m in models.items()
        },
    )
    print(
        "Fit", len(training_tiles), "training tiles, condition", condition, flush=True
    )
    # Restrict the refined conservative state before computing velocities and pressure.
    ref, _ = solve(four_quadrants(2 * N), None, 1, 2 * STEPS, 2, END)
    ref = pool(ref[-1], 2)
    cases = {"full_dg": (None, 1, STEPS)}
    for name, m in models.items():
        cases[name] = (m, GROUP, STEPS)
        cases[name + "_4dt"] = (m, GROUP, STEPS // 4)
    initial = four_quadrants(N)
    timings = {k: [] for k in cases}
    final, movie, report = {}, {}, {}
    for m, sz, steps in cases.values():
        solve(initial, m, sz, 3, 2, 3 * END / steps)
    for i in range(REPEATS):
        names = list(cases)
        for name in names[i:] + names[:i]:
            m, sz, steps = cases[name]
            start = perf_counter()
            q, b = solve(initial, m, sz, steps, FRAMES, END)
            timings[name].append(perf_counter() - start)
            if i == 0:
                final[name] = q[-1].copy()
                movie[name] = np.asarray(q[..., 0], dtype="float32")
                w = primitive(q)
                report[name] = {
                    "steps": steps,
                    "coordinates": (N // sz) ** 2 * 4,
                    "relative_L1_vs_2x_DG": field_errors(q[-1], ref),
                    "shock_cut": shock_metrics(q[-1]),
                    "min_saved_density_pressure": w[..., [0, 3]]
                    .min(axis=(0, 1, 2))
                    .tolist(),
                    "max_abs_balance_by_field": abs(b).max(axis=0).tolist(),
                }
        print(
            "Timing repeat",
            i + 1,
            {k: round(v[-1], 3) for k, v in timings.items()},
            flush=True,
        )
    baseline = np.median(timings["full_dg"])
    for name in cases:
        sec = np.median(timings[name])
        report[name].update(
            relative_L1_vs_full_DG=field_errors(final[name], final["full_dg"]),
            seconds=timings[name],
            median_seconds=sec,
            speedup=baseline / sec,
        )
    np.savez_compressed(
        runs / "global.npz",
        times=np.linspace(0, END, FRAMES),
        reference_final=ref[..., 0],
        **movie,
    )
    result = {
        "n": N,
        "reference_n": 2 * N,
        "end": END,
        "frames": FRAMES,
        "rank_per_tile_per_field": SIDE**2,
        "tile_width": WIDTH,
        "subcell_width": GROUP,
        "cases": CASES,
        "seed": SEED,
        "training_snapshots": len(training_tiles),
        "training_seconds": {
            "generation": generation,
            "pod": pod_seconds,
            "ae": ae_seconds,
        },
        "pod_restriction_condition": condition,
        "pod_fluctuation_energy": energy,
        "pod_fluctuation_mode_numbers": (chosen + 1).tolist(),
        "ae_hidden_per_subcell_per_field": 16,
        "validation_selected_activation": training["selected"],
        "primitive_order": ["density", "x velocity", "y velocity", "pressure"],
        "balance_order": ["mass", "x momentum", "y momentum", "total energy"],
        "numerical_reference_shock_cut": shock_metrics(ref),
        "methods": report,
        "oblique_sod": oblique_check(models),
        "repeat_count": REPEATS,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "blas_threads": 1,
    }
    (results / "benchmark.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        benchmark()
