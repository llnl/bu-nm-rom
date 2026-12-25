"""Train local elements, run Sod's problem and benchmark three integrators."""

import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from shock_tube import FullDG, LocalDG, exact, primitive, simulate, sod_waves, train

WIDTH, TILES = 128, 32
RANK, FLUX_RANK, SAMPLES = 10, 12, 17
CASES, SEED = 16, 73
STEPS, FRAMES, END = 2160, 41, 0.20
ROOT = Path(__file__).resolve().parent


def relative_l1(pred, ref):
    return np.sum(abs(pred - ref), axis=-2) / np.sum(abs(ref), axis=-2)


def wave_locations(x, rho):
    """Midpoint of each density jump, using separate windows at t=0.2."""
    out = {}
    for name, left, right in [("contact", 0.62, 0.76), ("shock", 0.77, 0.93)]:
        mask = (x >= left) & (x <= right)
        xx, yy = x[mask], rho[mask]
        # Estimate each adjacent plateau from the analytic solution in its window.
        exact_density = exact(np.array([left, right]), END)[:, 0]
        target = exact_density.mean()
        idx = np.where((yy[:-1] >= target) & (yy[1:] <= target))[0]
        if not len(idx):
            raise ValueError(f"No {name} crossing")
        j = idx[np.argmax(yy[idx] - yy[idx + 1])]
        out[name] = float(
            xx[j] + (target - yy[j]) * (xx[j + 1] - xx[j]) / (yy[j + 1] - yy[j])
        )
    return out


def main():
    (ROOT / "runs").mkdir(exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)
    start = perf_counter()
    library = train(WIDTH, RANK, FLUX_RANK, CASES, SEED)
    dd = LocalDG(library, TILES, SAMPLES)
    offline = perf_counter() - start
    n = WIDTH * TILES
    plans = {
        "full": (FullDG(n), STEPS),
        "dd_same_step": (dd, STEPS),
        "dd_larger_step": (dd, STEPS // 3),
    }
    x = (np.arange(n) + 0.5) / n
    info = {}
    output = {}
    for name, (model, steps) in plans.items():
        simulate(model, 12, frames=2, t_end=12 * END / steps)
        info[name] = {"steps": steps, "seconds": []}
    for i in range(5):
        order = list(plans)
        for name in order[i % 3 :] + order[: i % 3]:
            model, steps = plans[name]
            start = perf_counter()
            times, q, balance = simulate(model, steps, FRAMES, END)
            info[name]["seconds"].append(perf_counter() - start)
            output[name] = (primitive(q), balance)
    exact_final = exact(x, END)
    full = output["full"][0]
    head, tail, _, _ = sod_waves()[2]
    fan = (x > 0.5 + END * head) & (x < 0.5 + END * tail)
    for name, (sol, balance) in output.items():
        row = info[name]
        row["median_seconds"] = float(np.median(row["seconds"]))
        row["speedup"] = info["full"]["median_seconds"] / row["median_seconds"]
        row["final_relative_L1_vs_exact"] = relative_l1(sol[-1], exact_final).tolist()
        row["final_relative_L1_vs_full"] = relative_l1(sol[-1], full[-1]).tolist()
        row["space_time_relative_L1_vs_full"] = (
            abs(sol - full).sum(axis=(0, 1)) / abs(full).sum(axis=(0, 1))
        ).tolist()
        row["final_fan_density_relative_L1_vs_exact"] = float(
            np.sum(abs(sol[-1, fan, 0] - exact_final[fan, 0]))
            / np.sum(exact_final[fan, 0])
        )
        row["peak_abs_balance_residual"] = abs(balance).max(axis=0).tolist()
        row["min_output_density_pressure"] = sol[:, :, [0, 2]].min(axis=(0, 1)).tolist()
        row["wave_locations"] = wave_locations(x, sol[-1, :, 0])
    data = {
        "cells": n,
        "tiles": TILES,
        "width": WIDTH,
        "modes_per_field": RANK,
        "flux_modes": FLUX_RANK,
        "internal_samples_per_tile": SAMPLES,
        "full_unknowns": 3 * n,
        "reduced_unknowns": 3 * TILES * RANK,
        "sampled_internal_face_indices_zero_based": dd.ids.tolist(),
        "training_cases": CASES,
        "training_seed": SEED,
        "snapshots": 2 * CASES * (WIDTH + 1),
        "offline_seconds": offline,
        "end_time": END,
        "frames": FRAMES,
        "measurements": info,
        "exact_final_wave_locations": dict(
            zip(
                ("fan_head", "fan_tail", "contact", "shock"),
                0.5 + END * np.array(sod_waves()[2]),
                strict=True,
            )
        ),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
    }
    (ROOT / "results/benchmark.json").write_text(json.dumps(data, indent=2) + "\n")
    np.savez(
        ROOT / "runs/fields.npz",
        x=x,
        t=times,
        full=full,
        reduced=output["dd_larger_step"][0],
        basis=library.basis,
        ids=dd.ids,
    )
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
