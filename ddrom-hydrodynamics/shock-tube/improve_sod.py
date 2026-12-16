"""Train and compare fixed-space and nonlinear local elements on held-out Sod rollouts."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from autoencoder import FrontAutoencoder, Gate, collect_rows, fit_rows
from benchmark import END, FRAMES, SEED, STEPS, WIDTH, relative_l1, wave_locations
from compare_manifolds import front_metrics
from masked_decoder import MaskedAutoencoder
from shock_tube import (
    GAMMA,
    FullDG,
    LocalDG,
    conserved,
    exact,
    initial_tube,
    local_runs,
    primitive,
    sod_waves,
    train,
)
from sod_elements import (
    CompiledDG,
    LinearElement,
    NonlinearElement,
    rollout,
    train_mode,
)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
N = 4096
POD_SIZE = 8
AE_SIZE = 4
REDUCED_STEPS = 720
FAMILIES = ("riemann", "contact", "shock", "broad")


def snapshots(cases, seed, family):
    return [q for _, _, q, _ in local_runs(WIDTH, cases, seed, family)]


def local_training():
    start = perf_counter()
    base = snapshots(16, SEED, "riemann")
    extra = snapshots(48, 5107, "riemann")
    targeted = []
    for index, family in enumerate(FAMILIES[1:]):
        targeted.extend(snapshots(16, 8201 + index, family))
    generation = perf_counter() - start
    weights, report = {}, {"generation_seconds": generation, "cases": {}}
    for label, fields in [
        ("original16", base),
        ("random64", base + extra),
        ("targeted64", base + targeted),
    ]:
        start = perf_counter()
        mode, energy = train_mode(fields, WIDTH, POD_SIZE)
        pod_seconds = perf_counter() - start
        start = perf_counter()
        x, h, b, scales = collect_rows(WIDTH, WIDTH // AE_SIZE, fields)
        diagnostics = {}
        scales, gate, constant = fit_rows(
            x, h, b, scales, maxiter=600, diagnostics=diagnostics
        )
        ae_seconds = perf_counter() - start
        weights[label + "_mode"] = mode
        for name in ("hidden", "bias", "output", "offset"):
            weights[label + "_" + name] = getattr(gate, name)
        weights["scales"] = scales
        report["cases"][label] = {
            "tubes": 16 if label == "original16" else 64,
            "retained_128_cell_sections": 2 * len(fields),
            "odd_energy_fraction": energy,
            "pod_seconds": pod_seconds,
            "gate_seconds": ae_seconds,
            "gate_active_training_rows": len(x),
            "constant_weight_fit": constant,
            "optimizer": diagnostics,
        }
        print(
            label,
            "POD",
            round(pod_seconds, 2),
            "gate",
            round(ae_seconds, 2),
            flush=True,
        )
    report.update(
        base_seed=SEED,
        additional_random_seed=5107,
        targeted_seeds=dict(zip(FAMILIES[1:], range(8201, 8204))),
        pod_subelement_size=POD_SIZE,
        ae_subelement_size=AE_SIZE,
    )
    np.savez(ROOT / "results/sod-elements.npz", **weights)
    (ROOT / "results/element-training.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


def load_gate(weights, label):
    return Gate(
        *(weights[label + "_" + name] for name in ("hidden", "bias", "output")),
        float(weights[label + "_offset"]),
    )


CORPORA = ("original16", "random64", "targeted64")


def elements(w, cells, *, contact=True):
    models = {}
    for label in CORPORA:
        models["pod_" + label] = LinearElement(
            cells, w[label + "_mode"], contact=contact
        )
        models["ae_" + label] = NonlinearElement(
            cells, AE_SIZE, w["scales"], load_gate(w, label), contact=contact
        )
    return models


def load_selected_models(cells=N):
    """Load the two local-validation winners for a requested global mesh."""
    folder = ROOT / "results"
    choices = json.loads((folder / "element-comparison.json").read_text())["selection"][
        "choices"
    ]
    with np.load(folder / "sod-elements.npz") as weights:
        models = elements(weights, cells)
    return {kind: models[label] for kind, label in choices.items()}


def validate(w):
    """Select checkpoints by average local rollout error across four independent families."""
    cells = 4 * WIDTH
    candidates = elements(w, cells)
    errors = {k: [] for k in candidates}
    by_family = {}
    for kind_index, family in enumerate(FAMILIES):
        a, b = WIDTH, 3 * WIDTH
        by_family[family] = {k: [] for k in candidates}
        rng = np.random.default_rng(60931 + kind_index)
        for case in range(4):
            q0 = initial_tube(WIDTH, case, rng, family)
            full = rollout(CompiledDG(cells, contact=True), q0, 320, 9, 0.10)[1]
            target = primitive(full[1:, a:b])
            for k, m in candidates.items():
                pred = primitive(rollout(m, q0, 120, 9, 0.10)[1][1:, a:b])
                # Normalize velocities by mean absolute velocity, with a small sound-speed
                # floor so near-stationary cases cannot dominate selection.
                scale = np.maximum(
                    abs(target).mean(axis=(0, 1)),
                    [
                        0.0,
                        0.05 * np.sqrt(GAMMA * target[..., 2] / target[..., 0]).mean(),
                        0.0,
                    ],
                )
                score = abs(pred - target).mean(axis=(0, 1)) / scale
                errors[k].append(score)
                by_family[family][k].append(score)
    scores = {k: float(np.mean(v)) for k, v in errors.items()}
    choice = {}
    for kind in ("pod", "ae"):
        best = min((kind + "_" + label for label in CORPORA), key=scores.get)
        base = kind + "_original16"
        choice[kind] = base if scores[base] <= 1.01 * scores[best] else best
    return {
        "choices": choice,
        "mean_normalized_L1": scores,
        "first_seed": 60931,
        "shots_per_family": 4,
        "subdomain_cells": cells,
        "family_field_errors": {
            f: {k: np.mean(v, axis=0).tolist() for k, v in d.items()}
            for f, d in by_family.items()
        },
    }


def transfer(models):
    """Two other global jumps with closed-form translating weak solutions."""
    x = (np.arange(N) + 0.5) / N
    rho, u, p, ratio = 0.22, 0.1, 0.21, 3.4
    b = (GAMMA - 1) / (GAMMA + 1)
    post = rho * (ratio + b) / (b * ratio + 1)
    jump = np.sqrt((ratio - 1) * p * (1 / rho - 1 / post))
    speed = u + np.sqrt(GAMMA * p / rho) * np.sqrt(
        (GAMMA + 1) * ratio / (2 * GAMMA) + (GAMMA - 1) / (2 * GAMMA)
    )
    setups = [
        (
            "left_running_shock",
            (0.22, -u, p),
            (post, -u - jump, p * ratio),
            0.625,
            -speed,
        ),
        ("moving_contact", (0.96, 0.61, 0.72), (0.28, 0.61, 0.72), 0.375, 0.61),
    ]
    info = {}
    for name, left, right, cut, velocity in setups:
        q0 = conserved(np.where((x < cut)[:, None], left, right))
        truth = np.where((x < cut + velocity * END)[:, None], left, right)
        metrics = {}
        max_speed = max(abs(v) + np.sqrt(GAMMA * p / r) for r, v, p in (left, right))
        factor = max(1.0, END * N * max_speed / (0.8 * STEPS))
        for key, (m, steps) in models.items():
            # The isolated shock travels faster than the standard Sod shock.
            steps = int(np.ceil(steps * factor / (FRAMES - 1))) * (FRAMES - 1)
            _, q, budget = rollout(m, q0, steps, FRAMES, END)
            metrics[key] = {
                "steps": steps,
                "final_relative_L1_exact": relative_l1(
                    primitive(q[-1]), truth
                ).tolist(),
                "peak_abs_balance": abs(budget).max(axis=0).tolist(),
            }
        info[name] = {
            "initial_jump": cut,
            "wave_speed": velocity,
            "left": left,
            "right": right,
            "models": metrics,
        }
    return info


def compare():
    folder = ROOT / "results"
    with np.load(folder / "sod-elements.npz") as w:
        local = validate(w)
        new = elements(w, N)
        original_flux = elements(w, N, contact=False)
    print("Local validation selected", local["choices"], flush=True)
    full = CompiledDG(N)
    gate = FrontAutoencoder.from_weights(folder / "front-autoencoder.npz", 32)
    mask = MaskedAutoencoder.from_weights(folder / "masked-weights.npz", 32)
    legacy_pod = LocalDG(train(WIDTH, 10, 12, 16, SEED), 32, 17)
    plans = {
        "full": (full, STEPS),
        "numpy_full": (FullDG(N), STEPS),
        "full_contact": (CompiledDG(N, contact=True), STEPS),
        "legacy_pod": (legacy_pod, 720),
        "legacy_gate": (gate, 720),
        "legacy_masked": (mask, 720),
        "legacy_gate_240": (gate, 240),
        "legacy_masked_240": (mask, 240),
    }
    plans.update({k: (m, REDUCED_STEPS) for k, m in new.items()})
    for k in local["choices"].values():
        plans[k + "_same_dt"] = (new[k], STEPS)
        plans[k + "_original_flux"] = (original_flux[k], REDUCED_STEPS)
    x = (np.arange(N) + 0.5) / N
    initial = conserved(exact(x, 0.0))
    truth = exact(x, END)
    timing = {k: [] for k in plans}
    trajectories, budgets = {}, {}
    for model, steps in plans.values():
        rollout(model, initial, 4, 2, 4 * END / steps)
    rng = np.random.default_rng(991)
    for rep in range(5):
        for k in rng.permutation(list(plans)):
            model, steps = plans[k]
            start = perf_counter()
            _t, q, b = rollout(model, initial, steps, FRAMES, END)
            timing[k].append(perf_counter() - start)
            if rep == 0:
                trajectories[k] = primitive(q)
                budgets[k] = abs(b).max(axis=0).tolist()
    common = np.linspace(0, END, FRAMES)
    exact_history = np.array([exact(x, ti) for ti in common])
    ref = trajectories["full"]
    assert np.allclose(trajectories["numpy_full"], ref, rtol=1e-11, atol=1e-12)
    report = {}
    front = dict(
        zip(
            ("head", "tail", "contact", "shock"), 0.5 + END * np.asarray(sod_waves()[2])
        )
    )
    for k, sol in trajectories.items():
        tv, width = zip(
            *(front_metrics(x, s, t) for s, t in zip(sol[20:], common[20:]))
        )
        locations = wave_locations(x, sol[-1, :, 0])
        m, steps = plans[k]
        sec = float(np.median(timing[k]))
        report[k] = {
            "steps": steps,
            "unknowns": m.encode(initial).size,
            "median_seconds": sec,
            "timing_samples": timing[k],
            "speedup_vs_compiled_DG": np.median(timing["full"]) / sec,
            "speedup_vs_contact_DG": np.median(timing["full_contact"]) / sec,
            "final_relative_L1_exact": relative_l1(sol[-1], truth).tolist(),
            "final_relative_L1_full": relative_l1(sol[-1], ref[-1]).tolist(),
            "final_relative_L1_contact_DG": relative_l1(
                sol[-1], trajectories["full_contact"][-1]
            ).tolist(),
            "space_time_relative_L1_exact": (
                abs(sol - exact_history).sum(axis=(0, 1))
                / abs(exact_history).sum(axis=(0, 1))
            ).tolist(),
            "shock_TV_mean": np.mean(tv, axis=0).tolist(),
            "final_shock_width_cells": width[-1],
            "front_error_cells": {
                key: (value - front[key]) * N for key, value in locations.items()
            },
            "peak_abs_balance": budgets[k],
            "min_density_pressure": sol[..., [0, 2]].min(axis=(0, 1)).tolist(),
        }
    keys = [
        "full",
        "full_contact",
        "legacy_pod",
        "legacy_gate",
        *local["choices"].values(),
    ]
    check = transfer(
        {
            k: plans[k]
            for k in [
                *keys,
                *(name + "_original_flux" for name in local["choices"].values()),
            ]
        }
    )
    report_all = {
        "cells": N,
        "frames": FRAMES,
        "end": END,
        "repeat_count": 5,
        "selection": local,
        "methods": report,
        "transfer": check,
        "primitive_order": ["density", "velocity", "pressure"],
        "budget_order": ["mass", "momentum", "energy"],
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    (folder / "element-comparison.json").write_text(
        json.dumps(report_all, indent=2, allow_nan=False) + "\n"
    )
    (ROOT / "runs").mkdir(exist_ok=True)
    np.savez_compressed(
        ROOT / "runs/sod-elements.npz",
        x=x,
        time=common,
        exact=exact_history,
        **{k: trajectories[k] for k in keys},
    )
    print("Wrote the global and transfer comparisons.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train",
        action="store_true",
        help="refit all three local corpora before benchmarking",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.train or not (ROOT / "results/sod-elements.npz").exists():
            local_training()
        compare()
