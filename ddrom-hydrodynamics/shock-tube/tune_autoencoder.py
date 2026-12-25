"""Select shallow Sod decoder hyperparameters on independently seeded local rollouts."""

import argparse
import json
from itertools import product
from time import perf_counter

import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

from autoencoder import Gate, collect_rows, fit_rows
from continuous_elements import ContinuousGate, MultiMeanGate
from improve_sod import FAMILIES, ROOT, SEED, WIDTH
from pareto_training import OUT, sections
from tuning_cases import assess, local_cases

GEOMETRIES = [(s, k) for s in (2, 4, 8, 16, 32) for k in (1, 2, 4, 8) if s // k >= 2]
SCALES = np.array([1.0, 1.0, 2.5])
SCREEN_SEED, SELECTION_SEED, TEST_SEED = 174101, 178301, 182501
SCREEN_CFLS = (0.65,)
FINAL_CFLS = (0.45, 0.8)
THRESHOLDS = (0.004, 0.02, 0.08)
BIASES = (-2.0, 0.0, 2.0)
CAP = 6000
PARAMS = ("hidden", "bias", "output", "offset")


def design():
    baseline = {
        "hidden": 4,
        "activation": "rational",
        "steepness": 10.0,
        "regularization": 1.0e-5,
        "tubes": 64,
    }
    choices = {
        "hidden": (2, 4, 8, 12, 16),
        "activation": ("tanh", "silu", "rational"),
        "steepness": (3.0, 5.0, 8.0, 10.0, 14.0, 20.0, 32.0),
        "regularization": (1.0e-6, 1.0e-5, 1.0e-4, 1.0e-3),
        "tubes": (16, 64),
    }
    trials = [baseline]
    sample = qmc.LatinHypercube(d=len(choices), seed=8509).random(16)
    for coordinates in sample:
        row = {
            k: v[int(x * len(v))]
            for (k, v), x in zip(choices.items(), coordinates, strict=True)
        }
        if row not in trials:
            trials.append(row)
    return trials


def training_data():
    full, small = [], []
    for family, seed in zip(FAMILIES, (SEED, 8201, 8202, 8203), strict=True):
        snapshots = sections(16, seed, family)
        full.extend(snapshots)
        small.extend(snapshots[: 4 * 17])
    return {16: small, 64: full}


def fit_candidate(rows, spec, screen):
    x, h, b, scales = rows
    if screen and len(h) > CAP:
        # Preserve large-gradient targets and sample the remainder uniformly.
        # Inverse inclusion weights preserve the expected full-data objective.
        order = np.argsort(h, kind="stable")
        keep = CAP // 4
        tail = order[:-keep]
        subset = np.random.default_rng(3167).choice(tail, CAP - keep, replace=False)
        ids = np.r_[order[-keep:], subset]
        weight = np.r_[np.ones(keep), np.full(len(subset), len(tail) / len(subset))]
        x, h, b = x[ids], h[ids] * weight, b[ids] * weight
    diag = {}
    tick = perf_counter()
    _, gate, _ = fit_rows(
        x,
        h,
        b,
        scales,
        hidden=spec["hidden"],
        activation=spec["activation"],
        regularization=spec["regularization"],
        maxiter=2500 if screen else 6500,
        diagnostics=diag,
    )
    diag.update(rows=len(x), seconds=perf_counter() - tick)
    return gate, diag


def model_for(size, latent, spec, gate, cells, threshold, bias):
    calibrated = Gate(
        gate.hidden, gate.bias, gate.output, gate.offset + bias, gate.activation
    )
    if latent == 1:
        model = ContinuousGate(
            cells, size, SCALES, calibrated, steepness=spec["steepness"]
        )
    else:
        model = MultiMeanGate(
            cells, size, SCALES, calibrated, latent, steepness=spec["steepness"]
        )
    model.threshold = threshold
    return model


def gate_from(weights, key, activation):
    return Gate(
        *(weights[key + "_" + p] for p in PARAMS[:-1]),
        float(weights[key + "_offset"]),
        activation,
    )


def geometry_search(size, latent, data, screen_cases, select_cases, test_cases):
    trials = design()
    screening = []
    cached = {}

    def rows_for(spec):
        key = (spec["tubes"], spec["steepness"])
        if key not in cached:
            cached[key] = collect_rows(
                WIDTH, WIDTH // size, data[key[0]], submeans=latent, steepness=key[1]
            )
        return cached[key]

    for idx, spec in enumerate(trials):
        gate, diag = fit_candidate(rows_for(spec), spec, True)
        local = assess(
            model_for(size, latent, spec, gate, 512, 0.02, 0.0),
            screen_cases,
            SCREEN_CFLS,
        )
        screening.append(
            {
                "trial": idx,
                "fit": diag,
                "score": None if local is None else float(np.mean(local)),
            }
        )
    ranked = sorted(
        (r for r in screening if r["score"] is not None), key=lambda r: r["score"]
    )
    if not ranked:
        raise RuntimeError(f"No admissible screen for size {size} and rank {latent}")
    finalists = list(dict.fromkeys([0, *(r["trial"] for r in ranked[:3])]))
    fits, calibrations, models = {}, {}, {}
    for idx in finalists:
        spec = trials[idx]
        gate, diag = fit_candidate(rows_for(spec), spec, False)
        fits[idx] = diag
        if not diag["converged"]:
            continue
        models[idx] = gate
        scores = []
        for threshold, bias in product(THRESHOLDS, BIASES):
            local = assess(
                model_for(size, latent, spec, gate, 512, threshold, bias),
                select_cases,
                FINAL_CFLS,
            )
            scores.append(
                {
                    "threshold": threshold,
                    "bias": bias,
                    "score": None if local is None else float(np.mean(local)),
                }
            )
        calibrations[idx] = scores
    options = [
        (v["score"], i, v["threshold"], v["bias"])
        for i, values in calibrations.items()
        for v in values
        if v["score"] is not None
    ]
    if not options or 0 not in models:
        raise RuntimeError(f"No converged finalist or anchor for {(size, latent)}")
    best, winning, best_threshold, best_bias = min(options)
    records = {}
    weights = {}
    for label, idx, threshold, bias in [
        ("selected", winning, best_threshold, best_bias),
        ("anchor", 0, 0.02, 0.0),
    ]:
        key = f"s{size}_k{latent}_{label}"
        gate = models[idx]
        spec = trials[idx]
        model = model_for(size, latent, spec, gate, 512, threshold, bias)
        paired = assess(model, test_cases, FINAL_CFLS)
        records[label] = {
            "key": key,
            "trial": idx,
            "threshold": threshold,
            "logit_bias": bias,
            "spec": spec,
            "untouched_scores": paired,
        }
        weights.update({key + "_" + p: getattr(gate, p) for p in PARAMS})
    return {
        "size": size,
        "latent_per_field": latent,
        "screen": screening,
        "full_fits": fits,
        "calibrations": calibrations,
        "selection_score": best,
        "models": records,
    }, weights


def search(resume=False):
    data = None
    pools = [
        local_cases(s, n)
        for s, n in [(SCREEN_SEED, 2), (SELECTION_SEED, 4), (TEST_SEED, 8)]
    ]
    cache = ROOT / "runs/ae-search-v1"
    cache.mkdir(parents=True, exist_ok=True)
    results = []
    archive = {}
    for size, latent in GEOMETRIES:
        path = cache / f"s{size}_k{latent}.json"
        checkpoint = path.with_suffix(".npz")
        if resume and path.exists() and checkpoint.exists():
            record = json.loads(path.read_text())
            with np.load(checkpoint) as w:
                weights = dict(w)
        else:
            if data is None:
                data = training_data()
            record, weights = geometry_search(size, latent, data, *pools)
            np.savez_compressed(checkpoint, **weights)
            path.write_text(json.dumps(record, allow_nan=False))
        results.append(record)
        archive.update(weights)
        print(
            f"Element {size}, latent {latent} per field: local selection error {100 * record['selection_score']:.3f}%",
            flush=True,
        )
    report = {
        "design": design(),
        "geometries": results,
        "screen_seed": SCREEN_SEED,
        "selection_seed": SELECTION_SEED,
        "test_seed": TEST_SEED,
        "screen_cases": len(pools[0]),
        "selection_cases": len(pools[1]),
        "untouched_cases": len(pools[2]),
        "screen_cfls": SCREEN_CFLS,
        "final_cfls": FINAL_CFLS,
        "training_seeds": [SEED, 8201, 8202, 8203],
        "families": list(FAMILIES),
        "local_tube_cells": 4 * WIDTH,
        "initial_weight_seed": 714,
        "shortlist_per_geometry": 3,
        "times_per_training_tube": 17,
        "screen_row_cap": CAP,
    }
    np.savez_compressed(OUT / "ae-tuning-weights.npz", **archive)
    (OUT / "ae-tuning-selection.json").write_text(
        json.dumps(report, indent=1, allow_nan=False) + "\n"
    )


def load_tuned_model(cells, size, latent, label="selected"):
    report = json.loads((OUT / "ae-tuning-selection.json").read_text())
    row = next(
        (
            r
            for r in report["geometries"]
            if (r["size"], r["latent_per_field"]) == (size, latent)
        ),
        None,
    )
    if row is None or label not in row["models"]:
        raise ValueError("Unknown trained geometry or model label")
    info = row["models"][label]
    with np.load(OUT / "ae-tuning-weights.npz") as w:
        gate = gate_from(w, info["key"], info["spec"]["activation"])
    return model_for(
        size, latent, info["spec"], gate, cells, info["threshold"], info["logit_bias"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="reuse completed geometry searches from this study",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        search(args.resume)
