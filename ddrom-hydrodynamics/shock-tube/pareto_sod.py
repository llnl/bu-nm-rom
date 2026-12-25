"""Measure the empirical Pareto fronts for the 1D Sod problem."""

import json
import platform
from time import perf_counter

import numpy as np
from autoencoder import Gate
from benchmark import END, FRAMES, STEPS, relative_l1
from improve_sod import CORPORA, ROOT, N
from pareto_elements import CommonOutput, LinearDG, ModalPOD
from shock_tube import conserved, exact, primitive
from sod_elements import CompiledDG, LinearElement, NonlinearElement, rollout
from threadpoolctl import threadpool_limits

METHODS = ("DG", "POD", "AE")
METRICS = ("mean", "density", "velocity", "pressure")
REPEATS = 7
OUT = ROOT / "results"


def step_counts(elements, factors, extra=()):
    # All trajectories reach the same 41 physical times with whole RK steps.
    interval = FRAMES - 1
    return sorted(
        {
            max(interval, int(np.ceil(elements * f / interval)) * interval)
            for f in factors
        }
        | set(extra)
    )


def candidates(weights):
    cases = []

    def add(method, model, steps, **settings):
        cfg = CommonOutput(model, N)
        for count in steps:
            cases.append(
                (
                    cfg,
                    dict(
                        id=f"{method}-{len(cases):04d}",
                        method=method,
                        steps=count,
                        **settings,
                    ),
                )
            )

    for cells in (32, 64, 128, 256, 512, 1024, 2048, 4096):
        for contact in (True, False):
            extra = {4096: (STEPS,), 1024: (720,)}.get(cells, ())
            add(
                "DG",
                CompiledDG(cells, contact=contact),
                step_counts(cells, (0.40, 0.48, 0.54, 0.70, 1.0), extra),
                native_cells=cells,
                degree=0,
                contact_flux=contact,
            )
            if 2 * cells <= N:
                add(
                    "DG",
                    LinearDG(cells, N, contact),
                    step_counts(cells, (0.55, 0.9, 1.4, 2.0)),
                    native_cells=cells,
                    degree=1,
                    contact_flux=contact,
                )

    def add_pod(cells, size, corpus, dense=False):
        name = corpus + ("_full" if dense else f"_s{size}")
        blocks = cells // size
        common = {
            "native_cells": cells,
            "block_size": size,
            "corpus": corpus,
            "training_times_per_tube": 129 if dense else 17,
            "contact_flux": True,
        }
        for faces in sorted({1, min(3, size - 1)}):
            add(
                "POD",
                LinearElement(
                    cells, weights[name + "_mode"], samples=faces, contact=True
                ),
                step_counts(blocks, (0.72, 1.0, 1.4, 2.0)),
                rank=2,
                interior_faces=faces,
                **common,
            )
        if not dense:
            for rank in (3, 4):
                if rank >= size:  # rank == size spans the full DG(0) space.
                    continue
                add(
                    "POD",
                    ModalPOD(cells, weights[name + "_basis"][:, :rank]),
                    step_counts(blocks, (0.5 * rank, 0.8 * rank, 1.2 * rank)),
                    rank=rank,
                    interior_faces=size - 1,
                    **common,
                )

    def add_ae(cells, size, corpus, hidden, activation, dense=False):
        name = corpus + ("_full" if dense else f"_s{size}_{activation}_h{hidden}")
        gate = Gate(
            *(weights[name + "_" + p] for p in ("hidden", "bias", "output")),
            float(weights[name + "_offset"]),
            activation,
        )
        model = NonlinearElement(cells, size, weights["scales"], gate, contact=True)
        add(
            "AE",
            model,
            step_counts(cells // size, (0.38, 0.50, 0.70, 1.0)),
            native_cells=cells,
            block_size=size,
            latent_per_field_per_128_cells=128 // size,
            hidden=hidden,
            activation=activation,
            corpus=corpus,
            training_times_per_tube=129 if dense else 17,
            contact_flux=True,
        )

    for cells in (256, 512, 1024, 2048, 4096):
        for size in (4, 8, 16):
            for corpus in ("original16", "targeted64"):
                add_pod(cells, size, corpus)
                for hidden in (4, 8):
                    for activation in ("tanh", "rational", "silu"):
                        add_ae(cells, size, corpus, hidden, activation)
        for corpus in CORPORA:
            add_pod(cells, 8, corpus, dense=True)
            add_ae(cells, 4, corpus, 8, "tanh", dense=True)
    return cases


def frontier(rows, metric):
    """Return all nondominated rows; tied coordinates have the same status."""
    ordered = sorted(rows, key=lambda r: (r["seconds"], r["error"][metric], r["id"]))
    result = []
    best = np.inf
    best_time = -1.0
    for row in ordered:
        error = row["error"][metric]
        if error < best or (error == best and row["seconds"] == best_time):
            result.append(row)
            best = error
            best_time = row["seconds"]
    return result


def compare(cases=None, output_file="pareto-sod.json"):
    if cases is None:
        with np.load(OUT / "pareto-weights.npz") as weights:
            cases = candidates(dict(weights))
    centers = (np.arange(N) + 0.5) / N
    initial = conserved(exact(centers, 0.0))
    truth = exact(centers, END)
    rng = np.random.default_rng(86021)
    for model, row in cases:
        row["unknowns"] = model.encode(initial).size
        row["timings"] = []
    # Screen full rollouts outside timing. This also warms every compiled kernel.
    valid = []
    for model, row in cases:
        try:
            _, q, budget = rollout(model, initial, row["steps"], FRAMES, END)
            error = relative_l1(primitive(q[-1]), truth)
            balance = float(np.abs(budget).max())
            if not np.isfinite(error).all() or not balance < 1.0e-10:
                raise FloatingPointError("Nonfinite error or failed conservation check")
            row.update(
                error=dict(zip(METRICS, [float(error.mean()), *error], strict=True)),
                max_abs_balance=balance,
            )
            valid.append((model, row))
            del q
        except (FloatingPointError, ZeroDivisionError, OverflowError) as exc:
            row["rejected"] = str(exc)
        except ValueError as exc:
            if "Inadmissible" not in str(exc):
                raise
            row["rejected"] = str(exc)
    print(f"Timing {len(valid)} admissible settings of {len(cases)}", flush=True)
    for repeat in range(REPEATS):
        for index in rng.permutation(len(valid)):
            model, row = valid[index]
            start = perf_counter()
            output = rollout(model, initial, row["steps"], FRAMES, END)
            row["timings"].append(perf_counter() - start)
            del output
        print(f"Timing pass {repeat + 1}/{REPEATS}", flush=True)
    rows = [row for _, row in valid]
    for row in rows:
        row["seconds"] = float(np.median(row["timings"]))
        row["iqr_seconds"] = np.percentile(row["timings"], [25, 75]).tolist()
    baseline = next(
        r
        for r in rows
        if r["method"] == "DG"
        and r["degree"] == 0
        and r["native_cells"] == N
        and r["steps"] == STEPS
        and r["contact_flux"]
    )
    for row in rows:
        row["speedup"] = baseline["seconds"] / row["seconds"]
    fronts = {
        metric: {
            m: [
                r["id"] for r in frontier([r for r in rows if r["method"] == m], metric)
            ]
            for m in METHODS
        }
        for metric in METRICS
    }
    report = {
        "baseline_id": baseline["id"],
        "baseline_seconds": baseline["seconds"],
        "times": FRAMES,
        "common_cells": N,
        "end_time": END,
        "repeats": REPEATS,
        "order_seed": 86021,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "relative_error": "final spatial L1 per primitive field; mean gives each field equal weight",
        "fronts": fronts,
        "configurations": [r for _, r in cases],
    }
    (OUT / output_file).write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        compare()
