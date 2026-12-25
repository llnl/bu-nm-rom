"""Fit local POD and shallow autoencoder candidates for the online Sod sweep."""

import json
from time import perf_counter

import numpy as np
from autoencoder import collect_rows, fit_rows
from improve_sod import CORPORA, FAMILIES, ROOT, SEED, WIDTH
from shock_tube import local_runs
from sod_elements import train_mode
from threadpoolctl import threadpool_limits

OUT = ROOT / "results"


def sections(cases, seed, family):
    # local_runs yields one snapshot every four fine steps. Keep every eighth
    # saved time (including both endpoints) in every tube for the factorial study.
    return [
        q for _, step, q, _ in local_runs(WIDTH, cases, seed, family) if step % 32 == 0
    ]


def spatial_basis(fields, size, rank=4):
    """Constant mode plus leading POD modes of centered conserved fields."""
    cov = np.zeros((3, size, size))
    for q in fields:
        blocks = q[WIDTH : 3 * WIDTH].reshape(-1, size, 3)
        values = (blocks - blocks.mean(axis=1, keepdims=True)).transpose(2, 1, 0)
        cov += values @ values.transpose(0, 2, 1)
    normalized = cov / np.maximum(cov.trace(axis1=1, axis2=2), 1.0e-20)[:, None, None]
    _, vectors = np.linalg.eigh(normalized.sum(axis=0))
    return np.column_stack((np.full(size, 1 / np.sqrt(size)), vectors[:, -1:-rank:-1]))


def train():
    start = perf_counter()
    base = sections(16, SEED, "riemann")
    enriched = base.copy()
    for index, family in enumerate(FAMILIES[1:]):
        enriched.extend(sections(16, 8201 + index, family))
    metadata = {"generation_seconds": perf_counter() - start, "fits": []}
    weights = {}
    for corpus, fields in [("original16", base), ("targeted64", enriched)]:
        for size in (4, 8, 16):
            name = f"{corpus}_s{size}"
            tick = perf_counter()
            weights[name + "_mode"] = train_mode(fields, WIDTH, size)[0]
            weights[name + "_basis"] = spatial_basis(fields, size)
            metadata["fits"].append(
                {
                    "id": name,
                    "method": "POD",
                    "corpus": corpus,
                    "size": size,
                    "training_times_per_tube": 17,
                    "seconds": perf_counter() - tick,
                }
            )
            tick = perf_counter()
            x, h, b, scales = collect_rows(WIDTH, WIDTH // size, fields)
            extraction = perf_counter() - tick
            weights["scales"] = scales
            for hidden in (4, 8):
                for activation in ("tanh", "rational", "silu"):
                    tick = perf_counter()
                    label = f"{name}_{activation}_h{hidden}"
                    diagnostics = {}
                    _, gate, _ = fit_rows(
                        x,
                        h,
                        b,
                        scales,
                        hidden=hidden,
                        activation=activation,
                        maxiter=5000,
                        diagnostics=diagnostics,
                    )
                    if not diagnostics["converged"]:
                        raise RuntimeError(f"{label}: {diagnostics}")
                    for param in ("hidden", "bias", "output", "offset"):
                        weights[label + "_" + param] = getattr(gate, param)
                    metadata["fits"].append(
                        dict(
                            id=label,
                            method="AE",
                            corpus=corpus,
                            size=size,
                            hidden=hidden,
                            activation=activation,
                            training_times_per_tube=17,
                            rows=len(x),
                            feature_seconds=extraction,
                            seconds=perf_counter() - tick,
                            **diagnostics,
                        )
                    )
            print("Trained", name, flush=True)
    # Add the previously fitted dense-time checkpoints at their actual group sizes.
    with np.load(OUT / "sod-elements.npz") as old:
        for corpus in CORPORA:
            weights[corpus + "_full_mode"] = old[corpus + "_mode"]
            for param in ("hidden", "bias", "output", "offset"):
                weights[corpus + "_full_" + param] = old[corpus + "_" + param]
    metadata["reused_dense_time_checkpoints"] = list(CORPORA)
    np.savez_compressed(OUT / "pareto-weights.npz", **weights)
    (OUT / "pareto-training.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
