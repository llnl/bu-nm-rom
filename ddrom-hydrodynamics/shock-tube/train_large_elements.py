"""Train larger local supports on the same independent 512-cell tubes as the Pareto study."""

import json
from time import perf_counter

import numpy as np
from autoencoder import collect_rows, fit_rows
from improve_sod import FAMILIES, SEED, WIDTH
from pareto_training import OUT, sections, spatial_basis
from sod_elements import train_mode
from threadpoolctl import threadpool_limits


def train():
    original = sections(16, SEED, "riemann")
    targeted = original.copy()
    for k, f in enumerate(FAMILIES[1:]):
        targeted.extend(sections(16, 8201 + k, f))
    weights = {}
    fits = []
    for corpus, fields in [("original16", original), ("targeted64", targeted)]:
        for size in (32, 64):
            start = perf_counter()
            prefix = f"{corpus}_s{size}"
            mode, energy = train_mode(fields, WIDTH, size)
            weights[prefix + "_mode"] = mode
            weights[prefix + "_basis"] = spatial_basis(fields, size, rank=8)
            for submeans in (1, size // 16):
                x, h, b, scales = collect_rows(
                    WIDTH, WIDTH // size, fields, submeans=submeans
                )
                diag = {}
                _, gate, _ = fit_rows(
                    x,
                    h,
                    b,
                    scales,
                    hidden=4,
                    activation="rational",
                    maxiter=5000,
                    diagnostics=diag,
                )
                if not diag["converged"]:
                    raise RuntimeError(f"Unconverged gate {prefix}: {diag}")
                label = prefix if submeans == 1 else prefix + f"_m{submeans}"
                for key in ("hidden", "bias", "output", "offset"):
                    weights[label + "_rational_h4_" + key] = getattr(gate, key)
                fits.append(
                    dict(
                        corpus=corpus,
                        block_size=size,
                        submeans=submeans,
                        local_tube_cells=4 * WIDTH,
                        retained_times=17,
                        training_rows=len(x),
                        odd_mode_energy=energy,
                        seconds=perf_counter() - start,
                        **diag,
                    )
                )
                start = perf_counter()
                print(label, diag["iterations"], flush=True)
    np.savez_compressed(OUT / "large-element-weights.npz", **weights)
    (OUT / "large-element-training.json").write_text(json.dumps(fits, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
