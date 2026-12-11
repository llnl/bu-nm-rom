"""Matched comparisons using identical geometry, POD, quadrature and stopping tolerances."""

import json
from pathlib import Path
from time import perf_counter
import numpy as np
from tissue import Model, error
from hyper import Sampled
from interface import Accelerated, Coarse
from benchmark_hyper import timed, verify
from kernel import native, dgemm


def run():
    data = np.load("fields.npz")
    rule = np.load("hyper_fields.npz")
    base = json.loads(Path("results.json").read_text())
    previous = json.loads(Path("hyper_results.json").read_text())
    p, T, A = data["pressure"], data["T"], data["full"]
    n = base["cells_per_side"]
    H = Sampled(n, T, base["edge_modes"], (rule["ids"], rule["weights"]))
    F = Model(n)
    initial = rule["hyper"]
    result = {
        "native_material": native is not None,
        "accelerate_blas": dgemm is not None,
        "previous_hyper_seconds": previous["hyper"]["median_seconds"],
        "previous_full_seconds": previous["full_chord"]["seconds"],
    }
    plans = {}
    for name, M in [("full", F), ("hyper", H)]:
        t = perf_counter()
        plans[name] = Accelerated(M) if name == "full" else Coarse(M)
        result[name] = dict(setup_seconds=perf_counter() - t, trajectories=[])
    result["global_correction_size"] = len(plans["hyper"].order)
    for trial in range(5):
        for name in (["full", "hyper"] if trial % 2 == 0 else ["hyper", "full"]):
            M, expected = (F, A) if name == "full" else (H, initial)
            Z, record = timed(M, p, len(A), plans[name])
            diff = max(error(a, z) for a, z in zip(expected, Z))
            if diff > 1.0e-6 or not np.isfinite(diff):
                raise RuntimeError("Field equivalence failed")
            record["max_relative_change"] = diff
            result[name]["trajectories"].append(record)
            if name == "hyper":
                sampled = Z
            else:
                ref = Z
    for name, fields in [("full", ref), ("hyper", sampled)]:
        entry = result[name]
        entry.update(verify(A, fields))
        entry["median_seconds"] = float(
            np.median([r["seconds"] for r in entry["trajectories"]])
        )
    h = result["hyper"]["median_seconds"]
    result["matched_speedup"] = result["full"]["median_seconds"] / h
    result["improvement"] = result["previous_hyper_seconds"] / h
    result["speedup_vs_previous_full"] = result["previous_full_seconds"] / h
    print("Matched speedup", result["matched_speedup"], flush=True)
    np.savez("interface_fields.npz", full=ref, hyper=sampled)
    Path("interface_results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
