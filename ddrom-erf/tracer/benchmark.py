"""Compare the same 80 steps and 81 output frames using three solvers."""

import json
import random
from time import perf_counter_ns

import numpy as np
import scipy.sparse as sp

from demo import (
    BLOCK,
    ROOT,
    TracerROM,
    initial,
    integrate,
    local_basis,
    read_gold,
    rel,
    wide_modes,
    transport,
)
from ddrom.train.train_pod import GridConfig, build_rows_by_sid


def original(modes, rank, n):
    """Original global sparse projection retained as an independent check."""
    basis = local_basis(modes, rank)
    rows = np.concatenate(build_rows_by_sid(GridConfig(n, n, n // BLOCK, n // BLOCK)))
    decoder = sp.kron(sp.eye((n // BLOCK) ** 2), basis, format="csr")[np.argsort(rows)]
    reduced = (decoder.T @ transport(n, 8) @ decoder).tocsr()

    def predict(q):
        coefficients = integrate(reduced, decoder.T @ q.ravel())
        return (decoder @ coefficients.T).T.reshape(-1, n, n)

    return predict


def main():
    modes = wide_modes()
    field = initial(64, 2, 4, 4)
    full = transport(64, 8)
    old = original(modes, 12, 64)
    fast = TracerROM(modes, 12)
    trajectory = fast.predict(field)
    baseline = old(field)
    np.testing.assert_allclose(trajectory, baseline, atol=1e-12, rtol=1e-12)
    reference = integrate(full, field.ravel()).reshape(trajectory.shape)
    gold = read_gold()
    assert rel(reference[-1], gold) < 1e-11
    np.testing.assert_allclose(
        rel(trajectory[-1], gold), 0.018981679876014068, atol=1e-11
    )
    drift = np.max(np.abs(trajectory.sum(axis=(1, 2)) / field.sum() - 1))
    assert drift < 1e-12

    tasks = {
        "full_online": lambda: integrate(full, field.ravel()),
        "original_online": lambda: old(field),
        "optimized_online": lambda: fast.predict(field),
        "full_with_setup": lambda: integrate(transport(64, 8), field.ravel()),
        "original_with_setup": lambda: original(modes, 12, 64)(field),
        "optimized_with_setup": lambda: TracerROM(modes, 12).predict(field),
    }
    samples = {name: [] for name in tasks}
    names = list(tasks)
    rng = random.Random(42)
    for trial in range(111):
        rng.shuffle(names)
        for name in names:
            start = perf_counter_ns()
            tasks[name]()
            elapsed = perf_counter_ns() - start
            if trial >= 10:
                samples[name].append(elapsed / 1e6)

    times = {name: float(np.median(values)) for name, values in samples.items()}
    result = dict(
        basis_file="wide_pod_12.npy",
        trials=101,
        warmups=10,
        median_ms=times,
        online_speedup_vs_full=times["full_online"] / times["optimized_online"],
        online_speedup_vs_original=times["original_online"] / times["optimized_online"],
        with_setup_speedup_vs_full=times["full_with_setup"]
        / times["optimized_with_setup"],
        max_change_from_original=float(abs(trajectory - baseline).max()),
        relative_final_error=rel(trajectory[-1], gold),
        relative_space_time_error=rel(trajectory, reference),
        relative_mass_drift=float(drift),
    )
    report = json.dumps(result, indent=2)
    print(report)
    (ROOT / "benchmark.json").write_text(report + "\n")
    return result


if __name__ == "__main__":
    main()
