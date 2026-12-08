"""Timed eight-vortex comparison, independent checks and adaptive rank movie."""

import json
from time import perf_counter
import numpy as np
from adaptive import Adaptive
from adaptive_train import train_smooth
from hyper import Accelerated, collateral, compile_kernel
from reduced import Reduced, build
from reduction import train
from run import N, STEPS, VORTICES, errors, simulate
from run_hyper import NativeFull
from vortex import BETA, ROOT, gold, initial, output


def main():
    basis, modes = train_smooth()
    kernel = compile_kernel()
    fixed = Reduced(train(8), N, collateral(), build())
    native = NativeFull(Accelerated(basis, 64, N, modes, 64, kernel, 0.0))
    adaptive = Adaptive(basis, modes)
    smooth = Adaptive(basis, modes, cutoff=0)
    compact = Adaptive(basis, modes, 48)
    old = Accelerated(basis, 64, 48, modes, 32, kernel, 0.005)
    for q in [
        initial(48, []),
        initial(48, [(0.1, 23.9, 2.4, 1.0)]),
        initial(48, [(12, 12, 1, BETA)]),
    ]:
        z = compact.encode(q)
        ranks = np.empty(36, np.int32)
        compact.lib.choose(36, z, ranks, compact.cutoff)
        test = z + old.rhs(z)
        test[ranks == 3, 3:] = 0
        np.testing.assert_allclose(test, compact.advance(z, z, 1.0, ranks), atol=1e-12)
    archive = errors(output(compact.solve(q, 10)[-1]), gold())
    field = initial(N, VORTICES)
    runs = {
        "full": lambda: simulate(field, native),
        "previous80": lambda: fixed.solve(field, STEPS),
        "smooth64": lambda: smooth.solve(field, STEPS),
        "adaptive": lambda: adaptive.solve(field, STEPS),
    }
    times = {name: [] for name in runs}
    last = {}
    rng = np.random.default_rng(42)
    for trial in range(6):
        for name in rng.permutation(list(runs)):
            start = perf_counter()
            result = runs[name]()
            elapsed = perf_counter() - start
            if trial:
                times[name].append(elapsed)
            if trial == 5:
                last[name] = (
                    result if name in ("full", "adaptive") else result[-1:].copy()
                )
            del result
        print(trial, {k: round(v[-1], 5) for k, v in times.items() if v}, flush=True)
    full, rom = last["full"], last["adaptive"]
    ranks = adaptive.ranks.reshape(STEPS + 1, N // 8, N // 8)
    assert np.isfinite(rom).all() and rom[:, 0].min() > 0
    drift = abs(rom.sum(axis=(2, 3)) / field.sum(axis=(1, 2)) - 1).max(axis=0)
    assert drift.max() < 1e-11
    frames = [errors(output(a), output(b)) for a, b in zip(rom, full)]
    assert max(max(row.values()) for row in frames) < 0.01
    med = {k: float(np.median(v)) for k, v in times.items()}
    report = dict(
        grid=N,
        steps=STEPS,
        training_grid=80,
        training_cases=12,
        training_steps=72,
        samples=32,
        rank_threshold=adaptive.cutoff,
        flux_threshold=adaptive.tol,
        mean_rank=float(ranks.mean()),
        mean_active_dof=float(ranks.sum((1, 2)).mean()),
        rank_changes=int(np.count_nonzero(np.diff(ranks, axis=0))),
        high_rank_counts=(ranks == 64).sum((1, 2)).tolist(),
        nonlinear_fraction=float(np.mean(adaptive.active) * adaptive.k / N**2),
        max_relative_drift_mass_xmom_ymom=drift.tolist(),
        final_errors={
            k: errors(output(v[-1]), output(full[-1])) for k, v in last.items()
        },
        max_frame_errors={k: max(x[k] for x in frames) for k in frames[0]},
        archive_error=archive,
        trial_seconds=times,
        median_seconds=med,
        speedup={k: t / med["adaptive"] for k, t in med.items()},
    )
    # Translate, change radii and strengths, and move two cores across the periodic seam.
    shifted = [
        ((x - 16.25) % 128, (y + 30.35) % 128, r * (1.03 if i % 2 else 0.98), s * 0.96)
        for i, (x, y, r, s) in enumerate(VORTICES)
    ]
    test = initial(N, shifted)
    ref = simulate(test, native)[-1].copy()
    pred = Adaptive(basis, modes).solve(test, STEPS, False)[-1]
    report["shifted_case"] = dict(
        vortices=shifted, errors=errors(output(pred), output(ref))
    )
    (ROOT / "adaptive_results.json").write_text(
        json.dumps(dict(report, errors=frames), indent=2) + "\n"
    )
    print(
        {
            k: v
            for k, v in report.items()
            if k not in ("high_rank_counts", "trial_seconds")
        },
        flush=True,
    )
    from adaptive_movie import render

    render(full[:, 0], rom[:, 0], ranks, report, frames)


if __name__ == "__main__":
    main()
