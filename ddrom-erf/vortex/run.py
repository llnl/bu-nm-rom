"""Train once, verify the archived regression, then solve the eight-vortex extension."""

import json
from time import perf_counter
import numpy as np
from vortex import (
    BETA,
    DT,
    DX,
    RHO,
    ROOT,
    SOUND,
    WIND,
    gold,
    initial,
    integrate,
    output,
)
from reduction import Model, train

SIDE = 8
RANK = 80
STEPS = 96
N = 256
VORTICES = [
    (12, 18, 2.6, 0.94),
    (23, 18, 2.8, -0.91),
    (62, 15, 3.4, 1.02),
    (97, 39, 3.1, -1.06),
    (40, 54, 2.5, 0.88),
    (49, 59, 2.7, 0.93),
    (15, 96, 3.5, -0.94),
    (85, 94, 3.1, 1.0),
]
BACKGROUND = np.array([RHO, WIND[0] * SOUND, WIND[1] * SOUND, 1e5])[:, None, None]


def errors(pred, ref):
    delta = pred - ref
    signal = ref - BACKGROUND
    return {
        name: float(np.linalg.norm(delta[i]) / np.linalg.norm(signal[i]))
        for name, i in [("density", 0), ("velocity", slice(1, 3)), ("pressure", 3)]
    }


def regression(basis):
    field = initial(48, [(12, 12, 1, BETA)])
    ref = gold()
    full = output(list(integrate(field, 10))[-1])
    check = errors(full, ref)
    assert max(check.values()) < 1e-11
    rom = output(list(integrate(field, 10, Model(basis, RANK, 48)))[-1])
    return dict(full_vs_erf=check, rom_vs_erf=errors(rom, ref))


def simulate(field, model):
    states = np.empty((STEPS + 1, 3, N, N))
    for i, state in enumerate(integrate(field, STEPS, model)):
        states[i] = state
    return states


def compare(field, model):
    timings = {"full": [], "rom": []}
    for trial in range(6):
        order = ["full", "rom"] if trial % 2 == 0 else ["rom", "full"]
        for name in order:
            start = perf_counter()
            trajectory = simulate(field, model if name == "rom" else None)
            elapsed = perf_counter() - start
            if trial:
                timings[name].append(elapsed)
            if trial == 5:
                if name == "full":
                    full = trajectory
                else:
                    rom = trajectory
            del trajectory
    return full, rom, {k: float(np.median(v)) for k, v in timings.items()}


def main():
    basis = train(SIDE)
    check = regression(basis)
    print(check, flush=True)
    field = initial(N, VORTICES)
    model = Model(basis, RANK, N)
    np.testing.assert_allclose(model.basis.T @ model.basis, np.eye(RANK), atol=1e-11)
    full, rom, times = compare(field, model)
    assert np.isfinite(rom).all() and rom[:, 0].min() > 0 and full[:, 0].min() > 0
    totals = field.sum(axis=(1, 2))
    drift = abs(rom.sum(axis=(2, 3)) / totals - 1).max(axis=0)
    assert drift.max() < 1e-11
    per_frame = [errors(output(a), output(b)) for a, b in zip(rom, full)]
    final = per_frame[-1]
    density_error = np.linalg.norm(rom[:, 0] - full[:, 0]) / np.linalg.norm(
        full[:, 0] - 1
    )
    report = dict(
        archive=check,
        training_grid=48,
        training_steps=48,
        training_cases=8,
        patch_side=SIDE,
        modes_per_patch=RANK,
        test_grid=N,
        steps=STEPS,
        dx=DX,
        dt=DT,
        area_ratio=(N / 48) ** 2,
        vortices=VORTICES,
        full_dof=3 * N * N,
        reduced_dof=RANK * (N // SIDE) ** 2,
        max_relative_drift_mass_xmom_ymom=drift.tolist(),
        min_density_kg_m3=float(rom[:, 0].min() * RHO),
        final_relative_perturbation_errors=final,
        space_time_density_perturbation_error=float(density_error),
        median_seconds=times,
        online_speedup=times["full"] / times["rom"],
        trials=5,
    )
    print(report, flush=True)
    (ROOT / "vortex_results.json").write_text(
        json.dumps(dict(report, errors=per_frame), indent=2) + "\n"
    )
    from movie import render

    render(full[:, 0] - 1, rom[:, 0] - 1, report, per_frame)


if __name__ == "__main__":
    main()
