"""Run from Vortex with OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1."""

from time import perf_counter
import json
import numpy as np
from hyper import Accelerated, collateral, compile_kernel
from reduction import Model, train
from run import N, RANK, SIDE, STEPS, VORTICES, errors, regression, simulate
from vortex import (
    BETA,
    DT,
    DX,
    GAMMA,
    RHO,
    ROOT,
    SOUND,
    WIND,
    gold,
    increment,
    initial,
    integrate,
    output,
)

K, TOL = 48, 0.005


class NativeFull:
    def __init__(self, model):
        self.model = model

    def encode(self, q):
        return q

    def decode(self, q):
        return q

    def rhs(self, q):
        m = self.model
        m.kernel(
            N, 64, m.idx, m.W, q, m.work, m.delta, *WIND, GAMMA, -DT * SOUND / DX, 0.0
        )
        return m.delta


def main():
    basis = train(SIDE)
    check = regression(basis)
    modes = collateral()
    par = compile_kernel()
    serial = compile_kernel(False)

    def make(k=K, tol=TOL, n=N, kernel=par):
        return Accelerated(basis, RANK, n, modes, k, kernel, tol)

    q = initial(N, VORTICES)
    hyper = make()
    exact = make(64, 0.0)
    native = NativeFull(exact)
    # Include a negative mass flux and a periodic seam in the full-sampling test.
    probe = initial(N, [(0, 0, 2.0, 1.1)])
    probe[1:, 0:5] *= -1
    np.testing.assert_allclose(
        native.rhs(probe), increment(probe), rtol=1e-11, atol=2e-14
    )
    np.testing.assert_allclose(
        hyper.rhs(hyper.encode(q)),
        make(kernel=serial).rhs(hyper.encode(q)),
        rtol=1e-11,
        atol=1e-13,
    )
    archive = list(integrate(initial(48, [(12, 12, 1, BETA)]), 10, make(n=48)))[-1]
    check["hyper_vs_erf"] = errors(output(archive), gold())
    models = {
        "full": None,
        "rom": Model(basis, RANK, N),
        "native_full": native,
        "native_rom": exact,
        "qdeim_only": make(K, 0.0),
        "cutoff_only": make(64, TOL),
        "hyper_serial": make(kernel=serial),
        "hyper": hyper,
    }
    runs = {k: [] for k in models}
    final = {}
    rng = np.random.default_rng(42)
    for trial in range(6):
        for name in rng.permutation(list(models)):
            model = models[name]
            if isinstance(model, Accelerated):
                model.active.clear()
            t = perf_counter()
            trajectory = simulate(q, model)
            elapsed = perf_counter() - t
            if trial:
                runs[name].append(elapsed)
            if trial == 5:
                final[name] = trajectory[-1].copy()
                if name == "full":
                    full = trajectory
                if name == "hyper":
                    rom = trajectory
            del trajectory
        print(trial, {k: round(v[-1], 4) for k, v in runs.items() if v}, flush=True)
    np.testing.assert_allclose(final["native_full"], full[-1], atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(
        final["native_rom"], final["rom"], atol=1e-11, rtol=1e-11
    )
    assert np.isfinite(rom).all() and rom[:, 0].min() > 0
    drift = abs(rom.sum(axis=(2, 3)) / q.sum(axis=(1, 2)) - 1).max(axis=0)
    assert drift.max() < 1e-11
    frames = [errors(output(a), output(b)) for a, b in zip(rom, full)]
    assert frames[-1]["density"] < 0.01
    times = {k: float(np.median(v)) for k, v in runs.items()}
    fraction = np.mean(hyper.active) * K / N**2
    assert len(hyper.active) == 3 * STEPS
    report = dict(
        archive=check,
        training_grid=48,
        training_steps=48,
        training_cases=8,
        patch_side=SIDE,
        modes_per_patch=RANK,
        test_grid=N,
        steps=STEPS,
        dt=DT,
        dx=DX,
        area_ratio=(N / 48) ** 2,
        vortices=VORTICES,
        full_dof=3 * N * N,
        reduced_dof=RANK * (N // SIDE) ** 2,
        samples_per_active_patch=K,
        amplitude_cutoff=TOL,
        sample_rows=hyper.idx[:K].tolist(),
        nonlinear_fraction=float(fraction),
        mean_active_patches=float(np.mean(hyper.active)),
        max_relative_drift_mass_xmom_ymom=drift.tolist(),
        min_density_kg_m3=float(rom[:, 0].min() * RHO),
        final_relative_perturbation_errors={
            k: errors(output(v), output(full[-1])) for k, v in final.items()
        },
        space_time_density_perturbation_error=float(
            np.linalg.norm(rom[:, 0] - full[:, 0]) / np.linalg.norm(full[:, 0] - 1)
        ),
        median_seconds=times,
        trial_seconds=runs,
        trials=5,
        speedup_vs_python_full=times["full"] / times["hyper"],
        speedup_vs_native_full=times["native_full"] / times["hyper"],
        speedup_vs_original_rom=times["rom"] / times["hyper"],
        speedup_vs_native_rom=times["native_rom"] / times["hyper"],
    )
    (ROOT / "hyper_results.json").write_text(
        json.dumps(dict(report, errors=frames), indent=2) + "\n"
    )
    print(times, frames[-1], fraction, drift, flush=True)
    from movie import render

    render(full[:, 0] - 1, rom[:, 0] - 1, report, frames)


if __name__ == "__main__":
    main()
