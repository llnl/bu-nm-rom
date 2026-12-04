"""Run the multi-plume transfer test with the mixed-horizon POD basis."""

from fast_decode import make_decoder
import json
import random
from time import perf_counter_ns
import numpy as np
from demo import (
    BLOCK,
    DX,
    DT,
    STEPS,
    ROOT,
    TracerROM,
    initial,
    integrate,
    train,
    read_gold,
    rel,
    transport,
    wide_modes,
)

N = 256
RANK = 12
# x center, height, radius (meters), amplitude relative to the original bell.
PLUMES = [
    (5.0, 2.7, 2.7, 1.00),
    (20.3, 6.4, 2.5, 0.81),
    (28.5, 10.2, 2.9, 0.95),
    (10.3, 13.8, 3.0, 0.86),
    (19.7, 17.7, 2.6, 0.93),
    (4.2, 21.6, 2.3, 0.78),
    (25.2, 25.7, 2.8, 1.00),
    (13.1, 29.4, 2.6, 0.88),
]
OUT = ROOT / "ERF-DD-FEM-Scaleup"


def load_modes():
    # Only the original four 32 x 32 trajectories enter training.
    path = ROOT / "shared_pod.npy"
    if not path.exists():
        modes, _ = train()
        small = TracerROM(modes, RANK).predict(initial(64, 2, 4, 4))
        assert abs(rel(small[-1], read_gold()) - 0.009641610566478455) < 1e-10
        np.save(path, modes[:, : RANK - 1])
    return np.load(path, allow_pickle=False)


def benchmark(full_run, reduced_run):
    runs = {"full": full_run, "rom": reduced_run}
    samples = {name: [] for name in runs}
    rng = random.Random(42)
    for trial in range(34):
        for key in rng.sample(list(runs), 2):
            start = perf_counter_ns()
            runs[key]()
            elapsed = (perf_counter_ns() - start) / 1e6
            if trial >= 3:
                samples[key].append(elapsed)
    return {key: float(np.median(values)) for key, values in samples.items()}


def main():
    modes = wide_modes()
    field = sum(amp * initial(N, radius, x, z) for x, z, radius, amp in PLUMES)
    model = TracerROM(modes, RANK, N)
    np.testing.assert_array_equal(model.basis, TracerROM(modes, RANK, 64).basis)
    operator = transport(N, 8)
    decode, backend = make_decoder(model)

    def full_run():
        return integrate(operator, field.ravel()).reshape(STEPS + 1, N, N)

    def reduced_run():
        return decode(model.advance(model.project(field)))

    full = full_run()
    rom = reduced_run()
    np.testing.assert_allclose(rom, model.predict(field), rtol=1e-12, atol=1e-12)
    active = int(np.any(model.project(field), axis=1).sum())
    assert active == N // BLOCK
    # Cross-check against an independent Fourier solution of the discrete stencil.
    from demo import STENCIL, wind_profile

    frequency = 2 * np.pi * np.fft.rfftfreq(N)
    symbol = sum(w * np.exp(-1j * frequency * k) for k, w in STENCIL)
    wind = wind_profile((np.arange(N) + 0.5) * DX, 8)
    m = -DT * symbol[:, None] * wind
    factor = (1 + m + m**2 / 2 + m**3 / 6) ** STEPS
    check = np.fft.irfft(np.fft.rfft(field, axis=0) * factor, n=N, axis=0)
    assert rel(check, full[-1]) < 1e-11
    drift = float(np.max(abs(rom.sum(axis=(1, 2)) / field.sum() - 1)))
    assert drift < 1e-12
    errors = [rel(a, b) for a, b in zip(rom, full)]
    times = benchmark(full_run, reduced_run)
    metrics = dict(
        training_grid=48,
        basis_file="wide_pod_12.npy",
        backend=backend,
        grid=N,
        patch_cells=BLOCK,
        local_rank=RANK,
        plumes=PLUMES,
        domain_side_m=N * DX,
        active_bands=active,
        steps=STEPS,
        dt=DT,
        area_ratio_to_training=(N / 48) ** 2,
        full_dof=N * N,
        reduced_dof=(N // BLOCK) ** 2 * RANK,
        final_error=errors[-1],
        space_time_error=rel(rom, full),
        highest_frame_error=max(errors),
        max_absolute_error=float(abs(rom - full).max()),
        full_fourier_check=rel(check, full[-1]),
        mass_drift=drift,
        median_online_ms=times,
        trials=31,
        speedup=times["full"] / times["rom"],
    )
    OUT.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)
    from scaleup_render import present

    present(full, rom, metrics, errors, OUT)


if __name__ == "__main__":
    main()
