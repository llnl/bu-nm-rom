"""Extend the scale-up case without restarting, retraining or reprojecting."""

import json
from time import perf_counter_ns
import random
import numpy as np
from demo import (
    BLOCK,
    DT,
    DX,
    ROOT,
    STEPS,
    STENCIL,
    TracerROM,
    initial,
    integrate,
    rel,
    transport,
    wind_profile,
)
from scaleup import N, RANK, PLUMES
from fast_decode import make_decoder

CHUNKS = 10
STRIDE = 4
OUT = ROOT / "ERF-DD-FEM-Long"


def timed(runs, trials):
    rng = random.Random(42)
    samples = {key: [] for key in runs}
    for i in range(trials + 3):
        for key in rng.sample(list(runs), len(runs)):
            start = perf_counter_ns()
            runs[key]()
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= 3:
                samples[key].append(elapsed)
    return {key: float(np.median(values)) for key, values in samples.items()}


def main():
    field = sum(a * initial(N, r, x, z) for x, z, r, a in PLUMES)
    modes = np.load(ROOT / "wide_pod_12.npy", allow_pickle=False)
    model = TracerROM(modes, RANK, N)
    operator = transport(N, 8)
    decode, backend = make_decoder(model)
    assert np.all(np.any(model.project(field), axis=1))

    def full_chunks(count):
        state = field.ravel()
        for _ in range(count):
            fields = integrate(operator, state).reshape(STEPS + 1, N, N)
            state = fields[-1].copy().ravel()
            yield fields

    def reduced_chunks(count, decoder):
        state = model.project(field)
        for _ in range(count):
            coeff = model.advance(state)
            state = coeff[:, -1].copy()
            yield decoder(coeff)

    def consume(chunks):
        for fields in chunks:
            del fields

    short = timed(
        {
            "full": lambda: integrate(operator, field.ravel()),
            "previous": lambda: model.predict(field),
            "optimized": lambda: decode(model.advance(model.project(field))),
        },
        31,
    )
    print("80 steps", short, flush=True)
    times = timed(
        {
            "full": lambda: consume(full_chunks(CHUNKS)),
            "previous": lambda: consume(reduced_chunks(CHUNKS, model.reconstruct)),
            "rom": lambda: consume(reduced_chunks(CHUNKS, decode)),
        },
        11,
    )
    print("800 steps", times, flush=True)

    full_movie, rom_movie, errors = [], [], []
    drift = peak = diff_sq = ref_sq = decoder_diff = 0.0
    previous = reduced_chunks(CHUNKS, model.reconstruct)
    for i, (full, rom, old) in enumerate(
        zip(full_chunks(CHUNKS), reduced_chunks(CHUNKS, decode), previous)
    ):
        decoder_diff = max(decoder_diff, float(np.max(np.abs(rom - old))))
        start = 1 if i else 0
        for a, b in zip(rom[start:], full[start:]):
            delta = a - b
            num = np.sum(delta**2)
            den = np.sum(b**2)
            diff_sq += num
            ref_sq += den
            errors.append(float(np.sqrt(num / den)))
            peak = max(peak, float(np.max(abs(delta))))
            drift = max(drift, float(abs(a.sum() / field.sum() - 1)))
        for movie, data in [(full_movie, full), (rom_movie, rom)]:
            movie.extend(data[:-1:STRIDE].copy())
            if i == CHUNKS - 1:
                movie.append(data[-1].copy())
    steps = CHUNKS * STEPS
    assert len(errors) == steps + 1 and drift < 1e-12 and decoder_diff < 1e-12
    freq = 2 * np.pi * np.fft.rfftfreq(N)
    symbol = sum(w * np.exp(-1j * freq * k) for k, w in STENCIL)
    m = -DT * symbol[:, None] * wind_profile((np.arange(N) + 0.5) * DX, 8)
    check = np.fft.irfft(
        np.fft.rfft(field, axis=0) * (1 + m + m**2 / 2 + m**3 / 6) ** steps, n=N, axis=0
    )
    check_error = rel(check, full_movie[-1])
    assert check_error < 1e-11
    squared_error = (rom_movie[-1] - full_movie[-1]) ** 2
    bottom_fraction = squared_error[:, : int(4 / DX)].sum() / squared_error.sum()
    metrics = dict(
        training_grid=48,
        basis_file="wide_pod_12.npy",
        area_ratio=(N / 48) ** 2,
        bottom_4m_squared_error_fraction=float(bottom_fraction),
        final_prediction_min=float(rom_movie[-1].min()),
        final_prediction_max=float(rom_movie[-1].max()),
        grid=N,
        patch_cells=BLOCK,
        domain_side_m=N * DX,
        local_rank=RANK,
        steps=steps,
        dt=DT,
        elapsed_seconds=steps * DT,
        frame_stride=STRIDE,
        full_dof=N * N,
        reduced_dof=(N // BLOCK) ** 2 * RANK,
        median_online_ms=times,
        trials=11,
        speedup=times["full"] / times["rom"],
        short_median_ms=short,
        short_trials=31,
        backend=backend,
        max_decoder_difference=decoder_diff,
        full_fourier_check=check_error,
        mass_drift=drift,
        final_error=errors[-1],
        max_absolute_error=peak,
        space_time_error=float(np.sqrt(diff_sq / ref_sq)),
        highest_frame_error=max(errors),
        checkpoint_errors={s: errors[s] for s in range(0, steps + 1, STEPS)},
    )
    print(metrics, flush=True)
    OUT.with_suffix(".json").write_text(
        json.dumps(dict(metrics, frame_errors=errors), indent=2) + "\n"
    )
    from scaleup_render import present

    present(full_movie, rom_movie, metrics, errors, OUT)


if __name__ == "__main__":
    main()
