"""Match latent dimensions and measure ringing, front thickness and conservation."""

import json
import platform
from time import perf_counter

import numpy as np

from autoencoder import FrontAutoencoder, fit
from benchmark import (
    CASES,
    END,
    FLUX_RANK,
    FRAMES,
    RANK,
    ROOT,
    SAMPLES,
    SEED,
    STEPS,
    TILES,
    WIDTH,
    relative_l1,
    wave_locations,
)
from shock_tube import (
    RIGHT,
    FullDG,
    LocalDG,
    exact,
    local_runs,
    primitive,
    simulate,
    sod_waves,
    train,
)

VAL_SEED = 3991
VAL_CASES = 4
FIELD_NAMES = ["density", "velocity", "pressure"]


def front_metrics(x, field, t):
    """Primitive-field variation in a window containing only the shock for t >= 0.1."""
    _, star, speeds = sod_waves()
    location = 0.5 + t * speeds[-1]
    window = abs(x - location) < 0.035
    local = field[window]
    jump = np.array(star) - RIGHT
    tv = abs(np.diff(local, axis=0)).sum(axis=0)
    excess = np.maximum(tv - abs(local[-1] - local[0]), 0) / jump
    coord = x[window]
    rho = local[:, 0]
    crossings = []
    for fraction in [0.9, 0.1]:
        value = RIGHT[0] + fraction * jump[0]
        idx = np.flatnonzero((rho[:-1] >= value) & (rho[1:] < value))
        if not len(idx):
            raise ValueError("Shock threshold outside diagnostic window")
        k = idx[np.argmin(abs(coord[idx] - location))]
        crossings.append(
            coord[k]
            + (value - rho[k]) * (coord[k + 1] - coord[k]) / (rho[k + 1] - rho[k])
        )
    return excess, (crossings[1] - crossings[0]) * len(x)


def validation(book, scales, gate, constant):
    tile = slice(WIDTH, 3 * WIDTH)
    models = {
        "pod": LocalDG(book, 4, SAMPLES),
        "linear": FrontAutoencoder(WIDTH, RANK, 4, scales),
        "constant_blend": FrontAutoencoder(
            WIDTH, RANK, 4, scales, lambda x: np.full(x.shape[:-1], constant)
        ),
        "autoencoder": FrontAutoencoder(WIDTH, RANK, 4, scales, gate),
    }
    num = {k: np.zeros(3) for k in models}
    denominator = np.zeros(3)
    for _, _, q, _ in local_runs(WIDTH, VAL_CASES, VAL_SEED):
        denominator += abs(q[tile]).sum(axis=0)
        for k, m in models.items():
            qhat = m.decode(m.encode(q))
            num[k] += abs(qhat[tile] - q[tile]).sum(axis=0)
    return {k: (v / denominator).tolist() for k, v in num.items()}


def main():
    path = ROOT / "results"
    path.mkdir(exist_ok=True)
    (ROOT / "runs").mkdir(exist_ok=True)
    start = perf_counter()
    scales, gate, constant = fit(WIDTH, RANK, CASES, SEED)
    fit_sec = perf_counter() - start
    np.savez(
        path / "front-autoencoder.npz",
        hidden=gate.hidden,
        bias=gate.bias,
        output=gate.output,
        offset=gate.offset,
        scales=scales,
        width=WIDTH,
        rank=RANK,
    )
    lib = train(WIDTH, RANK, FLUX_RANK, CASES, SEED)
    ae = FrontAutoencoder(WIDTH, RANK, TILES, scales, gate)
    linear = FrontAutoencoder(WIDTH, RANK, TILES, scales)
    # The same scalar blend applies independently to every field and location.
    fixed = FrontAutoencoder(
        WIDTH, RANK, TILES, scales, lambda x: np.full(x.shape[:-1], constant)
    )
    pod_model = LocalDG(lib, TILES, SAMPLES)
    common = STEPS // 3
    plans = {
        "full": (FullDG(TILES * WIDTH), STEPS),
        "pod": (pod_model, common),
        "pod_all_faces": (LocalDG(lib, TILES), common),
        "linear": (linear, common),
        "constant_blend": (fixed, common),
        "autoencoder": (ae, common),
        "autoencoder_240": (ae, STEPS // 9),
    }
    timing = {k: [] for k in plans}
    histories = {}
    residuals = {}
    for m, steps in plans.values():
        simulate(m, 12, 2, t_end=12 * END / steps)
    names = list(plans)
    for i in range(5):
        for name in names[i:] + names[:i]:
            m, steps = plans[name]
            start = perf_counter()
            times, q, r = simulate(m, steps, FRAMES, END)
            timing[name].append(perf_counter() - start)
            if i == 0:
                histories[name] = primitive(q)
                residuals[name] = abs(r).max(axis=0).tolist()
    x = (np.arange(ae.cells) + 0.5) / ae.cells
    truth = exact(x, END)
    mask = times >= 0.1
    report = {}
    curves = {}
    for name, pred in histories.items():
        excess, width = zip(
            *(front_metrics(x, s, t) for s, t in zip(pred[mask], times[mask]))
        )
        curves[name] = np.array(excess)
        sec = float(np.median(timing[name]))
        report[name] = dict(
            steps=plans[name][1],
            times_seconds=timing[name],
            median_seconds=sec,
            speedup_vs_full=float(np.median(timing["full"]) / sec),
            final_relative_L1_exact=relative_l1(pred[-1], truth).tolist(),
            final_relative_L1_full=relative_l1(
                pred[-1], histories["full"][-1]
            ).tolist(),
            mean_excess_TV=np.mean(excess, axis=0).tolist(),
            final_excess_TV=excess[-1].tolist(),
            mean_shock_width_cells=float(np.mean(width)),
            final_shock_width_cells=float(width[-1]),
            wave_locations=wave_locations(x, pred[-1, :, 0]),
            peak_abs_balance_residual=residuals[name],
            min_saved_density_pressure=pred[:, :, [0, 2]].min(axis=(0, 1)).tolist(),
        )
    holdout = validation(lib, scales, gate, constant)
    result = dict(
        width=WIDTH,
        tiles=TILES,
        latent_averages_per_tile_per_field=RANK,
        training_cases=CASES,
        seed=SEED,
        validation_cases=VAL_CASES,
        validation_seed=VAL_SEED,
        training_seconds=fit_sec,
        learned_constant_blend=constant,
        held_out_local_relative_L1_conserved=holdout,
        comparison=report,
        primitive_field_order=FIELD_NAMES,
        conserved_field_order=["density", "momentum", "total_energy"],
        numpy=np.__version__,
        platform=platform.platform(),
        metric_window_half_width=0.035,
        metric_start_time=0.1,
        metric_output_count=int(mask.sum()),
    )
    (path / "manifold-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez(
        ROOT / "runs/manifolds.npz",
        t=times,
        x=x,
        **{k: histories[k] for k in ["full", "pod", "linear", "autoencoder"]},
        **{f"tv_{k}": curves[k] for k in ["full", "pod", "linear", "autoencoder"]},
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
