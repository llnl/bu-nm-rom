"""Measure mask pruning using paired full- and sampled-decoder Sod rollouts."""

import json
import platform
from time import perf_counter

import numpy as np

from autoencoder import FrontAutoencoder
from benchmark import (
    CASES,
    END,
    FRAMES,
    RANK,
    ROOT,
    SEED,
    STEPS,
    TILES,
    WIDTH,
    relative_l1,
    wave_locations,
)
from compare_manifolds import front_metrics
from masked_decoder import MaskedAutoencoder, train_masked
from shock_tube import FullDG, exact, local_runs, primitive, simulate


def main():
    path = ROOT / "results"
    start = perf_counter()
    weights, scales = train_masked(WIDTH, RANK, CASES, SEED)
    training_seconds = perf_counter() - start
    np.savez(
        path / "masked-weights.npz",
        **vars(weights),
        scales=scales,
        width=WIDTH,
        rank=RANK,
    )
    subnet = MaskedAutoencoder(WIDTH, RANK, TILES, weights, scales)
    full_decode = MaskedAutoencoder(WIDTH, RANK, TILES, weights, scales, subnet=False)
    gate = FrontAutoencoder.from_weights(path / "front-autoencoder.npz", TILES)
    plans = {
        "full_dg": (FullDG(subnet.cells), STEPS),
        "existing_gate": (gate, 720),
        "all_hidden": (full_decode, 720),
        "subnet": (subnet, 720),
        "subnet_240": (subnet, 240),
    }
    seconds = {k: [] for k in plans}
    test = {}
    residuals = {}
    names = list(plans)
    for m, steps in plans.values():
        simulate(m, 12, 2, 12 * END / steps)
    for i in range(5):
        for name in names[i:] + names[:i]:
            m, steps = plans[name]
            start = perf_counter()
            times, q, balance = simulate(m, steps, FRAMES, END)
            seconds[name].append(perf_counter() - start)
            if i == 0:
                test[name] = primitive(q)
                residuals[name] = abs(balance).max(axis=0).tolist()
    x = (np.arange(subnet.cells) + 0.5) / subnet.cells
    report = {}
    for k, u in test.items():
        tv, width = zip(*(front_metrics(x, q, t) for q, t in zip(u, times) if t >= 0.1))
        report[k] = dict(
            steps=plans[k][1],
            seconds=seconds[k],
            median_seconds=float(np.median(seconds[k])),
            final_relative_L1_vs_exact=relative_l1(u[-1], exact(x, END)).tolist(),
            final_width_cells=float(width[-1]),
            mean_excess_tv=np.mean(tv, axis=0).tolist(),
            conservation_max=residuals[k],
            wave_locations=wave_locations(x, u[-1, :, 0]),
            min_saved_density_pressure=u[:, :, [0, 2]].min(axis=(0, 1)).tolist(),
        )
    hidden = len(weights.output)
    active = 2 * RANK * hidden
    total = (WIDTH - RANK) * hidden
    max_diff = float(abs(test["all_hidden"] - test["subnet"]).max())
    np.testing.assert_allclose(test["all_hidden"], test["subnet"], rtol=0, atol=5e-10)
    main_time = report["subnet"]["median_seconds"]
    # Use new tubes independent of both training and the width-development seed.
    val = MaskedAutoencoder(WIDTH, RANK, 4, weights, scales)
    ref_gate = FrontAutoencoder.from_weights(path / "front-autoencoder.npz", 4)
    tile = slice(WIDTH, 3 * WIDTH)
    target = np.zeros(3)
    err = {"masked": np.zeros(3), "existing_gate": np.zeros(3)}
    for _, _, q, _ in local_runs(WIDTH, 4, 6102):
        target += abs(q[tile]).sum(axis=0)
        for k, m in [("masked", val), ("existing_gate", ref_gate)]:
            err[k] += abs(m.decode(m.encode(q))[tile] - q[tile]).sum(axis=0)
    result = dict(
        comparison=report,
        hidden_layers=1,
        activation="SiLU",
        channels=hidden,
        shared_trainable_parameters=sum(a.size for a in vars(weights).values()),
        hidden_per_section_per_field=total,
        sampled_hidden_per_section_per_field=active,
        structural_output_nonzeros_per_field=2 * total,
        full_output_cells=WIDTH,
        sampled_output_cells=2 * RANK,
        decoder_pruning_rollout_speedup=report["all_hidden"]["median_seconds"]
        / main_time,
        speedup_vs_full_dg=report["full_dg"]["median_seconds"] / main_time,
        max_abs_rollout_difference=max_diff,
        training_seconds=training_seconds,
        validation_seed=6102,
        validation_cases=4,
        validation_relative_L1_conserved={
            k: (v / target).tolist() for k, v in err.items()
        },
        platform=platform.platform(),
        numpy=np.__version__,
    )
    (path / "masked-comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez(
        ROOT / "runs/masked-final.npz",
        x=x,
        **{k: test[k][-1] for k in ["subnet", "full_dg", "existing_gate"]},
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
