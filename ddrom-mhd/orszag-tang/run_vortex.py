"""Single-vortex MHD parameter transfer with backward-Euler POD-DDFEM."""
import argparse
import csv
from pathlib import Path

import numpy as np

from ddom_burgers.ddrom import GaussNewtonConfig
from ddom_ot import OTDDFOMModel
from vortex import initialize, pressure
from ot_pod import fit_shared_pod
from ot_rom import OTDDROMModel
from run_rom import diagnostics, full_trajectory, reduced_trajectory

TRAIN = ((0.8, 8/3), (0.9, 3.0), (1.1, 11/3), (1.2, 4.0))
TEST = (0.84, 8/3)


def run(output, *, cells=8, dt=0.01, steps=300, ranks=(12, 20, 32), change_tol=0.01):
    if steps < 1 or not np.isfinite(dt) or dt <= 0 or not ranks or min(ranks) < 1:
        raise ValueError("Expected positive dt, steps and ranks")
    model = OTDDFOMModel(cells, cells, 2, 2, vortex=True)
    config = GaussNewtonConfig(absolute_gradient_tolerance=1e-10,
                               relative_gradient_tolerance=1e-8,
                               relative_residual_change_tolerance=change_tol,
                               hessian_symmetry_tolerance=1e-12, max_iterations=20)
    training = []
    for pair in TRAIN:
        trajectory = [initialize(model, pair)]
        for _ in range(steps):
            trajectory.append(model.step(trajectory[-1], dt))
        training.append(trajectory)
    pod = fit_shared_pod(model, training, max(ranks))
    initial = initialize(model, TEST)
    truth = full_trajectory(model, initial, dt, steps)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pod.save(output / "pod.npz")
    np.savez_compressed(output / "reference.npz", time=np.arange(steps+1)*dt, train=TRAIN,
                        test=TEST, training=training, reference=truth, change_tol=change_tol)
    rows = []
    for rank in ranks:
        rom = OTDDROMModel(model, initial, pod.truncate(rank))
        states, z, records = reduced_trajectory(rom, dt, steps, config=config)
        stats = diagnostics(rom, truth, states, records, dt)
        for row, q in zip(stats, states[1:]):
            row.update(min_density=q[:, 0].min(), min_pressure=pressure(model, q).min())
            if row["min_pressure"] <= 0:
                raise ValueError(f"Nonpositive pressure at step {row['step']}")
        rows.extend(stats)
        np.savez_compressed(output / f"rank_{rank}.npz", states=states, z=z)
        print(f"rank {rank}, {rank*4}/{initial.size} DOFs, final error "
              f"{stats[-1]['relative_error']:.5%}, peak "
              f"{max(s['relative_error'] for s in stats):.5%}", flush=True)
    with (output / "diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/vortex/implicit"))
    parser.add_argument("--cells", type=int, default=8)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--ranks", type=int, nargs="+", default=[12, 20, 32])
    parser.add_argument("--change-tol", type=float, default=0.01)
    run(**vars(parser.parse_args()))
