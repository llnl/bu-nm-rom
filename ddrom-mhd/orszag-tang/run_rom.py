"""Train a shared OT basis and compare transferred reduced and full trajectories."""
import argparse
import csv
from pathlib import Path

import numpy as np

from ddom_burgers.config import LinearSolverConfig, NewtonConfig
from ddom_burgers.fom.newton import solve_newton_time_step
from ddom_ot import OTDDFOMModel
from ot_pod import fit_shared_pod
from ot_rom import OTDDROMModel
from verify_ot import native_run


def initial_state(model, vortex, speed, modulation):
    """Tile the native vortex and change velocity at fixed gas pressure."""
    state = np.tile(vortex, (1, 1, model.nx // vortex.shape[-1]))
    rho, mx, my, energy = state[:4]
    kinetic = 0.5 * (mx**2 + my**2) / rho
    mx *= speed
    my *= speed
    x = (np.arange(model.nx) + 0.5) / model.nx
    my += rho * modulation * np.sin(2*np.pi*x)
    energy += 0.5 * (mx**2 + my**2) / rho - kinetic
    return model.from_fom_state(state)


def training_cases(model, vortex, dt, steps):
    """Only the two small-domain VL2 trajectories enter the SVD."""
    cases = []
    for speed in (0.9, 1.1):
        states = [initial_state(model, vortex, speed, 0.0)]
        for _ in range(steps):
            states.append(model.step(states[-1], dt))
        cases.append(states)
    return np.asarray(cases)


def full_trajectory(model, initial, dt, steps):
    """Match the ROM time discretization with a converged backward-Euler reference."""
    states = [initial]
    for n in range(1, steps + 1):
        result = solve_newton_time_step(
            model, states[-1].ravel(), t_new=n*dt, dt=dt,
            newton_config=NewtonConfig(absolute_residual_tolerance=1e-11,
                                       relative_residual_tolerance=1e-11),
            linear_solver_config=LinearSolverConfig())
        if result.status != "converged":
            raise RuntimeError(f"Full-order Newton step {n} failed: {result.failure_reason}")
        states.append(result.state.reshape(model.shape))
    return np.asarray(states)


def reduced_trajectory(rom, dt, steps, *, config=None):
    """Roll out from the reference without using full-order snapshots to restart."""
    z = np.zeros(rom.reduced_layout.size)
    states = [rom.decode_global(z).reshape(rom.fom.shape)]
    coordinates = [z]
    records = []
    for n in range(1, steps + 1):
        result, state = rom.step(coordinates[-1], dt, t_new=n*dt, config=config)
        states.append(state)
        coordinates.append(result.state)
        records.append(result.records)
    return np.asarray(states), np.asarray(coordinates), records


def diagnostics(rom, reference, predicted, records, dt):
    rows = []
    for n, iterations in enumerate(records, start=1):
        q = predicted[n]
        diff = np.linalg.norm(q - reference[n])
        drift = (q - predicted[0]).mean(axis=(0, 2, 3))
        last = iterations[-1] if iterations else None
        rows.append(dict(
            rank=rom.pod.rank, dofs=rom.reduced_layout.size, step=n, time=n*dt,
            relative_error=diff / np.linalg.norm(reference[n]),
            change_error=diff / np.linalg.norm(reference[n] - reference[0]),
            max_div_b=abs(rom.fom.div_b(q)).max(),
            density_drift=drift[0], mx_drift=drift[1], my_drift=drift[2], energy_drift=drift[3],
            iterations=len(iterations), stop=last.convergence_reason if last else "initial",
            residual_norm=np.linalg.norm(rom.fom.backward_euler_residual(q, predicted[n-1], dt)),
            relative_gradient=last.gradient_rel if last else 0.0))
    return rows


def run(ranks=(6, 12, 24), *, steps=12, dt=0.002, representation="curl", output=None,
        tile_size=4, warmup=0.0):
    if not ranks or min(ranks) < 1 or steps < 1 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Require positive ranks, positive steps and positive finite dt")
    if not np.isfinite(warmup) or warmup < 0:
        raise ValueError("Warmup time must be finite and nonnegative")
    n = 3 * tile_size
    train = OTDDFOMModel(n, n, 3, 3)
    target = OTDDFOMModel(2*n, n, 6, 3, lx=2.0)
    first, last, _ = native_run(train, warmup or dt)
    vortex = last if warmup else first
    snapshots = training_cases(train, vortex, dt, steps)
    pod = fit_shared_pod(train, snapshots, max(ranks), representation=representation)

    # The additional long wave on the double-width domain breaks repetition.
    initial = initial_state(target, vortex, 1.0, 0.05)
    reference = full_trajectory(target, initial, dt, steps)
    output = Path(output) if output is not None else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        pod.save(output / "pod.npz")
        np.savez_compressed(output / "reference.npz", time=np.arange(steps+1)*dt, warmup=warmup,
                            training=snapshots, reference=reference)
    rows = []
    print(f"{representation} POD, 9 training tiles -> 18 test tiles, {initial.size} full DOFs")
    print("rank   DOFs   final rel L2   change rel L2   max |div B|   GN steps")
    for rank in ranks:
        rom = OTDDROMModel(target, initial, pod.truncate(rank))
        states, z, records = reduced_trajectory(rom, dt, steps)
        stats = diagnostics(rom, reference, states, records, dt)
        rows.extend(stats)
        end = stats[-1]
        print(f"{rank:4d} {end['dofs']:6d} {end['relative_error']:14.6e}"
              f" {end['change_error']:15.6e} {max(d['max_div_b'] for d in stats):13.3e}"
              f" {sum(map(len, records)):9d}")
        if output is not None:
            np.savez_compressed(output / f"rank_{rank}.npz", states=states, z=z)
    if output is not None:
        with (output / "diagnostics.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=int, nargs="+", default=[6, 12, 24])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--tile-size", type=int, default=4, help="cells per tile along each axis")
    parser.add_argument("--warmup", type=float, default=0.0,
                        help="native evolution time before modifying the initial velocities")
    parser.add_argument("--representation", choices=["curl", "state"], default="curl")
    parser.add_argument("--output", type=Path, help="directory for basis, states and diagnostics")
    run(**vars(parser.parse_args()))
