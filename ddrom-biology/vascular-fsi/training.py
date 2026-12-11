"""Independent wall POD and local velocity POD with moving boundary lifts."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.linalg import svd
from scipy.sparse.linalg import splu

from fsi import Coupled, Local, Material, training_data


@dataclass
class Model:
    wall: np.ndarray
    fluid: Local


def wall_basis(w, dt, rank):
    """Forced wall-only responses. No network pressures or displacements are used."""
    rng = np.random.default_rng(174)
    states = []
    for j in range(20):
        mat = Material(
            rng.uniform(0.75, 2.3),
            rng.uniform(0.055, 0.11),
            rng.uniform(0, 2.5) if j % 3 == 0 else 0.0,
        )
        m, c, k, _ = w.operators(mat)
        solve = splu((m / dt + c + dt * k).tocsc()).solve
        d = np.zeros(w.length)
        v = d.copy()
        a = w.xy @ rng.uniform(-2.0, 2.0, 2)
        b = w.xy @ rng.uniform(-3.0, 3.0, 2)
        for i in range(1, 81):
            t = i * dt
            p = (1.0 - np.exp(-t * 5)) * (
                1.2 + 0.6 * np.sin(4 * t + a) + 0.25 * np.cos(6 * t + b)
            )
            v = solve(m @ v / dt - k @ d + w.weights * p)
            d = d + dt * v
            if i % 4 == 0:
                states.append(d)
    return svd(np.column_stack(states), full_matrices=False)[0][:, :rank]


def extended(kind):
    if kind == "tube":
        return [("tube", (0, 0), 0)]
    if kind == "fork":
        return [
            ("tube", (-4.5, 0), 0),
            ("fork", (0, 0), 0),
            ("tube", (0, 1.5), 1),
            ("tube", (0, -1.5), -1),
        ]
    return [("tube", (-3, 0), 0), ("bend", (0, 0), 0), ("tube", (2, 0), 0)]


def moving_runs(walls, kind, dt):
    """Collect the core component of independent short FSI assemblies."""
    layout = extended(kind)
    idx = 0 if kind == "tube" else 1
    off = sum(len(walls[k].element.mass) for k, _, _ in layout[:idx])
    end = off + len(walls[kind].element.mass)
    for j in range(6):
        mat = Material(
            [1.0, 1.7, 0.85, 1.0, 1.2, 2.0][j],
            0.065 + 0.008 * (j % 4),
            2.0 if j == 3 else 0.0,
        )
        solver = Coupled(walls, layout, [mat] * len(layout), dt)
        t = dt * np.arange(1, 121)
        amp = (0.35 + 0.095 * j) * (1 if kind == "tube" else 1.85)
        wave = (1 - np.exp(-(3 + j) * t)) * (
            1 + 0.4 * np.sin(t * (2.2 + 0.6 * j)) + 0.16 * np.cos(8 * t)
        )
        base = (0.15 + 0.24 * j) * (1 - np.exp(-4 * t)) * (1 + 0.28 * np.sin(3 * t))
        if kind == "fork":
            d = (j - 2) * 0.065 * np.cos(t * 1.5)
            drive = np.column_stack([amp * wave + base, base + d, base - d])
        else:
            drive = np.column_stack([amp * wave + base, base])
        u, _, _ = solver.run(drive, 3)
        yield u[:, off:end]


def train(walls, kind, n, dt, nu, ranks):
    wall_rank, fluid_rank, samples = ranks
    w = walls[kind]
    e = w.element
    wall = wall_basis(w, dt, wall_rank)
    snapshots = np.hstack(
        [training_data(kind, n, dt, nu)] + [u.T for u in moving_runs(walls, kind, dt)]
    )
    if not np.isfinite(snapshots).all() or np.max(abs(snapshots)) > 5:
        raise ValueError("Unstable training trajectory")
    extension = sp.hstack([w.port, sp.csr_matrix(w.W @ wall)], format="csr")
    speeds = np.linalg.lstsq((w.W @ wall), snapshots, rcond=None)[0]
    traces = np.vstack([snapshots[e.free[: e.nt]], speeds])
    fluid = Local(e, snapshots, fluid_rank, samples, boundary=(extension, traces))
    return Model(wall, fluid)
