"""Train component bases, then assemble a shared trace and one pressure per component."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.linalg import qr, svd
from scipy.sparse.linalg import splu
from vessels import Element, Full, assembly_maps, mesh


@dataclass
class TrainingRun:
    """A single local solve with its retained component and saved time levels."""

    grids: list
    layout: list
    core: int
    steps: np.ndarray
    fields: np.ndarray

    def component(self, index):
        start = sum(2 * len(g.mid) for g in self.grids[:index])
        return self.fields[:, start : start + 2 * len(self.grids[index].mid)]


def training_data(kind, n, dt, nu):
    """Concatenate just the retained component of each local solve."""
    return np.hstack(
        [run.component(run.core).T for run in training_runs(kind, n, dt, nu)]
    )


def training_runs(kind, n, dt, nu):
    """Independent traction-driven component trajectories, without network solves."""
    rng = np.random.default_rng({"tube": 13, "fork": 17, "bend": 23}[kind])
    if kind in ("fork", "bend"):
        # Straight extensions develop port profiles without a global test trajectory.
        parts = {k: Element(mesh(k, n), dt, nu) for k in [kind, "tube"]}
        if kind == "fork":
            layout = [
                ("tube", (-4.5, 0), 0),
                ("fork", (0, 0), 0),
                ("tube", (0, 1.5), 1),
                ("tube", (0, -1.5), -1),
            ]
        else:
            layout = [("tube", (-3, 0), 0), ("bend", (0, 0), 0), ("tube", (2, 0), 0)]
        local = Full(parts, layout)
        grids = [parts[name].grid for name, _, _ in layout]
        for j in range(5):
            t = dt * np.arange(1, 121)
            wave = (
                (1 - np.exp(-5 * t))
                * (0.45 + 0.22 * j)
                * (1 + 0.45 * np.sin(t * (2 + 0.65 * j)))
            )
            if kind == "fork":
                d = (j - 2) * 0.065 * np.cos(t * 1.5)
                drive = np.column_stack([wave, d, -d])
            else:
                drive = np.column_stack([wave, np.zeros_like(t)])
            u, _ = local.run(drive, 3)
            yield TrainingRun(grids, layout, 1, np.arange(3, len(t) + 1, 3), u)
    for j in range(8):
        width, bend, shear = (
            (1.0, 0.42, 0.0)
            if j < 4
            else (
                rng.uniform(0.9, 1.1),
                rng.uniform(0.30, 0.54),
                rng.uniform(-0.20, 0.20),
            )
        )
        grid = mesh(kind, n, width, bend, shear)
        trial = Element(grid, dt, nu)
        # Add smooth, nonuniform port stresses to excite transverse flow.
        for k, port in enumerate(grid.ports):
            x = (np.arange(n) + 0.5) / n
            shape = np.column_stack(
                [np.cos(np.pi * x), np.cos(2 * np.pi * x), np.sin(np.pi * x)]
            )
            perturb = shape @ rng.normal(size=(3, 2)) * 0.045
            trial.load[(2 * port[:, None] + [0, 1]).ravel(), k] += (
                perturb.ravel() * width / n
            )
        t = dt * np.arange(1, 101)
        wave = rng.uniform(0.13, 0.35) * (
            1 + 0.6 * np.sin(t * rng.uniform(2, 6) + rng.uniform(0, 6))
        )
        if kind == "fork":
            d = rng.uniform(-0.11, 0.11) * np.cos(2 * t)
            drive = np.column_stack([wave, d, -d])
        else:
            drive = np.column_stack([wave, np.zeros_like(t)])
        fields = np.stack(
            [state for i, state in enumerate(trial.isolated(drive)) if i % 3 == 0]
        )
        yield TrainingRun(
            [grid], [(kind, (0, 0), 0)], 0, np.arange(1, len(t) + 1, 3), fields
        )


class Local:
    def __init__(self, e, snapshots, rank, samples, boundary=None):
        """Optionally lift moving-wall data alongside the open-port velocities.

        For a moving wall, boundary is a pair (extension, traces) mapping
        trace coefficients to edge velocities and extracting them from snapshots.
        """
        self.dt = e.dt
        i = e.free[e.nt :]
        if boundary is None:
            t = e.free[: e.nt]
            extension = sp.csr_matrix(
                (np.ones(e.nt), (t, np.arange(e.nt))), shape=(len(e.mass), e.nt)
            )
            traces = snapshots[t]
            active = e.free
        else:
            extension, traces = boundary
            active = np.arange(len(e.mass))
        nt = extension.shape[1]
        A, D = e.A, e.D
        g = sp.csr_matrix(e.area[:, None])
        Ai = A[i][:, i]
        Di = D[:, i]
        # The final scalar allows constant divergence for unbalanced trial traces.
        saddle = sp.bmat(
            [[Ai, -Di.T, None], [Di, None, g], [None, g.T, None]], format="csc"
        )
        factor = splu(saddle)

        def response(f, div=None):
            rhs = np.zeros((saddle.shape[0], f.shape[1]))
            rhs[: len(i)] = f
            if div is not None:
                rhs[len(i) : -1] = div
            y = factor.solve(rhs)
            return y[: len(i)], y[len(i) : -1]

        lift, plift = response(
            -(A[i] @ extension).toarray(), -(D @ extension).toarray()
        )
        fluctuations = snapshots[i] - lift @ traces
        # Map training geometries into the target discrete solenoidal space.
        modes = svd(response(Ai @ fluctuations)[0], full_matrices=False)[0][:, :rank]
        # Reproject after the SVD to remove amplified constraint roundoff in small modes.
        modes = np.linalg.qr(response(Ai @ modes)[0], mode="reduced")[0]
        B = np.zeros((len(e.mass), nt + rank))
        B[:, :nt] = extension.toarray()
        B[i, :nt] = lift
        B[i, nt:] = modes
        self.B = B
        self.H = B.T @ (A @ B)
        self.G = np.asarray((D @ B).sum(axis=0))
        self.M = B.T @ (e.mass[:, None] * B)
        self.L = B.T @ e.load
        self.pressure = np.pad(plift, ((0, 0), (0, rank)))
        self.history = response(e.mass[i, None] * B[i])[1]
        # Q-DEIM approximates the convective force, including internal pressure recovery.
        forces = np.column_stack([e.convection(u)[active] for u in snapshots.T])
        U = svd(forces, full_matrices=False)[0][:, :samples]
        piv = qr(U.T, pivoting=True, mode="economic")[2][:samples]
        interp = np.linalg.solve(U[piv].T, U.T).T
        self.C = B[active].T @ interp
        self.Cp = response(interp[nt:] if boundary is None else interp[i])[1]
        ids = active[piv]
        self.eval = B.reshape(-1, 2, B.shape[1])[ids // 2].reshape(2 * samples, -1)
        # Each sampled edge sees at most two triangles. Cache their gradient sums.
        grad = e.grad.transpose(0, 2, 1) @ B.reshape(-1, 2 * B.shape[1])[e.grid.edges]
        grad = grad.reshape(len(e.area), 2, 2, -1) * e.area[:, None, None, None] / 3
        total = np.zeros((len(e.grid.mid), 2, 2, B.shape[1]))
        np.add.at(total, e.grid.edges.ravel(), np.repeat(grad, 3, axis=0))
        self.deriv = total[ids // 2, :, ids % 2].reshape(2 * samples, -1)
        self.ids = ids

    def nonlinear(self, x):
        return ((self.eval @ x) * (self.deriv @ x)).reshape(-1, 2).sum(axis=1)


class Reduced:
    def __init__(self, els, tiles, models):
        self.parts = [models[k] for k, _, _ in tiles]
        blocks, openings = assembly_maps(
            els, tiles, {k: m.B.shape[1] - els[k].nt for k, m in models.items()}
        )
        H = sum(T.T @ sp.csr_matrix(m.H) @ T for m, T in zip(self.parts, blocks))
        G = sp.vstack([sp.csr_matrix(m.G) @ T for m, T in zip(self.parts, blocks)])
        A = sp.bmat([[H, -G.T], [G, None]], format="csc")
        self.size = A.shape[0]
        self.nv = H.shape[0]
        self.solve = splu(A).solve
        self.load = np.column_stack(
            [blocks[i].T @ self.parts[i].L[:, j] for i, j in openings]
        )
        self.scatter = sp.vstack(blocks, format="csr")
        self.gather = self.scatter.T.tocsr()
        self.breaks = np.cumsum([m.B.shape[1] for m in self.parts])[:-1]

    def run(self, drives, save=1):
        rhs = np.zeros(self.size)
        x = [np.zeros(m.B.shape[1]) for m in self.parts]
        out = []
        for step, pressure in enumerate(drives, 1):
            c = [m.nonlinear(z) for m, z in zip(self.parts, x)]
            h = np.concatenate([m.M @ z - m.C @ f for m, z, f in zip(self.parts, x, c)])
            rhs[: self.nv] = self.gather @ h + self.load @ pressure
            y = self.solve(rhs)
            new = np.split(self.scatter @ y[: self.nv], self.breaks)
            if step % save == 0:
                out.append((new, x, c, y[self.nv :]))
            x = new
        # Decode in batches, including the local zero-mean pressure response to
        # the previous state and convection, plus the current pressure multiplier.
        means = np.stack([row[3] for row in out])
        fields, pressures = [], []
        for j, m in enumerate(self.parts):
            v, z, f = (np.stack([row[k][j] for row in out]) for k in range(3))
            fields.append(v @ m.B.T)
            pressures.append(
                v @ m.pressure.T + z @ m.history.T - f @ m.Cp.T + means[:, j, None]
            )
        return np.hstack(fields), np.hstack(pressures)
