"""Shared edge modes and shape-specific interior modes from 3 x 3 clusters."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls

from alveoli import (
    IDENTITY,
    TYPES,
    H,
    M,
    S,
    Sheet,
    dofs,
    edges,
    geometry,
    nominal,
    tdofs,
)


@dataclass
class Fit:
    k: int
    r: int
    models: list

    def save(self, path):
        arrays = {
            f"{name}{kind}": v
            for kind, m in enumerate(self.models)
            for name, v in zip(("basis", "ids", "weights"), m)
        }
        np.savez(path, k=self.k, r=self.r, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(
                int(z["k"]),
                int(z["r"]),
                [
                    tuple(z[f"{key}{j}"] for key in ("basis", "ids", "weights"))
                    for j in range(TYPES)
                ],
            )


def training_runs(count=30):
    rng = np.random.default_rng(731)
    for j in range(count):
        kinds = rng.permutation(np.arange(9) % TYPES)
        stiffness = np.ones(9)
        if j % 3:
            stiffness = rng.uniform(0.9, 1.2, 9)
            stiffness[rng.choice(9, 3, replace=False)] = rng.uniform(1.5, 4.2, 3)
        model = Sheet(kinds, stiffness)
        p = rng.uniform(0.016, 0.031) * (
            rng.uniform(0.5, 1, 9) if j % 2 else np.ones(9)
        )
        guess = None
        run = []
        for fraction in [0.45, 1.0]:
            guess, _, _ = model.solve(p * fraction, guess)
            run.append(model.local(guess))
        yield kinds, stiffness, p, np.stack(run)


def snapshots(count=30):
    data = [[] for _ in range(TYPES)]
    for kinds, _, _, run in training_runs(count):
        for state in run:
            for kind, v in zip(kinds, state):
                data[kind].append(v.ravel())
    return [np.array(d) for d in data]


def rule(T, g, U, budget):
    # Fit only the nonlinear force remainder. Geometry and pressure remain exact.
    D = np.einsum("tij,btj->bti", g.B, U[:, tdofs])
    nonlin = nominal(IDENTITY + D) - D @ H
    G = g.B @ T[tdofs]
    A = np.einsum("bti,tij->bjt", nonlin, G).reshape(-1, len(G))
    A = np.vstack([A, np.ones(len(G)) * 0.03])
    R = np.linalg.qr(A, mode="r")
    target = R @ g.area
    residual = target.copy()
    norms = np.linalg.norm(R, axis=0)
    ids = []
    for _ in range(budget):
        score = residual @ R / norms
        score[ids] = -np.inf
        ids.append(int(np.argmax(score)))
        w = nnls(R[:, ids], target)[0]
        residual = target - R[:, ids] @ w
    return np.array(ids)[w > 0], w[w > 0]


def train(data, k=5, r=10, budget=56):
    ids = dofs(np.arange(4) * S)
    x, y = geometry(0).X[:M].T
    lift = np.kron(
        np.column_stack([(1 - x) * (1 - y), x * (1 - y), x * y, (1 - x) * y]), np.eye(2)
    )
    U = np.vstack(data)
    W = U[:, : 2 * M] - U[:, ids] @ lift.T
    trace = np.zeros((2 * M, 8 + 4 * k))
    trace[:, :8] = lift
    for j in range(2):
        ix = dofs(edges[j::2, 1:-1])
        modes = np.linalg.svd(W[:, ix].reshape(-1, len(ix[0])), full_matrices=False)[2][
            :k
        ].T
        for h, row in enumerate(ix):
            col = 8 + (j + 2 * h) * k
            trace[row, col : col + k] = modes
    models = []
    for kind, U in enumerate(data):
        g = geometry(kind)
        E = -np.linalg.solve(g.K[2 * M :, 2 * M :], g.K[2 * M :, : 2 * M])
        T = np.zeros((g.X.size, trace.shape[1] + r))
        T[: 2 * M, :-r] = trace
        T[2 * M :, :-r] = E @ trace
        modes = np.linalg.svd(U[:, 2 * M :] - U[:, : 2 * M] @ E.T, full_matrices=False)[
            2
        ]
        T[2 * M :, -r:] = modes[:r].T
        models.append((T, *rule(T, g, U, budget)))
    return Fit(k, r, models)
