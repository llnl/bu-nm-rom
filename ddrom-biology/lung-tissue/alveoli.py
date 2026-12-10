"""Quasi-static inflation of a synthetic 2D sheet of connected elastic walls."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

S, LAYERS = 12, 5
M = 4 * S
LAM = 3.0
RIM = np.arange(M * LAYERS, M * (LAYERS + 1))
NODES = len(RIM) * (LAYERS + 1)
TYPES = 3
t = np.arange(S) / S
outer = np.vstack(
    [np.c_[t, t * 0], np.c_[1 + t * 0, t], np.c_[1 - t, 1 + t * 0], np.c_[t * 0, 1 - t]]
)
edges = np.array(
    [
        np.arange(S + 1),
        np.arange(S, 2 * S + 1),
        np.arange(3 * S, 2 * S - 1, -1),
        np.arange(4 * S, 3 * S - 1, -1) % M,
    ]
)
a = np.arange(M * LAYERS)
b = a - a % M + (a + 1) % M
tri = np.vstack([np.c_[a, b, b + M], np.c_[a, b + M, a + M]])
IDENTITY = np.eye(2).ravel()
H = (
    np.eye(4)
    - np.eye(4)[::-1] * [1, -1, -1, 1]
    + (1 + LAM) * np.outer(IDENTITY, IDENTITY)
)


def dofs(ids):
    return (2 * ids[..., None] + np.arange(2)).reshape(*ids.shape[:-1], -1)


tdofs = dofs(tri)
# Area of the cavity is x.T Q x / 2 for the counterclockwise rim coordinates.
Q = np.zeros((2 * M, 2 * M))
a = 2 * np.arange(M)
b = np.roll(a, -1)
Q[a, b + 1] = Q[b + 1, a] = 0.5
Q[a + 1, b] = Q[b, a + 1] = -0.5


@dataclass
class Geometry:
    X: np.ndarray
    area: np.ndarray
    B: np.ndarray
    K: np.ndarray
    weights: np.ndarray


@lru_cache
def geometry(kind):
    """Three lobulated cavities with different radii, orientation and wall thickness."""
    v = outer - 0.5
    angle = np.arctan2(v[:, 1], v[:, 0])
    phase = kind * 2 * np.pi / 3
    radius = [0.399, 0.420, 0.409][kind] * (
        1 + 0.054 * np.sin(3 * angle + phase) + 0.035 * np.cos(5 * angle - phase)
    )
    inner = 0.5 + v * radius[:, None] / np.sum(v**4, axis=1)[:, None] ** 0.25
    X = np.linspace(outer, inner, LAYERS + 1).reshape(-1, 2)
    dx = X[tri[:, 1:]] - X[tri[:, :1]]
    area = np.linalg.det(dx) / 2
    assert np.all(area > 0)
    grad = np.linalg.inv(dx) @ np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0]])
    B = np.einsum("tjk,il->tijkl", grad, np.eye(2)).reshape(-1, 4, 6)
    K = np.zeros((X.size, X.size))
    local = area[:, None, None] * (B.transpose(0, 2, 1) @ H @ B)
    np.add.at(K, (tdofs[:, :, None], tdofs[:, None, :]), local)
    weights = np.bincount(tri.ravel(), weights=np.repeat(area / 3, 3))
    return Geometry(X, area, B, K, weights)


def nominal(F):
    """First Piola stress at unit shear modulus for a compressible neo-Hookean solid."""
    a, b, c, d = np.moveaxis(F, -1, 0)
    J = a * d - b * c
    if not np.all(J > 0):
        raise ValueError("Inverted wall element")
    h = (LAM * np.log(J) - 1) / J
    return np.stack((a + h * d, b - h * c, c - h * b, d + h * a), axis=-1)


def assemble(ids, local, size):
    shape = (*ids.shape, ids.shape[-1])
    rows = np.broadcast_to(ids[..., None], shape)
    cols = np.broadcast_to(ids[..., None, :], shape)
    return coo_matrix(
        (local.ravel(), (rows.ravel(), cols.ravel())), shape=(size, size)
    ).tocsc()


def groups(kinds):
    for kind in np.unique(kinds):
        yield int(kind), np.flatnonzero(kinds == kind)


def connectivity(n, k=None, r=None):
    x, y = np.indices((n, n))[::-1].reshape(2, -1, 1)
    if k is None:
        w = n * S + 1
        a, b = np.rint(outer.T * S).astype(int)
        boundary = (y * S + b) * w + x * S + a
        _, idx = np.unique(boundary, return_inverse=True)
        boundary = idx.reshape(n * n, M)
        inside = boundary.max() + 1 + np.arange(n * n * M * LAYERS).reshape(n * n, -1)
        return dofs(np.hstack([boundary, inside]))
    w = n + 1
    c = dofs(y * w + x + np.array([0, 1, w + 1, w]))
    sides = np.hstack(
        [y * n + x, n * w + y * w + x + 1, (y + 1) * n + x, n * w + y * w + x]
    )
    side_ids = (2 * w * w + sides[:, :, None] * k + np.arange(k)).reshape(n * n, -1)
    inside = 2 * w * w + 2 * n * w * k + np.arange(n * n * r).reshape(n * n, r)
    return np.hstack([c, side_ids, inside])


class Sheet:
    """Free outer edges with the three planar rigid-body freedoms removed."""

    def __init__(self, kinds, stiffness, fit=None, sampled=True):
        self.kinds = np.asarray(kinds).ravel()
        self.n = n = int(np.sqrt(len(self.kinds)))
        self.mu = np.asarray(stiffness).ravel()
        if n * n != len(self.kinds) or len(self.mu) != n * n or np.any(self.mu <= 0):
            raise ValueError("Expected a square array of cells with positive stiffness")
        self.fit = fit
        self.parts = list(groups(self.kinds))
        self.ids = connectivity(n) if fit is None else connectivity(n, fit.k, fit.r)
        self.nd = int(self.ids.max()) + 1
        self.fixed = np.r_[
            self.ids[0, :2], self.ids[n - 1, 2 * S + 1 if fit is None else 3]
        ]
        self.cache = {}
        if fit is None:
            conn = self.ids[:, tdofs]
            self.conn = conn.ravel()
            stiffness = []
            for kind in range(TYPES):
                g = geometry(kind)
                stiffness.append(
                    g.area[:, None, None] * (g.B.transpose(0, 2, 1) @ H @ g.B)
                )
            K = assemble(
                conn,
                self.mu[:, None, None, None] * np.array(stiffness)[self.kinds],
                self.nd,
            )
        else:
            self.trace = nb = 8 + 4 * fit.k
            self.boundary = self.ids[:, :nb]
            self.inner = self.ids[:, nb:]
            self.ntrace = int(self.boundary.max()) + 1
            K = 0
            for kind, ix in self.parts:
                g = geometry(kind)
                T, points, weights = fit.models[kind]
                if not sampled:
                    points, weights = np.arange(len(tri)), g.area
                stiffness = T.T @ g.K @ T
                inv = np.linalg.inv(stiffness[nb:, nb:])
                E = inv @ stiffness[nb:, :nb]
                schur = stiffness[:nb, :nb] - stiffness[:nb, nb:] @ E
                K = K + assemble(
                    self.boundary[ix], self.mu[ix, None, None] * schur, self.ntrace
                )
                G = (g.B[points] @ T[tdofs[points]]).reshape(-1, T.shape[1])
                rim = T[-2 * M :]
                self.cache[kind] = (
                    G,
                    weights,
                    stiffness,
                    inv,
                    E,
                    rim.T @ Q @ rim,
                    rim.T @ Q @ g.X[RIM].ravel(),
                )
        self.free = np.setdiff1d(np.arange(K.shape[0]), self.fixed)
        self.factor = splu(
            K[self.free][:, self.free],
            permc_spec="COLAMD",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )

    def local(self, u):
        z = u[self.ids]
        if self.fit is None:
            return z.reshape(-1, NODES, 2)
        fields = np.empty((len(z), 2 * NODES))
        for kind, ix in self.parts:
            fields[ix] = z[ix] @ self.fit.models[kind][0].T
        return fields.reshape(-1, NODES, 2)

    def residual(self, u, pressure):
        z = u[self.ids]
        if self.fit is None:
            f = np.empty((len(z), len(tri), 6))
            loads = np.empty((len(z), 2 * M))
            for kind, ix in self.parts:
                g = geometry(kind)
                v = z[ix]
                F = IDENTITY + np.einsum("tij,btj->bti", g.B, v[:, tdofs])
                P = nominal(F) * g.area[None, :, None]
                f[ix] = self.mu[ix, None, None] * np.einsum("tij,bti->btj", g.B, P)
                loads[ix] = (v[:, -2 * M :] + g.X[RIM].ravel()) @ Q
            R = np.bincount(self.conn, f.ravel(), minlength=self.nd)
            R[self.ids[:, -2 * M :]] -= pressure[:, None] * loads
        else:
            f = np.empty_like(z)
            for kind, ix in self.parts:
                G, w, K, _, _, A, b = self.cache[kind]
                v = z[ix]
                d = (v @ G.T).reshape(len(ix), -1, 4)
                # Integrate the reference tangent and pressure exactly; sample only the remainder.
                P = (nominal(IDENTITY + d) - d @ H) * w[None, :, None]
                f[ix] = self.mu[ix, None] * (
                    v @ K + P.reshape(len(ix), -1) @ G
                ) - pressure[ix, None] * (b + v @ A)
            R = np.bincount(self.ids.ravel(), f.ravel(), minlength=self.nd)
        R[self.fixed] = 0
        return R

    def correction(self, R):
        du = np.zeros_like(R)
        if self.fit is None:
            du[self.free] = self.factor.solve(R[self.free])
        else:
            rhs = R[: self.ntrace].copy()
            for kind, ix in self.parts:
                E = self.cache[kind][4]
                np.add.at(rhs, self.boundary[ix], -(R[self.inner[ix]] @ E))
            du[self.free] = self.factor.solve(rhs[self.free])
            for kind, ix in self.parts:
                inv, E = self.cache[kind][3:5]
                du[self.inner[ix]] = (R[self.inner[ix]] @ inv) / self.mu[ix, None] - du[
                    self.boundary[ix]
                ] @ E.T
        return du

    def solve(self, pressure, guess=None, tol=1e-9):
        pressure = np.broadcast_to(pressure, self.mu.shape)
        u = np.zeros(self.nd) if guess is None else guess.copy()
        history = []
        for it in range(70):
            R = self.residual(u, pressure)
            norm = np.max(abs(R))
            if norm < tol:
                return u, it, float(norm)
            d = self.correction(R)
            trial = u - d
            if history:
                D = np.stack([s - d for s, _ in history])
                gram = D @ D.T
                c = np.linalg.solve(
                    gram + 1.0e-12 * np.trace(gram) * np.eye(len(D)), -D @ d
                )
                trial = trial + c @ np.stack([v - trial for _, v in history])
            history = (history + [(d, u - d)])[-4:]
            u = trial
        raise RuntimeError(f"Equilibrium iteration stalled at {norm:g}")
