"""Dimensionless, inextensible framed rod. Angles are azimuth, elevation, spin."""

from time import perf_counter

import numpy as np
from scipy.linalg import solveh_banded

N = 64
PATCH = 1 / 8
DS = PATCH / N
RATE = np.array([2 * np.pi, 0.0, 4 * np.pi])
MOD = np.array([1.0, 1.6, 0.72])
TILT = 0.34


def strains(x):
    phi, t, p, a, b, c = x.T
    ct, st = np.cos(t), np.sin(t)
    cp, sp = np.cos(p), np.sin(p)
    return np.column_stack((cp * ct * a + sp * b, -sp * ct * a + cp * b, c + st * a))


def material(x, k0, force):
    """Energy, gradient and exact tangent w.r.t. midpoint angles and angle rates."""
    phi, t, p, a, b, c = x.T
    ct, st = np.cos(t), np.sin(t)
    cp, sp = np.cos(p), np.sin(p)
    cf, sf = np.cos(phi), np.sin(phi)
    k = strains(x)
    stress = (k - k0) * MOD
    s, r, m = stress.T
    u = s * cp - r * sp
    v = s * sp + r * cp
    fx, fy, fz = force.T
    h = fx * cf + fy * sf
    l = fy * cf - fx * sf
    energy = 0.5 * np.sum(stress * (k - k0), 1) - h * ct - fz * st
    J = np.zeros((len(x), 3, 6))
    J[:, 0, 1] = -cp * st * a
    J[:, 1, 1] = sp * st * a
    J[:, 2, 1] = ct * a
    J[:, 0, 2] = k[:, 1]
    J[:, 1, 2] = -k[:, 0]
    J[:, 0, 3] = cp * ct
    J[:, 1, 3] = -sp * ct
    J[:, 2, 3] = st
    J[:, 0, 4] = sp
    J[:, 1, 4] = cp
    J[:, 2, 5] = 1
    g = np.einsum("nki,nk->ni", J, stress)
    g[:, 0] -= l * ct
    g[:, 1] += h * st - fz * ct
    K = (J.transpose(0, 2, 1) * MOD) @ J
    K[:, 0, 0] += h * ct
    K[:, 0, 1] = K[:, 1, 0] = l * st
    K[:, 1, 1] += (-u * ct - m * st) * a + h * ct + fz * st
    K[:, 1, 2] += v * st * a
    K[:, 1, 3] += -u * st + m * ct
    K[:, 2, 2] -= s * k[:, 0] + r * k[:, 1]
    K[:, 2, 3] -= v * ct
    K[:, 2, 4] += u
    K[:, 2, 1] = K[:, 1, 2]
    K[:, 3, 1] = K[:, 1, 3]
    K[:, 3, 2] = K[:, 2, 3]
    K[:, 4, 2] = K[:, 2, 4]
    return energy, g, K


def fields(angles):
    return np.column_stack(
        ((angles[:-1] + angles[1:]) / 2, np.diff(angles, axis=0) / DS)
    )


def reference(patches, phase=0.0, spin=0.0, tilt=TILT):
    s = np.arange(patches * N + 1) * DS
    return s[:, None] * RATE + [phase, tilt, spin]


def centerline(angles):
    a, b, _ = ((angles[1:] + angles[:-1]) / 2).T
    tangent = np.column_stack((np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)))
    return np.vstack((np.zeros(3), np.cumsum(tangent, axis=0) * DS))


def interpolation(basis):
    n = 6 + basis.shape[1]
    A = np.zeros((N + 1, 3, n))
    z = np.linspace(0, 1, N + 1)[:, None, None]
    A[:, :, :3] = (1 - z) * np.eye(3)
    A[:, :, -3:] = z * np.eye(3)
    A[1:-1, :, 3:-3] = basis.reshape(N - 1, 3, -1)
    return A


class Rod:
    def __init__(self, rest, basis=None, points=None):
        self.rest = rest
        self.np = (len(rest) - 1) // N
        self.reduced = basis is not None
        self.A = interpolation(basis) if self.reduced else None
        if self.reduced:
            self.B = np.concatenate(
                ((self.A[:-1] + self.A[1:]) / 2, np.diff(self.A, axis=0) / DS), axis=1
            )
            ids, weights = points if points is not None else (np.arange(N), np.ones(N))
            self.B = self.B[ids]
            self.indices = (np.arange(self.np)[:, None] * N + ids).ravel()
            self.w = np.tile(weights * DS, self.np)
            width = self.B.shape[-1]
            count = self.np
            self.G = np.ascontiguousarray(self.B.reshape(-1, width))
        else:
            self.B = np.block(
                [[0.5 * np.eye(3), 0.5 * np.eye(3)], [-np.eye(3) / DS, np.eye(3) / DS]]
            )
            self.indices = np.arange(len(rest) - 1)
            self.w = np.full(len(self.indices), DS)
            width, count = 6, len(rest) - 1
        self.x0 = fields(rest)[self.indices]
        self.k0 = strains(self.x0)
        # Neighboring patches share three frame angles. Only interior coefficients are private.
        self.ids = np.arange(count)[:, None] * (width - 3) + np.arange(width)
        self.nd = int(self.ids.max() + 1)
        i, j = np.tril_indices(width)
        self.ij = i, j
        self.band = (i - j) * self.nd + self.ids[:, j]
        self.width = width

    def recover(self, q):
        if not self.reduced:
            return self.rest + q.reshape(-1, 3)
        y = (q[self.ids] @ self.A.reshape(-1, self.width).T).reshape(self.np, N + 1, 3)
        return self.rest + np.vstack((y[:, :-1].reshape(-1, 3), y[-1, -1]))

    def assemble(self, q, force, torque):
        local = q[self.ids]
        x = self.x0 + (
            (local @ self.G.T).reshape(-1, 6) if self.reduced else local @ self.B.T
        )
        val, g, K = material(x, self.k0, force)
        g *= self.w[:, None]
        K *= self.w[:, None, None]
        if self.reduced:
            grad = g.reshape(self.np, -1) @ self.G
            blocks = self.G.T @ (K.reshape(self.np, -1, 6, 6) @ self.B).reshape(
                self.np, -1, self.width
            )
        else:
            grad = g @ self.B
            blocks = self.B.T @ K @ self.B
        R = np.bincount(self.ids.ravel(), grad.ravel(), minlength=self.nd)
        R[-3:] -= torque
        i, j = self.ij
        ab = np.bincount(
            self.band.ravel(), blocks[:, i, j].ravel(), minlength=self.width * self.nd
        ).reshape(self.width, -1)
        return val @ self.w - torque @ q[-3:], R, ab

    def solve(self, force, torque, q=None):
        q = np.zeros(self.nd) if q is None else q.copy()
        f = (
            np.broadcast_to(force, (len(self.x0), 3))
            if np.ndim(force) == 1
            else force[self.indices]
        )
        for it in range(45):
            energy, R, K = self.assemble(q, f, torque)
            norm = np.max(abs(R[3:]))
            if norm < 1.0e-9:
                return q, dict(
                    iterations=it, residual=float(norm), energy=float(energy)
                )
            step = solveh_banded(K[:, 3:], R[3:], lower=True, check_finite=False)
            q[3:] -= step
        raise RuntimeError(norm)


def train():
    # Remove the linear endpoint lift so that each learned mode vanishes at interfaces.
    rng = np.random.default_rng(42)
    snapshots = []
    for _ in range(32):
        rest = reference(2, *rng.uniform(-np.pi, np.pi, 2), rng.uniform(0.2, 0.55))
        m = Rod(rest)
        load = rng.uniform(-1, 1, 3)
        torque = rng.uniform(-0.32, 0.32, 3)
        q, _ = m.solve(load, torque)
        y = q.reshape(-1, 3)[np.arange(2)[:, None] * N + np.arange(N + 1)]
        z = np.linspace(0, 1, N + 1)[None, :, None]
        interior = (y - (1 - z) * y[:, :1] - z * y[:, -1:])[:, 1:-1]
        snapshots.extend(interior.reshape(2, -1))
    return np.linalg.svd(np.array(snapshots), full_matrices=False)[2].T


def run(m, load, torque, steps=12):
    q = None
    records = []
    states = []
    start = perf_counter()
    for a in np.arange(1, steps + 1) / steps:
        q, info = m.solve(a * load, a * torque, q)
        y = m.recover(q)
        states.append(centerline(y))
        records.append(info)
    return np.array(states), y, dict(seconds=perf_counter() - start, steps=records)


def quadrature(n):
    """Choose fine midpoints near Gauss nodes and match discrete polynomial moments."""
    if n < 1 or n > N:
        raise ValueError("Invalid sample count")
    x = (np.arange(N) + 0.5) * 2 / N - 1
    nodes = np.polynomial.legendre.leggauss(n)[0]
    ids = np.argmin(abs(nodes[:, None] - x), axis=1)
    V = np.polynomial.legendre.legvander(x, n - 1)
    if len(np.unique(ids)) != n:
        raise ValueError("Duplicate quadrature indices")
    w = np.linalg.solve(V[ids].T, V.sum(0))
    if np.min(w) <= 0:
        raise ValueError("Expected positive weights")
    return ids, w
