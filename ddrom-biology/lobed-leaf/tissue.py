"""Conforming displacement DD-FEM on an idealized pressurized cellular sheet."""

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

s, layers = 6, 3
m = 4 * s
aspect = 1.6
lam = 3.0  # shear modulus = 1
t = np.arange(s) / s
edge = np.array([[*t], [1] * s, [*(1 - t)], [0] * s])
outer = np.stack((edge, np.roll(edge, 1, axis=0)), axis=-1).reshape(-1, 2)
z = outer - 0.5
hole = 0.5 + 0.412 * z / np.sum(z**4, axis=1)[:, None] ** 0.25
X = np.linspace(outer, hole, layers + 1).reshape(-1, 2) * [aspect, 1]
tri = []
for l in range(layers):
    for i in range(m):
        a, b = l * m + i, l * m + (i + 1) % m
        tri.extend([[a, b, b + m], [a, b + m, a + m]])
tri = np.array(tri)
DX = X[tri[:, 1:]] - X[tri[:, :1]]
area = np.linalg.det(DX) / 2
assert area.min() > 0
grad = np.linalg.inv(DX) @ np.array([[-1, 1, 0], [-1, 0, 1]])
B = np.einsum("tjk,il->tijkl", grad, np.eye(2)).reshape(len(tri), 4, 6)
C = np.eye(4)[::-1] * [1, -1, -1, 1]
I = np.eye(2).ravel()


def dofs(ids):
    return (2 * ids[..., None] + np.arange(2)).reshape(*ids.shape[:-1], -1)


# Signed area of a chamber is x^T Q x / 2.
Q = np.zeros((X.size, X.size))
for i in range(m):
    a, b = 2 * (layers * m + i), 2 * (layers * m + (i + 1) % m)
    Q[a, b + 1] = Q[b + 1, a] = 0.5
    Q[a + 1, b] = Q[b, a + 1] = -0.5
rim = np.arange(len(X) - m, len(X))
edges = np.array(
    [
        np.arange(s + 1),
        np.arange(s, 2 * s + 1),
        np.arange(3 * s, 2 * s - 1, -1),
        np.arange(4 * s, 3 * s - 1, -1) % m,
    ]
)
x, y = (X / [aspect, 1]).T
lift = np.kron(
    np.stack([(1 - x) * (1 - y), x * (1 - y), x * y, (1 - x) * y], 1), np.eye(2)
)
corners = dofs(np.arange(4) * s)


def pod(A, k):
    return np.linalg.svd(A, full_matrices=False)[2][:k].T


def train_basis(samples, k, r):
    U = np.vstack(samples).reshape(-1, X.size)
    # Include rigid rotations of the deformed training cells (objectivity).
    Y = U.reshape(-1, len(X), 2) + X
    U = np.vstack(
        [U]
        + [
            (
                Y @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) - X
            ).reshape(U.shape)
            for a in (-0.22, 0.22)
        ]
    )
    W = U - U[:, corners] @ lift.T
    T = np.zeros((X.size, 8 + 4 * k + r))
    T[:, :8] = lift
    for j in range(2):
        ind = dofs(edges[j::2, 1:-1])
        modes = pod(W[:, ind].reshape(-1, ind.shape[1]), k)
        for h, ids in enumerate(ind):
            a = 8 + (j + 2 * h) * k
            T[ids, a : a + k] = modes
    # Linear elastic interior extension, then POD on remaining fluctuations.
    H0 = np.eye(4) - C + (lam + 1) * np.outer(I, I)
    K = np.zeros_like(Q)
    for ids, L, w in zip(dofs(tri), B, area):
        K[np.ix_(ids, ids)] += w * (L.T @ H0 @ L)
    E = -np.linalg.solve(K[2 * m :, 2 * m :], K[2 * m :, : 2 * m])
    T[2 * m :, :-r] = E @ T[: 2 * m, :-r]
    T[2 * m :, -r:] = pod(U[:, 2 * m :] - U[:, : 2 * m] @ E.T, r)
    return T


class Model:
    def __init__(self, n, T=None, k=0, mask=None):
        self.n = n
        self.T = T
        self.nc = n * n
        ix, iy = np.indices((n, n))[::-1].reshape(2, -1, 1)
        if mask is not None:
            ix, iy = ix[mask.ravel()], iy[mask.ravel()]
            self.nc = len(ix)
        self.centers = np.hstack([ix, iy])
        if T is None:
            w = n * s + 1
            a, b = np.rint(outer.T * s).astype(int)
            idx = (iy * s + b) * w + ix * s + a
            ids = np.hstack(
                [idx, w * w + np.arange(self.nc * m * layers).reshape(self.nc, -1)]
            )
            self.ids = dofs(ids)
            self.fixed = dofs(np.arange(w) * w)
            self.conn = self.ids[:, dofs(tri)]
            self.press = self.ids[:, -2 * m :]
            G = B
            self.H = Q[-2 * m :, -2 * m :]
            self.g = (Q @ X.ravel())[-2 * m :]
        else:
            w = n + 1
            v = iy * w + ix
            c = dofs(v + np.array([0, 1, w + 1, w]))
            e = np.hstack(
                [
                    iy * n + ix,
                    iy * w + ix + 1 + n * w,
                    (iy + 1) * n + ix,
                    iy * w + ix + n * w,
                ]
            )
            ed = (2 * w * w + e[:, :, None] * k + np.arange(k)).reshape(self.nc, -1)
            r = T.shape[1] - 8 - 4 * k
            self.ids = np.hstack(
                [
                    c,
                    ed,
                    2 * w * w
                    + 2 * n * w * k
                    + np.arange(self.nc * r).reshape(self.nc, -1),
                ]
            )
            self.fixed = np.r_[
                dofs(np.arange(w) * w),
                (
                    2 * w * w + (n * w + np.arange(n) * w)[:, None] * k + np.arange(k)
                ).ravel(),
            ]
            self.conn = self.press = self.ids
            self.b = 8 + 4 * k
            self.boundary = self.ids[:, : self.b]
            self.internal = self.ids[:, self.b :]
            self.interface = np.setdiff1d(np.unique(self.boundary), self.fixed)
            self.sparsity = pattern(self.boundary)
            G = B @ T[dofs(tri)]
            self.H = T.T @ Q @ T
            self.g = T.T @ Q @ X.ravel()
        self.nd = int(self.ids.max() + 1)
        self.free = np.setdiff1d(np.unique(self.ids), self.fixed)
        self.G = G
        self.weights = area
        self.K0 = (G.transpose(0, 2, 1) @ G) * area[:, None, None]
        self.Kd = (G.transpose(0, 2, 1) @ C @ G) * area[:, None, None]
        if T is not None:
            self.K0 = self.K0.sum(0)
            self.Kd = self.Kd.reshape(len(tri), -1)
        self.rows, self.cols = pattern(self.conn)
        if T is None:
            self.pi, self.pj = np.nonzero(self.H)
            self.rows = np.r_[self.rows, self.press[:, self.pi].ravel()]
            self.cols = np.r_[self.cols, self.press[:, self.pj].ravel()]

    def local(self, u):
        a = u[self.ids]
        return (a if self.T is None else a @ self.T.T).reshape(self.nc, -1, 2)

    def assemble(self, u, p, condense=False):
        G = self.G
        area = self.weights
        if self.T is None:
            F = I + np.einsum("ctj,tij->cti", u[self.conn], G)
        else:
            F = I + (u[self.ids] @ G.reshape(-1, G.shape[2]).T).reshape(self.nc, -1, 4)
        D = F[:, :, ::-1] * [1, -1, -1, 1]
        J = F[:, :, 0] * F[:, :, 3] - F[:, :, 1] * F[:, :, 2]
        if J.min() <= 0:
            raise ValueError("Inverted element")
        a = (lam * np.log(J) - 1) / J
        h = (lam / J - a) / J
        P = (F + a[..., None] * D) * area[None, :, None]
        V = np.einsum("cti,tij->ctj", D, G)
        fp = -p[:, None] * (self.g + u[self.press] @ self.H)
        if self.T is None:
            f = np.einsum("cti,tij->ctj", P, G)
            K = self.K0 + a[:, :, None, None] * self.Kd
            K += ((h * area)[..., None] * V)[:, :, :, None] * V[:, :, None, :]
            values = np.r_[K.ravel(), (-p[:, None] * self.H[self.pi, self.pj]).ravel()]
        else:
            f = P.reshape(self.nc, -1) @ G.reshape(-1, G.shape[2])
            K = self.K0 + (a @ self.Kd).reshape(self.nc, *self.K0.shape)
            K += V.transpose(0, 2, 1) @ ((h * area)[..., None] * V)
            K -= p[:, None, None] * self.H
            if condense:
                # Eliminate the cell-private Newton increments exactly.
                b = self.b
                f += fp
                R = np.bincount(self.ids.ravel(), f.ravel(), minlength=self.nd)
                rhs = np.concatenate((K[:, b:, :b], f[:, b:, None]), axis=2)
                E = np.linalg.solve(K[:, b:, b:], rhs)
                S = K[:, :b, :b] - K[:, :b, b:] @ E[:, :, :b]
                g = f[:, :b] - (K[:, :b, b:] @ E[:, :, b:])[:, :, 0]
                A = coo_matrix(
                    (S.ravel(), self.sparsity), shape=(self.interface[-1] + 1,) * 2
                ).tocsc()
                return R, A, J.min(), E, np.bincount(self.boundary.ravel(), g.ravel())
            values = K.ravel()
        R = np.bincount(self.conn.ravel(), f.ravel(), minlength=self.nd)
        R += np.bincount(self.press.ravel(), fp.ravel(), minlength=self.nd)
        A = coo_matrix(
            (values, (self.rows, self.cols)), shape=(self.nd, self.nd)
        ).tocsc()
        return R, A, J.min()

    def solve(self, p, u=None):
        u = np.zeros(self.nd) if u is None else u.copy()
        for it in range(20):
            if self.T is None:
                R, A, j = self.assemble(u, p)
                idx = self.free
                g = R
            else:
                R, A, j, E, g = self.assemble(u, p, condense=True)
                idx = self.interface
            norm = float(abs(R[self.free]).max())
            if norm < 1.0e-9:
                return u, dict(iterations=it, residual=norm, min_det=float(j))
            K = A[idx, :][:, idx]
            du = np.zeros_like(u)
            du[idx] = splu(K, permc_spec="COLAMD").solve(g[idx])
            if self.T is not None:
                du[self.internal] = (
                    E[:, :, -1]
                    - (E[:, :, :-1] @ du[self.boundary][:, :, None])[:, :, 0]
                )
            u -= du
        raise RuntimeError(norm)


def pattern(conn):
    a = conn.astype(np.int32).reshape(-1, conn.shape[-1])
    return np.repeat(a, a.shape[1], axis=1).ravel(), np.tile(a, (1, a.shape[1])).ravel()


def training():
    rng = np.random.default_rng(12)
    model = Model(3)
    data = []
    for j in range(28):
        p = np.full(9, 0.005 + j * 0.02) if j < 5 else rng.uniform(0.002, 0.095, 9)
        u, _ = model.solve(p * 0.5)
        u, _ = model.solve(p, u)
        data.append(model.local(u))
    return data


def error(U, V):
    # Exact integration of the squared piecewise linear displacement.
    def l2(A):
        q = A[:, tri]
        return np.sqrt(
            np.sum(area * ((q * q).sum((2, 3)) + (q.sum(2) ** 2).sum(2))) / 12
        )

    return float(l2(U - V) / l2(U))


def areas(U):
    q = (X + U)[:, rim]
    return 0.5 * np.sum(
        q[:, :, 0] * np.roll(q[:, :, 1], -1, 1)
        - q[:, :, 1] * np.roll(q[:, :, 0], -1, 1),
        axis=1,
    )


def run(n, k, r, steps):
    if n < 2:
        raise ValueError("The pressure gradient requires at least two rows (n >= 2)")
    start = perf_counter()
    samples = training()
    T = train_basis(samples, k, r)
    offline = perf_counter() - start
    print("training", offline, flush=True)
    models = [Model(n), Model(n, T, k)]
    p = 0.005 + 0.085 * models[0].centers[:, 1] / (n - 1)
    hist = []
    stats = []
    for model in models:
        u = None
        runs = []
        seq = []
        for a in np.arange(1, steps + 1) / steps:
            start = perf_counter()
            u, info = model.solve(p * a, u)
            seq.append(model.local(u))
            info["seconds"] = perf_counter() - start
            print(len(model.free), a, info, flush=True)
            runs.append(info)
        hist.append(seq)
        stats.append(
            dict(
                free_dofs=len(model.free),
                seconds=sum(i["seconds"] for i in runs),
                steps=runs,
            )
        )
    err = [error(A, B) for A, B in zip(*hist)]
    U, V = hist[0][-1], hist[1][-1]
    delta = areas(U) - areas(U * 0)
    tip = (n - 1) * n + n - 1
    results = dict(
        interface_dofs=len(models[1].interface),
        cells_per_side=n,
        triangles=len(tri) * n * n,
        edge_modes=k,
        interior_modes=r,
        training_seconds=offline,
        full=stats[0],
        reduced=stats[1],
        speedup=stats[0]["seconds"] / stats[1]["seconds"],
        relative_L2=err,
        chamber_area_change_error=float(
            np.linalg.norm(areas(U) - areas(V)) / np.linalg.norm(delta)
        ),
        top_right_displacement=[a[tip, 2 * s].tolist() for a in [U, V]],
        machine=platform.machine(),
    )
    print(
        "speedup",
        results["speedup"],
        "errors",
        err,
        "area",
        results["chamber_area_change_error"],
        "tip",
        results["top_right_displacement"],
    )
    Path("results.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savez(
        "fields.npz",
        full=hist[0],
        reduced=hist[1],
        centers=models[0].centers * [aspect, 1],
        pressure=p,
        training=samples[4],
        T=T,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name, val in [("n", 30), ("k", 5), ("r", 24), ("steps", 5)]:
        parser.add_argument("--" + name, type=int, default=val)
    run(**vars(parser.parse_args()))
