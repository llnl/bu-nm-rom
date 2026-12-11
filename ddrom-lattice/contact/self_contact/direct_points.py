"""Reduced quadrature on struts with native plate degrees of freedom."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from scipy import sparse as sp
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse.linalg import splu
from accelerated import Condense, ModifiedNewton
from solid import Solid, arch, dofs, MU, LAM
from solve import reduced, run


@lru_cache(None)
def kernels():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "points.so"
        flags = ["-framework", "Accelerate"] if sys.platform == "darwin" else []
        subprocess.run(
            [
                "cc",
                "-std=c99",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("pointwise.c")),
                "-lm",
                *flags,
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = ct.CDLL(str(so))
    i, p, f = ct.c_int, ct.c_void_p, ct.c_double
    lib.response.argtypes = [i, i, p, p, f, f, p, p]
    lib.response.restype = f
    lib.action.argtypes = [i, i, p, p, p, f, f, p]
    lib.action.restype = None
    if hasattr(lib, "product"):
        lib.product.argtypes = [i, i, i, p, p, p]
        lib.product.restype = None
    return lib


def multiply(a, b, out):
    lib = kernels()
    if hasattr(lib, "product"):
        assert all(x.flags.c_contiguous and x.dtype == np.float64 for x in (a, b, out))
        assert a.shape[1] == b.shape[0] and out.shape == (a.shape[0], b.shape[1])
        lib.product(
            *out.shape, a.shape[1], a.ctypes.data, b.ctypes.data, out.ctypes.data
        )
    else:
        np.matmul(a, b, out=out)


class PairFactor(Condense):
    """Build the plate Schur complement directly from dense local tangents."""

    def __init__(self, model, K, D):
        plate, blocks = K
        self.p, self.n, self.nc = model.p, model.n, D.shape[0]
        r, h = model.rank, model.h
        self.blocks = []
        dense = D.toarray()
        updates = []
        for i, idx in enumerate(model.interfaces):
            u = slice(self.p + 2 * i * r, self.p + (2 * i + 2) * r)
            act = np.flatnonzero(np.any(dense[:, u], axis=1))
            size = 2 * r + len(act)
            L = np.zeros((size, size))
            Y = np.zeros((size, 2 * h))
            Z = np.zeros((2 * h, 2 * h))
            for j, B in enumerate(blocks[2 * i : 2 * i + 2]):
                a, b = slice(j * r, (j + 1) * r), slice(j * h, (j + 1) * h)
                L[a, a], Y[a, b], Z[b, b] = B[h:, h:], B[h:, :h], B[:h, :h]
            L[2 * r :, : 2 * r] = -dense[act, u]
            L[: 2 * r, 2 * r :] = L[2 * r :, : 2 * r].T
            Y[2 * r :] = -dense[act][:, idx]
            fac = lu_factor(L, check_finite=False)
            X = lu_solve(fac, Y, check_finite=False)
            updates.append(Z - Y.T @ X)
            self.blocks.append((u, act, idx, fac, Y, X))
        if sum(len(a) for _, a, *_ in self.blocks) != self.nc:
            raise ValueError("contact constraints must be pair-local")
        delta = sp.coo_matrix((np.ravel(updates), model.scatter), shape=plate.shape)
        self.factor = splu((plate + delta).tocsc(), permc_spec="MMD_AT_PLUS_A")


class Direct:
    # Coordinates ordered [plate, strut modes, prescribed ends].
    projected_contact = True

    def factor_tangent(self, K, D):
        return PairFactor(self, K, D)

    def __init__(self, g, z, w):
        self.lib = kernels()
        self.trial = reduced(g, z)
        self.lifted = g.lifted
        self.n = n = self.trial.shape[1]
        self.p = p = 3 * len(g.plate)
        self.rank = r = z["basis"].shape[1]
        self.m, self.nplate = g.m, g.nplate
        self.slab = Solid(g.x[g.plate], g.e[: g.nplate])
        self.nd = n + len(g.fixed)
        self.fixed = np.arange(n, self.nd)
        self.top = n // 3 + len(g.bot) + np.arange(len(g.top))
        self.bot = n // 3 + np.arange(len(g.bot))
        assert n % 3 == 0 and np.array_equal(dofs(np.r_[g.bot, g.top]), g.fixed)
        self.drive = np.r_[np.zeros(n), g.drive[g.fixed]]
        self.T = sp.eye(self.nd, n, format="csr")
        self.gap0 = g.gap0
        self.C = sp.hstack(
            (g.C @ self.trial, (g.C @ g.reactions)[:, g.fixed]), format="csr"
        )
        x, e, _ = arch(g.m)
        b = Solid(x, e)
        if (
            w.shape != (b.w.size,)
            or not np.all(np.isfinite(w))
            or w.min() < 0
            or not w.any()
        ):
            raise ValueError("invalid strut quadrature")
        idx = np.flatnonzero(w)
        self.w = np.ascontiguousarray(w[idx] * b.w.ravel()[idx], dtype=float)
        edge = dofs(g.ends)
        k = len(edge) + r
        self.h = h = len(edge) // 2
        V = np.zeros((b.nd, k))
        V[edge, : len(edge)] = np.eye(len(edge))
        V[dofs(g.inner)] = np.column_stack((z["lift"], z["basis"]))
        gradients = np.einsum(
            "qair,qaj->qijr", V.reshape(-1, 3, k)[e[idx // 8]], b.G[idx // 8, idx % 8]
        )
        self.G = np.ascontiguousarray(gradients.reshape(-1, k))
        self.GT = self.G.T.copy()
        mapping = np.full(g.nd, -1, int)
        mapping[dofs(g.plate)] = np.arange(p)
        mapping[g.fixed] = self.fixed
        ids, signs = [], []
        self.maps = {}
        self.free = []
        for i, (nodes, sign) in enumerate(g.parts):
            a = np.r_[mapping[dofs(nodes[g.ends])], p + i * r + np.arange(r)]
            assert a.min() >= 0 and (a < n).sum() == h + r
            ids.append(a)
            signs.append(np.r_[np.tile([sign, 1, 1], len(edge) // 3), np.ones(r)])
            key = tuple(np.flatnonzero(a < n))
            if key not in self.maps:
                D = np.ascontiguousarray(self.G[:, key])
                self.maps[key] = D, D.T.copy()
            self.free.append(self.maps[key])
        self.ids, self.signs = np.array(ids), np.array(signs)
        self.interfaces = self.ids[self.ids < p].reshape(-1, 2 * h)
        self.scatter = (
            np.repeat(self.interfaces, 2 * h, axis=1).ravel(),
            np.tile(self.interfaces, (1, 2 * h)).ravel(),
        )
        self.sign = self.signs[self.ids < n].reshape(len(ids), -1)
        self.values = np.empty((len(self.G), len(ids)))
        self.inv = np.empty((len(ids), len(idx), 10))
        self.Y = np.empty((len(self.G), h + r))
        self.force = np.empty((k, len(ids)))

    def recover(self, states):
        """Recover saved displacements for the proportional loading path only."""
        j = np.argmax(abs(self.drive))
        strain = states[:, j] / self.drive[j]
        return (self.trial @ states[:, : self.n].T).T + strain[:, None] * self.lifted

    def eval(self, a, tangent=True):
        W, f, K, J, we = self.slab.eval(a[: self.p], tangent)
        local = a[self.ids] * self.signs
        multiply(self.G, local.T.copy(), self.values)
        j = ct.c_double()
        W += self.lib.response(
            len(self.w),
            len(local),
            self.values.ctypes.data,
            self.w.ctypes.data,
            MU,
            LAM,
            ct.byref(j),
            self.inv.ctypes.data if tangent else None,
        )
        if not np.isfinite(W):
            if tangent:
                raise ValueError("inverted brick")
            return W, None, None, j.value, we
        multiply(self.GT, self.values, self.force)
        residual = np.bincount(
            self.ids.ravel(), (self.force.T * self.signs).ravel(), minlength=self.nd
        )
        residual[: self.p] += f
        if tangent:
            blocks = np.empty((len(local), self.Y.shape[1], self.Y.shape[1]))
            for i, (D, DT) in enumerate(self.free):
                # Mirrored struts may share a chord tangent. Always evaluate both stresses.
                if i % 2 and np.max(abs(local[i] - local[i - 1])) < 1e-11:
                    blocks[i] = blocks[i - 1]
                    continue
                self.lib.action(
                    len(self.w),
                    D.shape[1],
                    D.ctypes.data,
                    self.inv[i].ctypes.data,
                    self.w.ctypes.data,
                    MU,
                    LAM,
                    self.Y.ctypes.data,
                )
                multiply(DT, self.Y, blocks[i])
            blocks *= self.sign[:, :, None] * self.sign[:, None, :]
            K = K, blocks
        return W, residual, K, min(J, j.value), we


def direct(g, z, w, steps, predictor=True, recover=True):
    """Set recover=False to return only reduced states, loads, logs and solver."""
    model = Direct(g, z, w)
    solver = ModifiedNewton()
    states, l, rows = run(
        model, model.T, steps, verbose=False, iteration=solver, predictor=predictor
    )
    return (model.recover(states) if recover else states), l, rows, solver
