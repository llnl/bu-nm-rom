"""Three-dimensional curved brick struts with a shared flexible diaphragm."""

import ctypes as ct
import subprocess, tempfile
from functools import lru_cache
from pathlib import Path
from itertools import product
import numpy as np
from scipy import sparse as sp

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
BITS = np.array(list(product((0, 1), repeat=3)))
E = 1000.0
NU = 0.3
MU = E / (2 * (1 + NU))
LAM = 2 * MU * NU / (1 - 2 * NU)
H = 12.0
A = 2.75
FOOT = 3.0
PLATE = 1.0


def dofs(nodes):
    return (3 * np.asarray(nodes)[..., None] + np.arange(3)).reshape(-1)


def block(dims):
    dims = np.array(dims)
    ijk = np.indices(dims + 1).reshape(3, -1).T
    e = np.indices(dims).reshape(3, -1).T[:, None, :] + BITS
    return ijk, np.ravel_multi_index(e.transpose(2, 0, 1), dims + 1)


def arch(m):
    ijk, e = block((m, m, 12 * m))
    x = ijk.astype(float) / m
    x[:, 0] += FOOT - A * np.sin(np.pi * x[:, 2] / H) ** 2
    return x, e, ijk


@lru_cache(None)
def kernel():
    with tempfile.TemporaryDirectory() as d:
        so = Path(d) / "hex.so"
        subprocess.run(
            [
                "cc",
                "-std=c99",
                "-O3",
                "-fPIC",
                "-shared",
                str(HERE / "hex.c"),
                "-lm",
                "-o",
                str(so),
            ],
            check=True,
        )
        fn = ct.CDLL(str(so)).integrate
    p = ct.c_void_p
    fn.argtypes = [ct.c_int, p, p, p, p, ct.c_double, ct.c_double, p, p, p, p]
    fn.restype = ct.c_double
    return fn


class Scatter:
    """Sum into an invariant CSR pattern without sorting every Newton step."""

    def __init__(self, i, j, n):
        key = i.astype(np.int64) * n + j
        unique, self.slot = np.unique(key, return_inverse=True)
        self.indices = (unique % n).astype(np.int32)
        self.indptr = np.r_[0, np.cumsum(np.bincount(unique // n, minlength=n))].astype(
            np.int32
        )
        self.shape = (n, n)

    def __call__(self, values):
        a = np.bincount(self.slot, values)
        return sp.csr_matrix((a, self.indices, self.indptr), shape=self.shape)


class Solid:
    def __init__(self, x, e):
        self.x = x
        self.e = np.ascontiguousarray(e, dtype=np.int32)
        self.nd = x.size
        assert e.min() >= 0 and e.max() < len(x)
        signs = 2 * BITS - 1
        t = 1 + signs[None] * signs[:, None] / np.sqrt(3)
        grad = signs * t[:, :, [1, 2, 0]] * t[:, :, [2, 0, 1]] / 8
        dx = np.einsum("eai,qaj->eqij", x[e], grad)
        self.w = np.ascontiguousarray(np.linalg.det(dx))
        assert self.w.min() > 0
        self.G = np.ascontiguousarray(grad[None] @ np.linalg.inv(dx))
        ids = dofs(e).reshape(-1, 24).astype(np.int32)
        self.scatter = Scatter(
            np.repeat(ids, 24, axis=1).ravel(), np.tile(ids, (1, 24)).ravel(), self.nd
        )
        self.fn = kernel()

    def eval(self, u, tangent=True):
        u = np.ascontiguousarray(u, dtype=float)
        assert u.shape == (self.nd,)
        f = np.zeros(self.nd)
        w = np.empty(len(self.e))
        K = np.zeros((len(self.e), 24, 24)) if tangent else None
        j = ct.c_double()
        W = self.fn(
            len(self.e),
            self.e.ctypes.data,
            self.G.ctypes.data,
            self.w.ctypes.data,
            u.ctypes.data,
            MU,
            LAM,
            f.ctypes.data,
            None if K is None else K.ctypes.data,
            w.ctypes.data,
            ct.byref(j),
        )
        if tangent:
            if not np.isfinite(W):
                raise ValueError("inverted brick")
            K = self.scatter(K.ravel())
        return W, f, K, j.value, w


class Lattice(Solid):
    def __init__(self, rows=3, m=2):
        self.rows, self.m = rows, m
        self.height = 2 * H + PLATE
        self.width = 3 * (rows - 1) + 1
        xyz = []
        conn = []
        lookup = {}
        self.parts = []
        pairs = []

        def add(x, e):
            ids = []
            for p in x:
                key = tuple(np.round(p, 10))
                if key not in lookup:
                    lookup[key] = len(xyz)
                    xyz.append(p.copy())
                ids.append(lookup[key])
            ids = np.array(ids)
            conn.extend(ids[e])
            return ids

        p, e = block((8 * m, self.width * m, m))
        self.plate = add(p / m + [-4, 0, H], e)
        self.nplate = len(e)
        x, e, ijk = arch(m)
        self.ends = np.flatnonzero((ijk[:, 2] == 0) | (ijk[:, 2] == 12 * m))
        self.inner = np.setdiff1d(np.arange(len(x)), self.ends)
        self.skin = np.flatnonzero(
            (ijk[:, 0] == 0) & (ijk[:, 2] > 0) & (ijk[:, 2] < 12 * m)
        )
        for layer in range(2):
            for row in range(rows):
                pair = []
                for sign in [-1, 1]:
                    coords = x * [sign, 1, 1] + [0, 3 * row, layer * (H + PLATE)]
                    ids = add(
                        coords, e if sign == 1 else e[:, [4, 5, 6, 7, 0, 1, 2, 3]]
                    )
                    self.parts.append((ids, sign))
                    pair.append(ids[self.skin])
                pairs.extend(np.stack(pair, axis=1))
        super().__init__(np.array(xyz), np.array(conn))
        self.pairs = np.array(pairs)
        self.gap0 = self.x[self.pairs[:, 1], 0] - self.x[self.pairs[:, 0], 0]
        self.C = sp.csr_matrix(
            (
                np.tile([-1.0, 1.0], len(pairs)),
                (np.repeat(np.arange(len(pairs)), 2), 3 * self.pairs.ravel()),
            ),
            shape=(len(pairs), self.nd),
        )
        self.bot = np.flatnonzero(self.x[:, 2] == 0)
        self.top = np.flatnonzero(self.x[:, 2] == self.height)
        self.fixed = dofs(np.r_[self.bot, self.top])
        self.drive = np.zeros(self.nd)
        self.drive[3 * self.top + 2] = -self.height * (
            1 + 0.18 * (2 * self.x[self.top, 1] / self.width - 1)
        )
