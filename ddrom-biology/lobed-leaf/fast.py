import ctypes as ct
import sys
from pathlib import Path

import numpy as np

from interface import Accelerated, Ordered

lib = None
path = Path(__file__).resolve().with_name("sparse.dylib")
if sys.platform == "darwin" and path.is_file():
    lib = ct.CDLL(str(path))
    if not hasattr(lib, "leaf_api_version") or lib.leaf_api_version() != 2:
        raise RuntimeError("Rebuild sparse.dylib from sparse.cpp")
    ptr = ct.c_void_p
    lib.create.argtypes = [ct.c_int, ptr, ptr, ptr]
    lib.create.restype = ptr
    if hasattr(lib, "create_ordered"):
        lib.create_ordered.argtypes = [ct.c_int, ct.c_int, ptr, ptr, ptr]
        lib.create_ordered.restype = ptr
    lib.release.argtypes = [ptr]
    lib.release.restype = None
    lib.solve.argtypes = [ptr, ptr]
    lib.solve.restype = None


class Factor:
    def __init__(self, plan, data):
        self.release = lib.release
        self.data = data
        self.n = plan.n
        args = (plan.n, plan.starts.ctypes.data, plan.ii.ctypes.data, data.ctypes.data)
        self.ptr = (
            lib.create_ordered(plan.method, *args)
            if getattr(plan, "method", 0)
            else lib.create(*args)
        )

    def solve(self, b):
        x = np.array(b, dtype=float, order="C", copy=True)
        if not self.ptr or x.shape != (self.n,):
            raise ValueError
        lib.solve(self.ptr, x.ctypes.data)
        return x

    def __del__(self):
        if getattr(self, "ptr", None):
            self.release(self.ptr)


class Fast(Accelerated):
    def __init__(self, M):
        super().__init__(M)
        self.groups = np.arange(M.nc), np.arange(M.nc)
        self.fast_blocks = blocks if lib else None
        self.forces = forces if lib else None
        self.zero = True
        self.age = 10
        self.ratio = 0.8
        if lib:
            use = self.row >= np.repeat(np.arange(self.n), np.diff(self.ptr))
            self.ii = self.row[use].astype(np.int32)
            self.starts = np.r_[0, np.cumsum(use, dtype=np.int64)[self.ptr[1:] - 1]]
            keep = use[self.scatter]
            self.idx = self.take[keep]
            self.map = np.cumsum(use)[self.scatter[keep]] - 1

    def factor(self, values):
        if lib:
            data = np.bincount(self.map, weights=values.ravel()[self.idx])
            h = getattr(self, "cache", None)
            if h is not None:
                if (
                    lib.refresh(
                        h.ptr,
                        self.starts.ctypes.data,
                        self.ii.ctypes.data,
                        data.ctypes.data,
                    )
                    == 0
                ):
                    h.data = data
                    return h
                self.cache = None
            h = Factor(self, data)
            if h.ptr:
                self.cache = h
            if h.ptr:
                return h
        return Ordered.factor(self, values)


if lib:
    lib.refresh.argtypes = [ptr] * 4
    lib.refresh.restype = ct.c_int
    lib.leaf_condense.argtypes = [ct.c_int] * 5 + [ptr] * 11
    lib.leaf_condense.restype = ct.c_int


def blocks(D, h, a, G, K0, Kd, p, H, b, compact=False):
    c, t, _ = D.shape
    n = G.shape[2]
    r = n - b
    S = np.empty((c, b, b))
    ET = np.empty((c, b, r))
    back = np.empty((c, r, n))
    args = [
        np.ascontiguousarray(z, dtype="d")
        for z in (D, h, a, G, K0, Kd, p, H, S, ET, back)
    ]
    if [z.shape for z in args[:8]] != [
        (c, t, 4),
        (c, t),
        (c, t),
        (t, 4, n),
        (c, n, n) if K0.ndim == 3 else (n, n),
        (t, n * n),
        (c,),
        (n, n),
    ] or max(c * t * 4, c * n * n) >= 2**31:
        raise ValueError("Invalid block layout")
    info = lib.leaf_condense(
        (2 if compact else 1) if K0.ndim == 3 else 0,
        c,
        n,
        b,
        t,
        *[z.ctypes.data for z in args]
    )
    return None if info else (S, ET, back)


if lib:
    lib.forces.argtypes = [ct.c_int] * 3 + [ct.c_double] + [ptr] * 11
    lib.forces.restype = ct.c_int


def forces(q, L, Lw, p, H, g, lam, weights=None):
    c, n = q.shape
    t = len(L) // 4
    arrays = [np.ascontiguousarray(a, dtype="d") for a in (q, L, Lw, p, H, g)]
    if (
        [a.shape for a in arrays]
        != [(c, n), (4 * t, n), (4 * t, n), (c,), (n, n), (n,)]
        or min(c, n, t) < 1
        or max(c * n, c * 4 * t, n * n, n * 4 * t) > 2**30
    ):
        raise ValueError("Invalid force layout")
    out = [np.empty(s) for s in [(c, 4, t), (c, t), (c, t), (c, n)]]
    if weights is not None:
        weights = np.ascontiguousarray(weights, dtype="d")
        if weights.shape != (c, t):
            raise ValueError("Invalid cell weights")
    if lib.forces(
        c,
        t,
        n,
        lam,
        *[a.ctypes.data for a in arrays + out],
        None if weights is None else weights.ctypes.data
    ):
        raise ValueError("Inverted element")
    return out
