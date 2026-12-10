"""Recycled continuation and mixed-precision trace preconditioning."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from scipy.sparse import tril
from condensed import Condensed
from model import HERE, Factor


@lru_cache(None)
def trace_backend():
    if sys.platform != "darwin":
        return None
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.dylib"
        subprocess.run(
            [
                "clang",
                "-O3",
                "-dynamiclib",
                str(HERE / "trace.c"),
                "-framework",
                "Accelerate",
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    p = ct.c_void_p
    lib.factor.argtypes = [ct.c_int, p, p, p, p]
    lib.factor.restype = p
    lib.apply.argtypes = [p, ct.c_int, p, p]
    lib.apply.restype = None
    lib.release.argtypes = [p]
    lib.release.restype = None
    return lib


def dissection(g, dims, trace):
    """Number free face coordinates, eliminating subdomains before separators."""
    xyz = np.repeat(g.centers, dims, axis=0)[trace]

    def visit(ids, lo, hi):
        axis = np.argmax(hi - lo)
        if hi[axis] - lo[axis] <= 1:
            return ids
        mid = (lo[axis] + hi[axis]) // 2
        left, right = hi.copy(), lo.copy()
        left[axis] = right[axis] = mid
        x = xyz[ids, axis]
        return np.concatenate(
            (
                visit(ids[x < 2 * mid], lo, left),
                visit(ids[x > 2 * mid], right, hi),
                ids[x == 2 * mid],
            )
        )

    ids = np.arange(len(trace), dtype=np.int32)
    perm = visit(ids, np.zeros(3, int), np.full(3, g.n))
    # Accelerate takes the new position of each old coordinate.
    order = np.empty_like(ids)
    order[perm] = ids
    return order


class TraceFactor:
    def __init__(self, k, order):
        self.lib = trace_backend()
        self.n = k.shape[0]
        a = tril(k, format="csc")
        a.sort_indices()
        if (
            a.shape != (self.n, self.n)
            or self.n > np.iinfo(np.int32).max
            or order.shape != (self.n,)
            or order.dtype != np.int32
            or not order.flags.c_contiguous
            or not np.array_equal(np.sort(order), np.arange(self.n))
        ):
            raise ValueError("invalid trace dimensions or permutation")
        self.arrays = (
            a.indptr.astype(np.int64),
            a.indices.astype(np.int32, copy=False),
            a.data.astype(np.float32),
            order,
        )
        self.handle = self.lib.factor(self.n, *(x.ctypes.data for x in self.arrays))
        if not self.handle:
            raise RuntimeError("single precision Cholesky failed")

    def __call__(self, b):
        b = np.ascontiguousarray(b, dtype=np.float32)
        if b.shape != (self.n,):
            raise ValueError("invalid trace right hand side")
        out = np.empty_like(b)
        self.lib.apply(self.handle, self.n, b.ctypes.data, out.ctypes.data)
        return out.astype(float)

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.release(self.handle)


class Continuation:
    """Keep positive-curvature secants between equal load increments."""

    history_size = 28
    retain = 20
    extrapolation = 7


class Recycled(Continuation, Condensed):
    """Reduced solver with continuation and the double trace factor."""


class TraceSolver:
    def trace_indices(self):
        return self.free[: self.ntrace]

    def trace_factor(self, matrix):
        self.trace_matrix = matrix
        if trace_backend() is not None:
            dims = np.where(
                np.isin(self.g.centers[:, 2], [0, 2 * self.g.n]),
                self.cell.face_size,
                self.rank,
            )
            order = dissection(self.g, dims, self.trace_indices())
            try:
                return TraceFactor(matrix, order)
            except RuntimeError:
                pass
        return Factor(matrix)

    def solve(self, profile, strains, tol=1e-8):
        strains = tuple(strains)
        self.restart = False
        try:
            return super().solve(profile, strains, tol)
        except RuntimeError:
            # If extrapolation or mixed precision is unreliable, restart with
            # the original factor and continuation, at the same tolerance.
            self.restart = True
            self.factor = Factor(self.trace_matrix)
            self.retain, self.history_size, self.extrapolation = 0, 10, 0
            return super().solve(profile, strains, tol)


class FastGlobal(TraceSolver, Recycled):
    def __init__(self, g, cell, basis, weights):
        self.rank = basis[0].shape[1]
        super().__init__(g, cell, basis, weights)
