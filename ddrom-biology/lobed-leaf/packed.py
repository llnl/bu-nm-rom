"""Prepack the displacement operator once for each distinct sampling pattern."""

import ctypes as ct
import sys
from pathlib import Path

import numpy as np

from kernel import material
from local import Local
from tissue import area

library_name = "packed.dylib" if sys.platform == "darwin" else "libpacked.so"
path = Path(__file__).resolve().with_name(library_name)
native = None
if path.is_file():
    native = ct.CDLL(str(path)).sampled
    native.argtypes = [ct.c_int] * 3 + [ct.c_double] + [ct.c_void_p] * 13
    native.restype = ct.c_int


class Packed(Local):
    def __init__(self, M, w):
        super().__init__(M, w)
        if self.native_block:
            from functools import partial

            self.native_block = partial(self.native_block, compact=True)
        c, t = w.shape
        n = M.G.shape[-1]
        supports, group = np.unique(w > 0, axis=0, return_inverse=True)
        group = group.ravel()
        self.perm = np.argsort(group, kind="stable").astype("i")
        self.wt = np.ascontiguousarray(w * area)
        tiles = []
        ids = []
        start = 0
        self.parts = []
        for active, size in zip(supports, np.bincount(group)):
            cols = np.flatnonzero(active)
            assert len(cols) > 0
            end = start + int(size)
            for s in range(start, end, 64):
                tiles.append((s, min(end - s, 64), len(ids), len(cols)))
            ids.extend(cols)
            self.parts.append((self.perm[start:end], cols))
            start = end
        self.tiles = np.array(tiles, dtype="i")
        self.cols = np.array(ids, dtype="i")

        # Native kernel reads four component planes per support.
        self.L = np.ascontiguousarray(
            np.vstack(
                [M.G[ix].transpose(1, 0, 2).reshape(-1, n) for rows, ix in self.parts]
            )
        )
        if max(c * t * 4, self.L.size, c * n, n * n) >= 2**31 or not np.array_equal(
            np.sort(self.perm), np.arange(c)
        ):
            raise ValueError("Invalid packed index range")
        self.buffer = (
            np.zeros((c, 4, t)),
            np.ones((c, t)),
            np.zeros((c, t)),
            np.empty((c, n)),
        )

    def force(self, q, L, Lw, p, H, g, mu):
        c, t = self.w.shape
        n = self.L.shape[1]
        if q.shape != (c, n) or p.shape != (c,) or H.shape != (n, n) or g.shape != (n,):
            raise ValueError("Incompatible force shapes")
        F, J, a, f = self.buffer
        if native:
            args = (
                [self.tiles, self.perm, self.cols, self.L, self.wt]
                + [np.ascontiguousarray(x, dtype="d") for x in (q, p, H, g)]
                + list(self.buffer)
            )
            if native(len(self.tiles), n, t, mu, *[x.ctypes.data for x in args]):
                raise ValueError("Inverted sampled triangle")
        else:
            start = 0
            for rows, cols in self.parts:
                op = self.L[start : start + 4 * len(cols)]
                start += len(op)
                grad = np.ascontiguousarray(q[rows] @ op.T).reshape(len(rows), 4, -1)
                j, h, P = material(grad, mu)
                rc = np.ix_(rows, cols)
                F[np.ix_(rows, np.arange(4), cols)] = grad
                J[rc], a[rc] = j, h
                f[rows] = (P * self.wt[rc][:, None, :]).reshape(len(rows), -1) @ op - p[
                    rows, None
                ] * (g + q[rows] @ H)
        return self.buffer
