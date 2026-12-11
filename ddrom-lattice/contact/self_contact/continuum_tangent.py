"""Contract sampled material tangents directly with local basis gradients."""

import ctypes as ct
import numpy as np
import scipy.sparse as sp
from direct_points import kernels, multiply
from solid import MU, LAM, dofs


class Tangent:
    def __init__(self, b, T, drive):
        self.lib = kernels()
        self.size = T.shape[1]
        self.blocks = []
        rows = []
        cols = []
        groups = [(tile, 216) for tile in b.tiles] + [
            (nodes, 96) for nodes, _ in b.parts
        ]
        start = 0
        cache = {}
        for ids, count in groups:
            sl = slice(start, start + count)
            start += count
            Q = T[dofs(ids)]
            col = np.unique(Q.indices)
            self.blocks.append((col, None))
            rows.append(np.repeat(col, len(col)))
            cols.append(np.tile(col, len(col)))
            # The tile, lower struts, interior struts and upper struts each repeat.
            Q = Q[:, col].toarray()
            v = drive[dofs(ids)]
            key = (Q.tobytes(), v.tobytes(), b.w[sl].tobytes(), b.G[sl].tobytes())
            if key not in cache:
                lookup = np.full(len(b.x), -1)
                lookup[ids] = np.arange(len(ids))
                loc = lookup[b.e[sl]]
                assert loc.min() >= 0
                ix = np.flatnonzero(b.w[sl].ravel())
                w = b.w[sl].ravel()[ix].copy()
                V = np.column_stack((Q, v)).reshape(-1, 3, len(col) + 1)
                D = np.einsum(
                    "qair,qaj->qijr", V[loc[ix // 8]], b.G[sl][ix // 8, ix % 8]
                ).reshape(-1, len(col) + 1)
                D = np.ascontiguousarray(D)
                cache[key] = D, D.T.copy(), w, np.empty((len(w), 10)), np.empty_like(D)
            self.blocks[-1] = (col, cache[key])
        assert start == len(b.e)
        self.ij = (np.concatenate(rows), np.concatenate(cols))

    def __call__(self, q, t):
        vals = []
        for col, (D, DT, w, inv, Y) in self.blocks:
            a = np.concatenate((q[col], [t]))
            v = D @ a
            j = ct.c_double()
            W = self.lib.response(
                len(w),
                1,
                v.ctypes.data,
                w.ctypes.data,
                MU,
                LAM,
                ct.byref(j),
                inv.ctypes.data,
            )
            if not np.isfinite(W):
                raise ValueError("inverted sampled cell")
            self.lib.action(
                len(w),
                D.shape[1],
                D.ctypes.data,
                inv.ctypes.data,
                w.ctypes.data,
                MU,
                LAM,
                Y.ctypes.data,
            )
            k = np.empty((len(a), len(a)))
            multiply(DT, Y, k)
            vals.append(k[:-1, :-1].ravel())
        return sp.coo_matrix(
            (np.concatenate(vals), self.ij), shape=(self.size, self.size)
        ).tocsc()
