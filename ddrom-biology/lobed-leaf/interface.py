"""Geometric nested dissection on the rectangular sheet, with fixed CSC assembly."""

import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu


def nested(cells, allowed):
    """Recursively eliminate subdomain interiors before their shared separator."""
    if not len(allowed):
        return allowed
    if cells.shape[0] < cells.shape[1]:
        cells = cells.transpose(1, 0, 2)
    if cells.shape[0] == 1:
        return np.intersect1d(cells, allowed)
    mid = cells.shape[0] // 2
    top, bottom = cells[:mid], cells[mid:]
    shared = np.intersect1d(top[-1], bottom[0])
    sep = np.intersect1d(shared, allowed)
    keep = np.setdiff1d(allowed, sep, assume_unique=True)
    return np.concatenate(
        (
            nested(top, np.intersect1d(top, keep)),
            nested(bottom, np.intersect1d(bottom, keep)),
            sep,
        )
    )


class Ordered:
    """Precompute the assembly map once. Numerical factors depend on the current load."""

    def __init__(self, M):
        full = M.T is None
        ids = M.ids if full else M.boundary
        free = M.free if full else M.interface
        grid = np.full((M.n, M.n, ids.shape[1]), -1, dtype=ids.dtype)
        grid[M.centers[:, 1], M.centers[:, 0]] = ids
        self.order = nested(grid, free)
        assert np.array_equal(np.sort(self.order), free)
        self.n = len(free)
        inverse = np.full(M.nd, -1, dtype=np.int64)
        inverse[self.order] = np.arange(self.n)
        rows, cols = (M.rows, M.cols) if full else M.sparsity
        r, c = inverse[rows], inverse[cols]
        self.take = np.flatnonzero((r >= 0) & (c >= 0))
        code = c[self.take] * self.n + r[self.take]
        unique, self.scatter = np.unique(code, return_inverse=True)
        self.row = (unique % self.n).astype(np.int32)
        self.ptr = np.r_[
            0, np.cumsum(np.bincount(unique // self.n, minlength=self.n))
        ].astype(np.int32)

    def matrix(self, values):
        data = np.bincount(
            self.scatter, weights=values.ravel()[self.take], minlength=len(self.row)
        )
        return csc_matrix((data, self.row, self.ptr), shape=(self.n, self.n))

    def factor(self, values):
        return splu(
            self.matrix(values),
            permc_spec="NATURAL",
            diag_pivot_thresh=0.0,
            options={"SymmetricMode": True},
        )


class SingleFactor:
    """Use FP32 only inside the preconditioner, retaining FP64 outer residuals."""

    def __init__(self, A):
        self.lu = splu(
            A.astype(np.float32),
            permc_spec="NATURAL",
            diag_pivot_thresh=0,
            options=dict(SymmetricMode=True),
        )

    def solve(self, rhs):
        return self.lu.solve(rhs.astype(np.float32)).astype(np.float64)


class Accelerated(Ordered):
    def __init__(self, M, stride=5):
        super().__init__(M)
        if M.T is not None:
            if len(M.centers) != M.n**2:
                # Never average across a gap or a clamped edge.
                x, y = M.centers.T
                key = y * (M.n + 1) + np.where(x == 0, 0, 1 + (x - 1) // 3)
                _, i, g = np.unique(key, return_index=True, return_inverse=True)
                self.groups = i, g
                return
            x = np.arange(M.n)
            rep = np.where(
                (x < 2) | (x >= M.n - 2),
                x,
                np.minimum(M.n - 1, (x // stride) * stride + stride // 2),
            )
            self.groups = np.unique(
                (np.arange(M.n)[:, None] * M.n + rep).ravel(), return_inverse=True
            )

    def factor(self, values):
        return SingleFactor(self.matrix(values))


def mix(history, u, du):
    """Anderson mixing of the last six preconditioned corrections."""
    history.append((du, u.copy()))
    if len(history) > 6:
        history.pop(0)
    if len(history) == 1:
        return du
    dif = np.array([v - du for v, _ in history[:-1]])
    gram = dif @ dif.T
    if gram.trace() == 0:
        return du
    coeff = np.linalg.solve(gram + np.eye(len(dif)) * 1.0e-13 * gram.trace(), dif @ du)
    result = du.copy()
    for scale, (v, y) in zip(coeff, history[:-1]):
        result += scale * ((y - u) - (v - du))
    return result


class Coarse(Accelerated):
    """Partially assembled interface preconditioner with shared high-mode averaging."""

    def __init__(self, M, drop=3):
        from types import SimpleNamespace

        from tissue import pattern

        k = (M.b - 8) // 4
        if not 0 < drop <= k:
            raise ValueError("Invalid number of local edge modes")
        low = np.r_[
            np.arange(8), [8 + j * k + i for j in range(4) for i in range(k - drop)]
        ].astype(int)
        high = np.setdiff1d(np.arange(M.b), low)
        self.b = len(low)
        self.perm = np.r_[low, high, np.arange(M.b, M.ids.shape[1])]
        self.boundary = M.ids[:, low]
        self.local = M.ids[:, self.perm[self.b :]]
        active = np.setdiff1d(np.unique(self.boundary), M.fixed)
        view = SimpleNamespace(
            T=M.T,
            boundary=self.boundary,
            interface=active,
            n=M.n,
            centers=M.centers,
            nd=M.nd,
            sparsity=pattern(self.boundary),
        )
        super().__init__(view)
        self.hi = M.ids[:, high]
        self.scale = 1 / np.maximum(np.bincount(self.hi.ravel(), minlength=M.nd), 1)
        self.scale[M.fixed] = 0
        self.weight = self.scale[self.hi]
        self.nhi = len(high)
        self.fixed_local = np.isin(self.local, M.fixed)
        G = np.ascontiguousarray(M.G[:, :, self.perm])
        K0 = M.K0[np.ix_(self.perm, self.perm)]
        Kd = np.ascontiguousarray(
            M.Kd.reshape(len(G), len(K0), len(K0))[:, self.perm][
                :, :, self.perm
            ].reshape(len(G), -1)
        )
        H = M.H[np.ix_(self.perm, self.perm)]
        self.blocks = G, K0, Kd, H
