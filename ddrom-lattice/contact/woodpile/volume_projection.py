"""Blockwise Galerkin projection of the fixed 3D solid tangent."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from parallel_woodpile import workers
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse


@lru_cache(None)
def kernel():
    with TemporaryDirectory() as folder:
        so = Path(folder) / "projection.so"
        blas = ["-framework", "Accelerate"] if sys.platform == "darwin" else ["-lblas"]
        subprocess.run(
            [
                "cc",
                "-O3",
                "-std=c99",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".c")),
                *blas,
                "-o",
                str(so),
            ],
            check=True,
        )
        fn = ct.CDLL(str(so)).contract
    fn.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 6
    fn.restype = None
    return fn


class Projector:
    """Store each block product once and reflect the off-diagonal blocks."""

    def __init__(self, body, blocks, correction, *, packed_only=False):
        self.workers = workers(4)
        self.threads = ThreadPoolExecutor(max_workers=self.workers)
        self.fn = kernel()
        tag = np.full(body.nd, -1, dtype=np.int32)
        local = np.empty(body.nd, dtype=np.int32)
        offsets = []
        bases = []
        total = 0
        for i, b in enumerate(blocks):
            tag[b.dofs] = i
            local[b.dofs] = np.arange(len(b.dofs))
            offsets.append(total)
            bases.append(b.vectors.ravel())
            total += b.vectors.size
        pattern = body.scatter
        self.nodal_entries = len(pattern.indices)
        if max(total, len(blocks) ** 2, 3 * self.nodal_entries) >= 2**31:
            raise OverflowError("Native projection offsets exceed signed 32-bit range")
        self.V = np.ascontiguousarray(np.concatenate(bases))
        row = np.repeat(np.arange(body.nd, dtype=np.int32), np.diff(pattern.indptr))
        col = pattern.indices
        L, R = tag[row], tag[col]
        use = np.flatnonzero((L >= 0) & (L <= R)).astype(np.int32)
        pair = L[use] * len(blocks) + R[use]
        del L, R
        order = np.argsort(pair, kind="stable")
        use = use[order]
        pair = pair[order]
        edges = np.r_[0, np.flatnonzero(np.diff(pair)) + 1]
        keys = pair[edges]
        del order, pair
        self.terms = np.empty((len(use), 3), dtype=np.int32)
        self.terms[:, 0] = use
        self.terms[:, 1] = local[row[use]]
        self.terms[:, 2] = local[col[use]]
        del row
        sizes = []
        rows = []
        cols = []
        indices = []
        cost = []
        edges = np.r_[edges, len(use)]
        self.size = 0
        max_tmp = 0
        for key, lo, hi in zip(keys, edges, edges[1:]):
            i, j = divmod(int(key), len(blocks))
            u, v = blocks[i], blocks[j]
            n, a = u.vectors.shape
            b = v.vectors.shape[1]
            sizes.append((lo, hi, n, a, b, offsets[i], offsets[j], self.size))
            cost.append((hi - lo + n * a) * b)
            max_tmp = max(max_tmp, n * b)
            if packed_only:
                self.size += a * b
                continue
            ii = np.repeat(np.arange(a) + u.offset, b)
            jj = np.tile(np.arange(b) + v.offset, a)
            val = self.size + np.arange(a * b)
            rows.append(ii)
            cols.append(jj)
            indices.append(val)
            if i != j:
                rows.append(jj)
                cols.append(ii)
                indices.append(val)
            self.size += a * b
        if max(self.size, max_tmp, 8 * len(sizes)) >= 2**31:
            raise OverflowError(
                "Native projected block storage exceeds signed 32-bit range"
            )
        self.jobs = np.ascontiguousarray(sizes, dtype=np.int32)
        costs = np.r_[0, np.cumsum(cost)]
        cuts = np.searchsorted(costs, np.linspace(0, costs[-1], self.workers + 1))
        self.slices = list(zip(cuts, cuts[1:]))
        self.work = np.empty((self.workers, max_tmp))
        if packed_only:
            # Direct assembly reuses the fixed correction. No scalar graph
            # or nodal-to-block projection is needed during Newton steps.
            self.correction = self.values(correction)
            self.graph = None
            del self.terms, self.work
            return
        self.graph = sparse.csr_matrix(
            (
                np.concatenate(indices).astype(np.int32),
                (np.concatenate(rows), np.concatenate(cols)),
            )
        )
        self.correction = self.values(correction)

    def values(self, values):
        if (
            values.shape != (self.nodal_entries,)
            or not values.flags.c_contiguous
            or values.dtype != np.float64
        ):
            raise ValueError("Expected one contiguous double per nodal tangent entry")
        out = np.empty(self.size)
        pointers = [a.ctypes.data for a in (self.jobs, self.terms, self.V, values, out)]

        def run(k):
            self.fn(*self.slices[k], *pointers, self.work[k].ctypes.data)

        list(self.threads.map(run, range(self.workers)))
        return out

    def apply(self, values):
        G = self.graph
        data = (self.values(values) + self.correction)[G.data]
        return sparse.csr_matrix((data, G.indices, G.indptr), shape=G.shape)
