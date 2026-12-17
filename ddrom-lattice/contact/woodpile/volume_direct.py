"""Direct assembly on 3D POD blocks. All native arrays are owned here."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
from scipy import sparse

from solid import MU, LAM
from weld_pod import layout


@lru_cache(None)
def kernels():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "direct.so"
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
                str(out),
            ],
            check=True,
        )
        lib = ct.CDLL(str(out))
    Int, P, D = ct.c_int, ct.c_void_p, ct.c_double
    for name, args, res in [
        ("modal", [Int, Int] + [P] * 9 + [D, D] + [P] * 4, D),
        ("links", [Int, Int] + [P] * 6, Int),
        ("trace", [Int, Int] + [P] * 8, None),
        ("matvec", [Int] + [P] * 5, None),
        ("pattern", [Int] + [P] * 4, None),
        ("scatter", [Int, Int] + [P] * 6, Int),
    ]:
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = res
    return lib


def ints(a):
    return np.ascontiguousarray(a, dtype=np.int32)


def check_offsets(**sizes):
    """The native kernels address packed blocks, never an nd by nd array."""
    for name, size in sizes.items():
        if size < 0 or size > np.iinfo(np.int32).max:
            raise OverflowError(f"{name} exceeds the native signed 32-bit range")


def ptr(*args):
    return [a.ctypes.data for a in args]


class Matrix:
    """A symmetric operator stored as dense upper block pairs."""

    def __init__(self, asm, pairs, values):
        self.asm = asm
        self.pairs = pairs
        self.values = values

    def add(self, x, y):
        if not y.flags.writeable or any(
            v.shape != (self.asm.nd,)
            or v.dtype != np.float64
            or not v.flags.c_contiguous
            for v in (x, y)
        ):
            raise ValueError("Expected two contiguous double reduced vectors")
        self.asm.lib.matvec(
            len(self.pairs), *ptr(self.pairs, self.asm.meta, self.values, x, y)
        )

    def __matmul__(self, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        if x.shape != (self.asm.nd,):
            raise ValueError("Expected one reduced vector")
        y = np.zeros_like(x)
        self.add(x, y)
        return y

    def csr(self):
        # Reference conversion for checks and the portable fallback.
        rows, cols, vals = [], [], []
        for i, j, p in self.pairs:
            _, a, r, _ = self.asm.meta[i]
            _, b, c, _ = self.asm.meta[j]
            x = np.repeat(np.arange(a) + r, b)
            y = np.tile(np.arange(b) + c, a)
            v = self.values[p : p + a * b]
            rows.append(x)
            cols.append(y)
            vals.append(v)
            if i != j:
                rows.append(y)
                cols.append(x)
                vals.append(v)
        if not vals:
            return sparse.csr_matrix((self.asm.nd,) * 2)
        return sparse.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.asm.nd,) * 2,
        )


class Assembly:
    def __init__(self, model):
        self.lib = kernels()
        self.threads = model.projector.threads
        self.workers = model.projector.workers
        self.model = model
        self.nd = model.T.shape[1]
        blocks = model.blocks
        self.m = len(blocks)
        check_offsets(
            block_pairs=self.m**2,
            reduced_coordinates=self.nd,
            basis_entries=model.projector.V.size,
            material_entries=model.projector.correction.size,
            brick_gradients=192 * len(model.e),
            contact_tags=2 * model.body.nd,
        )
        meta = []
        label = np.full((model.body.nd, 2), -1, np.int32)
        offset = 0
        for i, b in enumerate(blocks):
            label[b.dofs, 0] = i
            label[b.dofs, 1] = np.arange(len(b.dofs))
            meta.append((*b.vectors.shape, b.offset, offset))
            offset += b.vectors.size
        self.meta = ints(meta)
        self.ranks = self.meta[:, 1].astype(np.int64)
        self.tags = ints(label[model.dofs])
        self.full_tags = label
        p = model.projector
        self.V = p.V
        # Reuse the offline projected linear correction and its block layout.
        ids = np.searchsorted(self.meta[:, 3], p.jobs[:, 5:7])
        np.testing.assert_array_equal(self.meta[ids, 3], p.jobs[:, 5:7])
        self.static = ints(np.column_stack((ids, p.jobs[:, 7])))
        self.linear = Matrix(self, self.static, p.correction)
        slot = np.full((self.m, self.m), -1, np.int32)
        slot[tuple(ids.T)] = p.jobs[:, 7]
        owner, kinds, *_ = layout(model.n)
        dof = (3 * model.e[:, :, None] + np.arange(3)).reshape(-1, 24)
        tag, local = label[dof].transpose(2, 0, 1)
        face = tag.max(1)
        face[face == owner] = -1
        if not np.all((tag < 0) | (tag == owner[:, None]) | (tag == face[:, None])):
            raise ValueError("A brick must lie in one component and at most one cut")
        self.rows = ints(np.where(tag == owner[:, None], local + 1, -(local + 1)))
        self.order = ints(np.lexsort((face, owner, kinds[owner])))
        keys = owner * (self.m + 1) + face
        edges = np.r_[0, 1 + np.flatnonzero(np.diff(keys[self.order])), len(owner)]
        groups = []
        for start, end in zip(edges, edges[1:]):
            cell = self.order[start]
            i, j = owner[cell], face[cell]
            if slot[i, i] < 0 or (j >= 0 and min(slot[i, j], slot[j, j]) < 0):
                raise ValueError("Missing material block")
            groups.append((start, end, i, j, slot[i, i], slot[i, j], slot[j, j]))
        self.groups = ints(groups)
        self.passes = []
        for kind in [False, True]:
            # Only split at component boundaries. Each face has a single
            # incident component of either colour, so writes are disjoint.
            index = np.flatnonzero(kinds[self.groups[:, 2]] == kind)
            c = self.groups[index, 2]
            cuts = np.r_[index[0], index[1:][np.diff(c) != 0], index[-1] + 1]
            z = self.groups[index, 3]
            assert len(np.unique(z[z >= 0])) == np.sum(z >= 0)
            work = np.r_[self.groups[cuts[:-1], 0], self.groups[cuts[-1] - 1, 1]]
            split = cuts[
                np.searchsorted(work, np.linspace(work[0], work[-1], self.workers + 1))
            ]
            self.passes.append(list(zip(split, split[1:])))
        n, r = map(int, self.meta[:, :2].max(axis=0))
        self.work = np.empty((self.workers, (3 * n + 96) * r))
        self.head = np.empty((self.m, self.m), np.int32)
        self.links = np.empty((0, 4), np.int32)
        assert model.body.e.dtype == np.int32 and model.body.e.flags.c_contiguous
        for x in [model.body.G, model.rule, self.V]:
            assert x.dtype == np.float64 and x.flags.c_contiguous

    def material(self, u, q, tangent):
        m = self.model
        u = np.ascontiguousarray(u, dtype=np.float64)
        if u.shape != (m.body.nd,):
            raise ValueError("Incompatible displacement")
        force = self.linear @ q
        correction = 0.5 * (q @ force)
        values = self.linear.values.copy() if tangent else None
        energy = np.empty(len(m.e))
        data = (
            *ptr(
                self.groups,
                self.order,
                m.body.e,
                self.rows,
                self.meta,
                self.V,
                m.body.G,
                m.rule,
                u,
            ),
            MU,
            LAM,
            force.ctypes.data,
            values.ctypes.data if tangent else None,
            energy.ctypes.data,
        )

        def worker(j):
            return self.lib.modal(*ranges[j], *data, self.work[j].ctypes.data)

        minimum = np.inf
        for ranges in self.passes:
            minimum = min(minimum, min(self.threads.map(worker, range(self.workers))))
        if not np.isfinite(minimum):
            return np.inf, None, None, minimum
        return (
            energy.sum() + correction,
            force,
            Matrix(self, self.static, values) if tangent else None,
            minimum,
        )

    def contact(self, H, guard=None):
        tags = self.tags
        if guard is not None:
            # Each physical scalar must occur only once in the joint operator.
            h = H.tocoo()
            d = self.model.dofs
            H = (
                sparse.coo_matrix(
                    (h.data, (d[h.row], d[h.col])), shape=guard.shape
                ).tocsr()
                + guard
            )
            tags = self.full_tags
        H = H.tocsr()
        if (
            H.shape != (len(tags),) * 2
            or H.dtype != np.float64
            or H.indptr.dtype != np.int32
            or H.indices.dtype != np.int32
            or not all(v.flags.c_contiguous for v in (H.data, H.indices, H.indptr))
        ):
            raise ValueError("Expected a surface Hessian in double CSR")
        if H.nnz > len(self.links):
            self.links = np.empty((2 * H.nnz, 4), np.int32)
        self.head.fill(-1)
        self.lib.links(
            len(tags),
            self.m,
            *ptr(tags, H.indptr, H.indices, H.data, self.head, self.links),
        )
        row, col = np.nonzero(self.head >= 0)
        edges = np.r_[0, np.cumsum(self.ranks[row] * self.ranks[col])]
        check_offsets(contact_entries=int(edges[-1]))
        pairs = ints(np.column_stack((row, col, edges[:-1])))
        heads = ints(self.head[row, col])
        values = np.empty(edges[-1])
        bounds = np.searchsorted(edges, np.linspace(0, edges[-1], self.workers + 1))

        def worker(j):
            self.lib.trace(
                bounds[j],
                bounds[j + 1],
                *ptr(
                    pairs,
                    heads,
                    self.links,
                    H.data,
                    self.meta,
                    self.V,
                    values,
                    self.work[j],
                ),
            )

        list(self.threads.map(worker, range(self.workers)))
        return Matrix(self, pairs, values)
