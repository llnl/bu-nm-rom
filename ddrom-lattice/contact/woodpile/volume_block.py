"""Factor a lagged contact block graph, correct with the complete current tangent."""

from time import perf_counter
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from volume_solve import VolumeModel
from volume_direct import Assembly, ints, ptr
from woodpile_schur import library


class BlockPlan:
    """Block graph of the material and recently active surface pairs.

    The diagonal and every material block are compulsory. New off-diagonal
    contacts stay in the operator even when absent from the preconditioner.
    """

    def __init__(self, asm, condense):
        self.asm = asm
        self.condense = condense
        self.lib = library()
        self.handle = None
        self.factor = None
        self.bulk = None
        self.analyses = 0
        self.graph = np.zeros((asm.m, asm.m), bool)
        self.ordering = np.empty(asm.nd, np.int32)

    def release(self):
        if self.factor:
            self.lib.wp_free_float(self.factor)
            self.factor = None

    def close(self):
        self.release()
        if self.handle:
            self.lib.wp_freeplan(self.handle)
            self.handle = None

    def __del__(self):
        self.close()

    def build(self, contact):
        self.close()
        a = self.asm
        m = a.model
        self.bulk = None
        if self.analyses % 16 == 0:
            self.graph.fill(False)
            envelope = m.reserve_contacts(blocks_only=True)
            if envelope is not None:
                self.graph |= np.triu(envelope.toarray() != 0)
            self.graph[tuple(a.static[:, :2].T)] = True
        self.graph[tuple(contact.pairs[:, :2].T)] = True
        widths = self.graph * a.ranks
        self.offset = ints(np.where(self.graph, np.cumsum(widths, axis=1) - widths, -1))
        count = int(a.ranks @ widths.sum(1) - a.ranks @ (a.ranks - 1) // 2)
        self.cols = np.empty(a.nd + 1, np.int64)
        self.rows = np.empty(count, np.int32)
        a.lib.pattern(a.m, *ptr(a.meta, self.offset, self.cols, self.rows))
        assert self.cols[-1] == count
        self.diag = self.cols[:-1]
        if self.condense:
            adj = self.graph | self.graph.T
            np.fill_diagonal(adj, False)
            nc = sum(b.piece.owner >= 0 for b in m.blocks)
            self.ordering[:] = m.block_order(
                [set(np.flatnonzero(row).tolist()) for row in adj], a.ranks.tolist(), nc
            )
        self.handle = self.lib.wp_plan(
            a.nd,
            *ptr(self.cols, self.rows),
            (4 if self.lib.pardiso else 1) if self.condense else 2,
            self.ordering.ctypes.data,
        )
        if not self.handle:
            raise RuntimeError("Block symbolic factorization failed")
        self.analyses += 1
        m.stats["plans"] += 1

    def assemble(self, A, C):
        if not self.handle:
            self.build(C)
        a = self.asm

        def add(M, y):
            return a.lib.scatter(
                len(M.pairs),
                a.m,
                *ptr(M.pairs, a.meta, M.values, self.offset, self.cols, y),
            )

        if self.bulk is not A:
            self.base = np.zeros(len(self.rows))
            if add(A, self.base):
                raise ValueError("Missing a material block")
            self.bulk = A
        values = self.base.copy()
        return values, add(C, values)

    def apply(self, b):
        z = b.astype(np.float32)
        self.lib.wp_solve_float(self.factor, len(z), z.ctypes.data)
        return z.astype(float)


class DirectModel(VolumeModel):
    modal_forces = True

    def __init__(self, n, T, blocks, mask, strict=False, condense=True):
        super().__init__(n, T, blocks, mask, strict, condense)
        self.assembly = Assembly(self)
        self.plan = BlockPlan(self.assembly, condense)
        self.profile["direct"] = dict(
            plans=0,
            material_s=0.0,
            trace_s=0.0,
            linear_s=0.0,
            float_factors=0,
            double_factors=0,
            lagged_attempts=0,
            graph_corrections=0,
            expansions=0,
            preconditioner_applications=0,
            accepted_inexact_max=0.0,
            accepted_strict_max=0.0,
            portable_solves=0,
        )

    @property
    def stats(self):
        return self.profile["direct"]

    def material(self, u, tangent, *, q=None):
        t = perf_counter()
        if q is None:
            q = self.T.T @ u
        result = self.assembly.material(u, q, tangent)
        self.stats["material_s"] += perf_counter() - t
        self.profile["streamed_forces"] += 1
        self.profile["streamed_tangents"] += int(tangent)
        return result

    def direction(self, H, trial, r, damping):
        start = perf_counter()
        C = self.assembly.contact(H, getattr(self, "guard_tangent", None))
        now = perf_counter()
        s = self.stats
        s["trace_s"] += now - start
        b = np.ascontiguousarray(-r, dtype=np.float64)
        if b.shape != (self.assembly.nd,):
            raise ValueError("Residual size does not match the trial space")
        norm = np.linalg.norm(b)
        tol = 1e-3 if self.inexact else 2e-9
        A = self.bulk
        plan = self.plan
        shift = damping

        def defect(x):
            y = shift * x
            A.add(x, y)
            C.add(x, y)
            return b - y

        def improve(limit, lagged=False):
            # Preconditioned defect correction. A lagged numerical factor is
            # useful near equilibrium only. Never trust its own factor residual.
            x = np.zeros_like(b)
            residual = b
            for _ in range(limit):
                s["preconditioner_applications"] += 1
                x += plan.apply(residual)
                residual = defect(x)
                err = np.linalg.norm(residual) / norm
                if err <= tol and x @ b > 0:
                    return x, err
                if not np.isfinite(err) or err > (0.12 if lagged else 0.8):
                    break
            return None

        def accepted(result, reused=False):
            x, err = result
            if reused:
                self.profile["recycled_solves"] += 1
            else:
                self.profile["factorizations"] += 1
                self.profile["inexact_solves" if self.inexact else "strict_solves"] += 1
            name = "accepted_inexact_max" if self.inexact else "accepted_strict_max"
            s[name] = max(s[name], float(err))
            s["linear_s"] += perf_counter() - now
            return x, shift, r @ x

        if plan.lib is None:
            mat = (A.csr() + C.csr()).tocsc()
            while shift <= 2e4:
                try:
                    x = splu(mat + shift * sparse.eye(len(b), format="csc")).solve(b)
                    err = np.linalg.norm(defect(x)) / norm
                    if err <= tol and x @ b > 0:
                        s["portable_solves"] += 1
                        return accepted((x, err))
                except RuntimeError:
                    pass
                shift = 0.1 if shift == 0 else shift * 4
            raise RuntimeError("No accurate descent direction")

        if self.inexact and self.previous_residual < 0.003 and plan.factor:
            s["lagged_attempts"] += 1
            result = improve(3, True)
            if result is not None:
                return accepted(result, True)
        plan.release()
        values, missing = plan.assemble(A, C)
        while shift <= 2e4:
            data = values.copy() if shift else values
            if shift:
                data[plan.diag] += shift
            single = data.astype(np.float32)
            plan.factor = plan.lib.wp_numeric_float(plan.handle, single.ctypes.data)
            s["float_factors"] += 1
            if plan.factor:
                result = improve(4 if not self.inexact or missing else 2)
                if result is not None:
                    if missing:
                        s["graph_corrections"] += 1
                    return accepted(result)
                plan.release()
            if missing:
                # Include every current pair if the inexact graph is inadequate.
                s["expansions"] += 1
                plan.build(C)
                values, missing = plan.assemble(A, C)
                assert not missing
                continue
            handle = plan.lib.wp_numeric(plan.handle, data.ctypes.data)
            s["double_factors"] += 1
            if handle:
                try:
                    x = b.copy()
                    plan.lib.wp_solve(handle, len(x), x.ctypes.data)
                    err = np.linalg.norm(defect(x)) / norm
                    if err <= tol and x @ b > 0:
                        return accepted((x, err))
                finally:
                    plan.lib.wp_destroy(handle)
            shift = 0.1 if shift == 0 else shift * 4
        raise RuntimeError("No accurate positive descent direction")
