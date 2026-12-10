"""Full nodal FEM with exact cell condensation of the reference preconditioner."""

import numpy as np
from scipy.linalg import solve
from scipy.sparse.linalg import LinearOperator
from fast_global import Continuation, TraceSolver
from model import Model, assemble


class FastFull(TraceSolver, Continuation, Model):
    def __init__(self, g, cell):
        self.rank = cell.face_size
        super().__init__(g, cell)

    def trace_indices(self):
        return self.trace

    def setup_solver(self, blocks):
        g, c = self.g, self.cell
        # Number the full nodal faces in the same geometric order as DD-FEM.
        d = c.face_size
        ports = (
            (g.ports[:, :, None] * d + np.arange(d))
            .reshape(len(g.ids), -1)
            .astype(np.int32)
        )
        face_nodes = np.empty(len(g.centers) * d, dtype=np.int32)
        face_nodes[ports] = g.ids[:, c.faces.ravel()]
        interior = np.setdiff1d(np.arange(c.x.size), c.faces.ravel())
        self.lift = np.ascontiguousarray(c.H[interior])
        kii = c.k[interior][:, interior].toarray()
        self.inv = solve(kii, np.eye(len(interior)), assume_a="pos")
        free_number = np.full(g.size, -1, dtype=np.int32)
        free_number[self.free] = np.arange(len(self.free))
        self.inside = free_number[g.ids[:, interior]]
        self.trace = np.flatnonzero(free_number[face_nodes] >= 0)
        self.surface = free_number[face_nodes[self.trace]]
        if self.inside.min() < 0 or self.inside.size + len(self.trace) != len(
            self.free
        ):
            raise ValueError("expected all essential conditions on cell faces")
        self.ports = ports
        self.nface = len(face_nodes)
        K = assemble(self.nface, [(ports, c.schur)])
        self.factor = self.trace_factor(K[self.trace][:, self.trace])

        def coupling(b):
            u = np.zeros(g.size)
            u[self.fixed] = b
            return self.project((c.k @ u[g.ids].T).T)[self.free]

        self.coupling = LinearOperator(
            (len(self.free), len(self.fixed)), matvec=coupling, dtype=float
        )

    def lu(self, b):
        # Condense arbitrary interior forces, then recover all interior unknowns.
        f = b[self.inside]
        rhs = np.bincount(
            self.ports.ravel(), (f @ self.lift).ravel(), minlength=self.nface
        )
        x = np.zeros(self.nface)
        x[self.trace] = self.factor(b[self.surface] + rhs[self.trace])
        out = np.empty_like(b)
        out[self.surface] = x[self.trace]
        out[self.inside] = f @ self.inv.T + x[self.ports] @ self.lift.T
        return out
