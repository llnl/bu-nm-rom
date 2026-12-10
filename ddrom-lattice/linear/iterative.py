"""Exact condensed equations with a two-level iterative solver for large grids."""

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from ddfem import System


class ExactIterative:
    """Retain every face DOF. Reduced coordinates only precondition CG."""

    def __init__(self, g, c, basis, ops):
        self.g, self.c = g, c
        self.coarse = System(g, c, ops)
        self.basis = basis
        self.S = c.schur.copy(order="C")
        self.n = len(g.centers)
        self.d = c.face_size
        self.size = self.n * self.d
        self.plate = np.isin(g.centers[:, 2], [0, 2 * g.n])
        dims = np.where(self.plate, self.d, basis.shape[1])
        starts = np.cumsum(dims) - dims
        self.rd = starts[~self.plate, None] + np.arange(basis.shape[1])
        self.fd = starts[self.plate, None] + np.arange(self.d)
        self.fixed = (
            np.arange(self.size)
            .reshape(self.n, self.d)[self.plate]
            .ravel()[np.searchsorted(self.fd.ravel(), self.coarse.fixed)]
        )
        self.free_count = self.size - len(self.fixed)
        # Gather one or two cell contributions at each face.
        ports = g.ports.ravel()
        order = np.argsort(ports)
        counts = np.bincount(ports)
        starts = np.cumsum(counts) - counts
        self.first = order[starts]
        self.shared = counts == 2
        self.second = order[starts[self.shared] + 1]
        self.diag = np.zeros((self.n, self.d))
        np.add.at(
            self.diag, ports, np.tile(self.S.diagonal().reshape(6, -1), (len(g.ids), 1))
        )
        self.inv = 1 / self.diag.ravel()

    def product(self, a):
        local = a.reshape(self.n, self.d)[self.g.ports].reshape(len(self.g.ids), -1)
        faces = (local @ self.S).reshape(-1, self.d)
        out = faces[self.first]
        out[self.shared] += faces[self.second]
        return out.ravel()

    def operator(self, x):
        y = self.product(x)
        y[self.fixed] = 0
        return y

    def precond(self, x):
        z = x.reshape(self.n, self.d)
        b = np.empty(self.coarse.size)
        b[self.rd] = z[~self.plate] @ self.basis
        b[self.fd] = z[self.plate]
        b[self.coarse.free] = self.coarse.lu(b[self.coarse.free])
        y = np.empty_like(z)
        y[~self.plate] = b[self.rd] @ self.basis.T
        y[self.plate] = b[self.fd]
        return y.ravel() + self.inv * x

    def solve(self, case):
        a = np.zeros(self.size)
        a[self.fixed[len(self.g.bottom) : -3]] = self.g.profile(case)
        b = -self.operator(a)
        A = LinearOperator((self.size,) * 2, matvec=self.operator, dtype=float)
        M = LinearOperator(A.shape, matvec=self.precond, dtype=float)
        its = []
        x, code = cg(
            A, b, M=M, rtol=1e-11, atol=0, maxiter=300, callback=lambda _: its.append(1)
        )
        if code:
            raise RuntimeError(f"CG failed {code}")
        a += x
        self.iterations = len(its)
        self.residual = np.linalg.norm(self.operator(a)) / np.linalg.norm(b)
        if self.residual > 2e-11:
            raise RuntimeError("failed true residual")
        u = np.empty(self.g.size)
        u[self.g.ids] = (
            a.reshape(self.n, self.d)[self.g.ports].reshape(len(self.g.ids), -1)
            @ self.c.H.T
        )
        return u
