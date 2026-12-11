"""Direct sampled force and tangent assembly, followed by pairwise condensation."""

import ctypes as ct
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy import sparse as sp
from accelerated import Condense
from direct_points import kernels, multiply
from solid_eqp import operators, gradients, jet, OUT
from solid import MU, LAM
from continuum import STEPS


class Component:
    def __init__(self, b, V, w, m):
        if (
            w.shape != (b.w.size,)
            or not np.isfinite(w).all()
            or w.min() < 0
            or not w.any()
        ):
            raise ValueError("invalid quadrature")
        self.lib = kernels()
        ix = np.flatnonzero(w)
        self.w = np.ascontiguousarray(b.w.ravel()[ix] * w[ix], dtype=float)
        self.D = D = gradients(b, V, ix)
        self.DT = D.T.copy()
        # Exact reference stiffness minus its sampled counterpart.
        self.base = V.T @ (b.eval(np.zeros(b.nd))[2] @ V)
        _, Y = jet(D, self.w, np.zeros(len(D)))
        self.base -= self.DT @ Y
        self.values = np.empty((len(D), m))
        self.force = np.empty((D.shape[1], m))
        self.inv = np.empty((m, len(ix), 10))
        self.Y = np.empty_like(D)

    def eval(self, a, tangent):
        D = self.D
        assert a.shape == self.force.T.shape
        multiply(D, a.T.copy(), self.values)
        j = ct.c_double()
        W = self.lib.response(
            len(self.w),
            len(a),
            self.values.ctypes.data,
            self.w.ctypes.data,
            MU,
            LAM,
            ct.byref(j),
            self.inv.ctypes.data if tangent else None,
        )
        if not np.isfinite(W):
            if tangent:
                raise ValueError("inverted sampled brick")
            return W, None, None, j.value
        multiply(self.DT, self.values, self.force)
        linear = a @ self.base.T
        W += 0.5 * np.sum(a * linear)
        K = None
        if tangent:
            K = np.empty((len(a), a.shape[1], a.shape[1]))
            for i in range(len(a)):
                # Only share a chord tangent when the two reflected states coincide.
                if i % 2 and np.max(abs(a[i] - a[i - 1])) < 1e-12:
                    K[i] = K[i - 1]
                    continue
                self.lib.action(
                    len(self.w),
                    D.shape[1],
                    D.ctypes.data,
                    self.inv[i].ctypes.data,
                    self.w.ctypes.data,
                    MU,
                    LAM,
                    self.Y.ctypes.data,
                )
                multiply(self.DT, self.Y, K[i])
            K += self.base
        return W, self.force.T + linear, K, j.value


class Factor(Condense):
    def __init__(self, m, K, D):
        plate, arches = K
        self.p, self.nc = m.p, len(D)
        r, h = m.r, m.h
        A = np.zeros((self.p, self.p))
        for k, P in enumerate(plate):
            sl = slice(k * h, (k + 1) * h)
            A[sl, sl] = P
        self.blocks = []
        for k, idx in enumerate(m.interfaces):
            u = slice(m.p + k * 2 * r, m.p + (k + 1) * 2 * r)
            act = np.flatnonzero(np.any(D[:, u], axis=1))
            n = 2 * r + len(act)
            local = m.free[k]
            L = np.zeros((n, n))
            Y = np.zeros((n, len(idx)))
            Z = np.zeros((2 * h, 2 * h))
            for side, B in enumerate(arches[2 * k : 2 * k + 2]):
                sl = slice(r * side, r * (side + 1))
                L[sl, sl] = B[2 * h : -1, 2 * h : -1]
                Y[sl] = B[2 * h : -1, local]
                Z += B[: 2 * h, : 2 * h]
            L[2 * r :, : 2 * r] = -D[act, u]
            L[: 2 * r, 2 * r :] = L[2 * r :, : 2 * r].T
            Y[2 * r :] = -D[np.ix_(act, idx)]
            fac = lu_factor(L, check_finite=False)
            X = lu_solve(fac, Y, check_finite=False)
            A[np.ix_(idx, idx)] += Z[np.ix_(local, local)] - Y.T @ X
            self.blocks.append((u, act, idx, fac, Y, X))
        assert sum(len(a) for _, a, *_ in self.blocks) == self.nc
        self.factor = Dense(A)


class Dense:
    def __init__(self, A):
        self.fac = lu_factor(A, check_finite=False)

    def solve(self, b):
        return lu_solve(self.fac, b, check_finite=False)


class Model:
    def __init__(self, g, wp, ws):
        assert g.shape[:2] == (1, 1)
        self.g = g
        nz = g.shape[2]
        (p, V), (s, U) = operators()
        self.V, self.U = V, U
        self.plate = Component(p, V, wp, nz - 1)
        self.arch = Component(s, U, ws, 2 * nz)
        self.h = h = V.shape[1]
        self.r = r = U.shape[1] - 2 * h - 1
        self.p = (nz - 1) * h
        self.n = n = self.p + 2 * nz * r
        # Two extra entries are the imposed top travel and a structural zero.
        plates = np.arange(self.p).reshape(-1, h)
        self.pid = plates
        edges = np.vstack((np.full(h, n + 1), plates, np.full(h, n + 1)))
        joins = np.column_stack((edges[:-1], edges[1:]))
        self.free = [np.flatnonzero(a < n) for a in joins]
        self.interfaces = [a[a < n] for a in joins]
        self.ids = np.column_stack(
            (
                np.repeat(joins, 2, axis=0),
                np.arange(self.p, n).reshape(-1, r),
                np.repeat(np.where(np.arange(nz) == nz - 1, n, n + 1), 2),
            )
        )
        G = U[3 * g.skin]
        rows = np.repeat(np.arange(len(g.gap0)).reshape(nz, -1), 2, axis=0)
        B = sp.coo_matrix(
            (
                np.tile(G, (2 * nz, 1)).ravel(),
                (
                    np.repeat(rows, G.shape[1], axis=1).ravel(),
                    np.repeat(self.ids, len(G), axis=0).ravel(),
                ),
            ),
            shape=(len(g.gap0), n + 2),
        ).tocsr()
        self.C = B[:, :n].tocsr()
        self.C.eliminate_zeros()
        self.ct = B[:, n].toarray().ravel()
        self.nbuild = 0

    def eval(self, q, travel, tangent):
        a = np.concatenate((q, [travel, 0.0]))
        W, f, K, J = self.plate.eval(a[self.pid], tangent)
        E, r, L, j = self.arch.eval(a[self.ids], tangent)
        if not np.isfinite(W + E):
            return np.inf, None, None, None, None
        force = np.bincount(self.ids.ravel(), r.ravel(), minlength=self.n + 2)
        force[: self.p] += f.ravel()
        return W + E, force[: self.n], (K, L), min(J, j), force[self.n]

    def recover(self, q, travel):
        u = np.zeros_like(self.g.x)
        a = np.concatenate((q, [travel, 0.0]))
        plates = (a[self.pid] @ self.V.T).reshape(len(self.pid), -1, 3)
        u[np.array(self.g.tiles)] = plates
        arch = (a[self.ids] @ self.U.T).reshape(len(self.ids), -1, 3)
        arch[::2, :, 0] *= -1
        nodes = np.array([ids for ids, _ in self.g.parts])
        u[nodes] = arch
        return u.ravel()

    def cycle(self, steps=STEPS):
        g = self.g
        q = np.zeros(self.n)
        active = np.array([], int)
        prev = None
        initial = None
        for j, t in enumerate(steps):
            travel = -t * g.height
            if j >= 2:
                ratio = (t - steps[j - 1]) / (steps[j - 1] - steps[j - 2])
                if abs(ratio) <= 2:
                    q = q + ratio * (q - prev)
            if j and (j == 1 or abs(ratio) > 2):
                q = q + (t - steps[j - 1]) * initial
            iters = 0
            for outer in range(25):
                D = self.C[active].toarray()
                last = np.inf
                refresh = True
                for it in range(50):
                    iters += 1
                    fresh = refresh or it % 10 == 0
                    if fresh:
                        W, r, K, J, top = self.eval(q, travel, True)
                        fac = Factor(self, K, D)
                        self.nbuild += 1
                        if not j:
                            # Linearized response to unit strain at zero load.
                            b = np.zeros(self.n + 2)
                            for ix, A in zip(self.ids, K[1]):
                                if ix[-1] == self.n:
                                    np.add.at(b, ix, A[:, -1])
                            initial = fac.solve(-g.height * b[: self.n], np.empty(0))[0]
                    else:
                        W, r, _, J, top = pending
                    gap = g.gap0 + self.C @ q + self.ct * travel
                    dq, lam = fac.solve(r, gap[active])
                    reaction = -top + self.ct[active] @ lam
                    rel = np.linalg.norm(r - D.T @ lam) / max(1.0, abs(reaction))
                    violation = np.max(abs(gap[active]), initial=0) > 1e-10
                    if rel < 2e-9 and not violation:
                        break
                    refresh = rel > 0.4 * last
                    last = rel
                    slope = r @ dq
                    if not fresh and slope >= 0:
                        refresh = True
                        continue
                    for back in range(20):
                        a = 0.5**back
                        pending = self.eval(q + a * dq, travel, False)
                        if np.isfinite(pending[0]) and (
                            violation
                            or pending[0] <= W + 1e-4 * a * slope + 1e-10 * max(W, 1)
                        ):
                            q = q + a * dq
                            if back:
                                refresh = True
                            break
                    else:
                        raise RuntimeError(("line search", j, it, rel, slope))
                else:
                    raise RuntimeError(("Newton", j, rel))
                l = np.zeros(len(gap))
                l[active] = lam
                hit = np.argmin(gap.reshape(-1, 23), axis=1) + 23 * np.arange(
                    len(gap) // 23
                )
                new = np.union1d(np.flatnonzero(l > 1e-8), hit[gap[hit] < -1e-9])
                if np.array_equal(new, active):
                    break
                active = new
            else:
                raise RuntimeError(("contact", j))
            if j:
                prev = old
            old = q.copy()
            row = dict(
                strain=float(t),
                reaction=float(reaction),
                contact=float(l.sum()),
                active=len(active),
                min_gap=float(gap.min()),
                J=J,
                residual=float(rel),
                iters=iters,
                energy=W,
            )
            yield self.recover(q, travel), l, row, q.copy()
