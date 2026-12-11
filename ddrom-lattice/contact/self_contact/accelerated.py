"""Empirical quadrature, pairwise static condensation and modified Newton."""

import copy
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.sparse import coo_matrix, bmat
from scipy.sparse.linalg import splu
from solve import run, reduced, newton


def sampled(g, w):
    """Reflect the local Gauss numbering for the left-hand struts."""
    if w.shape != (8 * 12 * g.m**3,) or not np.isfinite(w).all() or w.min() < 0:
        raise ValueError("expected nonnegative weights for the strut mesh")
    b = copy.copy(g)
    b.w = g.w.copy()
    scale = w.reshape(-1, 8)
    parts = b.w[g.nplate :].reshape(len(g.parts), -1, 8)
    parts[::2] *= np.roll(scale, 4, axis=1)
    parts[1::2] *= scale
    return b


class Condense:
    """Eliminate each pair's local Newton block, including active multipliers."""

    def __init__(self, g, A, D):
        self.n = A.shape[0]
        self.p = g.plate.size * 3
        self.nc = D.shape[0]
        rank = (self.n - self.p) // len(g.parts)
        n = 2 * rank
        npair = len(g.parts) // 2
        self.blocks = []
        B = A[self.p :, self.p :].tocsr()
        E = A[self.p :, : self.p].tocsr()
        denseD = D.toarray()
        cols = []
        rows = []
        values = []
        for pair in range(npair):
            sl = slice(pair * n, (pair + 1) * n)
            u = slice(self.p + sl.start, self.p + sl.stop)
            act = np.flatnonzero(np.any(denseD[:, u], axis=1))
            indices = np.union1d(
                E[sl].indices, np.flatnonzero(np.any(denseD[act, : self.p], axis=0))
            )
            m = len(act)
            L = np.zeros((n + m, n + m))
            L[:n, :n] = B[sl, sl].toarray()
            L[n:, :n] = -denseD[act, u]
            L[:n, n:] = L[n:, :n].T
            Y = np.vstack([E[sl][:, indices].toarray(), -denseD[act][:, indices]])
            fac = lu_factor(L, check_finite=False)
            X = lu_solve(fac, Y, check_finite=False)
            rows.append(np.repeat(indices, len(indices)))
            cols.append(np.tile(indices, len(indices)))
            values.append((Y.T @ X).ravel())
            self.blocks.append((u, act, indices, fac, Y, X))
        if sum(len(a) for _, a, *_ in self.blocks) != self.nc:
            raise ValueError("contact pair spans multiple local blocks")
        delta = coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.p, self.p),
        )
        self.factor = splu(
            A[: self.p, : self.p] - delta.tocsc(), permc_spec="MMD_AT_PLUS_A"
        )

    def solve(self, r, gap):
        rhs = -r[: self.p].copy()
        particular = []
        for u, act, idx, fac, Y, X in self.blocks:
            v = lu_solve(fac, np.concatenate((-r[u], gap[act])), check_finite=False)
            rhs[idx] -= Y.T @ v
            particular.append(v)
        step = np.empty_like(r)
        step[: self.p] = self.factor.solve(rhs)
        lam = np.empty(self.nc)
        for (u, act, idx, fac, Y, X), v in zip(self.blocks, particular):
            v -= X @ step[idx]
            n = u.stop - u.start
            step[u] = v[:n]
            lam[act] = v[n:]
        return step, lam


class Monolithic:
    """Same saddle-point solve as standard Newton, with a reusable factor."""

    def __init__(self, A, D):
        self.n = A.shape[0]
        if D.shape[0]:
            A = bmat([[A, -D.T], [-D, None]], format="csc")
        self.factor = splu(A, permc_spec="MMD_AT_PLUS_A")

    def solve(self, r, gap):
        step = self.factor.solve(np.concatenate((-r, gap)))
        return step[: self.n], step[self.n :]


class ModifiedNewton:
    """Rebuild on every active-set change, slow convergence or failed line search."""

    def __init__(self, interval=12, condense=True):
        self.condense = condense
        self.interval = interval
        self.builds = 0
        self.restarts = 0

    def __call__(self, body, T, u0, q, active, C, tol=2e-9, project=None):
        try:
            return self.iterate(body, T, u0, q, active, C, tol, project)
        except RuntimeError:
            # Retry only this fixed active set from its initial coordinates.
            self.restarts += 1
            if hasattr(body, "factor_tangent"):
                retry = ModifiedNewton(interval=1)
                result = retry.iterate(body, T, u0, q, active, C, tol, project)
                self.builds += retry.builds
                return result
            result = newton(body, T, u0, q, active, C, tol, project)
            self.builds += result[7] + 1
            return result

    def iterate(self, body, T, u0, q, active, C, tol, project):
        D = C[active]
        gap0 = body.gap0[active] + body.C[active] @ u0
        refresh = True
        last = np.inf
        pending = None
        for it in range(80):
            u = u0 + T @ q
            if refresh or (it and it % self.interval == 0):
                W, f, K, J, we = body.eval(u)
                if hasattr(body, "factor_tangent"):
                    solver = body.factor_tangent(K, D)
                else:
                    A = project(K) if project is not None else (T.T @ (K @ T)).tocsc()
                    solver = Condense(body, A, D) if self.condense else Monolithic(A, D)

                self.builds += 1
                fresh = True
            else:
                W, f, _, J, we = pending
                fresh = False
            gap = gap0 + D @ q
            r = T.T @ f
            dq, lam = solver.solve(r, gap)
            residual = r - D.T @ lam
            rel = np.linalg.norm(residual) / max(1.0, abs(f[3 * body.top + 2].sum()))
            violation = np.max(np.abs(gap), initial=0) > 1e-10
            if rel < tol and not violation:
                return q, u, lam, f, W, J, rel, it, we
            slope = r @ dq
            refresh = rel > last * 0.45
            last = rel
            if not fresh and slope >= 0 and not violation:
                refresh = True
                continue
            du = T @ dq
            for back in range(18):
                alpha = 0.5**back
                pending = body.eval(u + alpha * du, False)
                v = pending[0]
                if np.isfinite(v) and (
                    violation or v <= W + 1e-4 * alpha * slope + 1e-10 * max(W, 1)
                ):
                    q = q + alpha * dq
                    break
            else:
                if fresh:
                    raise RuntimeError("line search failed")
                refresh = True
        raise RuntimeError(f"stalled at residual {rel}")


def accelerated(g, z, weights, verbose=False, interval=12):
    from benchmark_contact import STEPS

    b = sampled(g, weights)
    T = reduced(b, z)
    solver = ModifiedNewton(interval)
    u, l, rows = run(b, T, STEPS, verbose=verbose, iteration=solver)
    return u, l, rows, solver
