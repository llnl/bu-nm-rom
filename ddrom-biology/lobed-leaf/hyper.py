"""Positive empirical quadrature on projected cell forces."""

import numpy as np
from scipy.optimize import nnls
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from interface import Accelerated, Coarse, mix
from kernel import grouped, material, product
from tissue import B, C, I, Model, X, area, dofs, lam, tri


def fit(samples, T, count):
    G = B @ T[dofs(tri)]
    U = np.vstack(samples).reshape(-1, X.size)
    Y = U.reshape(-1, len(X), 2) + X
    U = np.vstack(
        [U]
        + [
            (
                Y @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) - X
            ).reshape(U.shape)
            for a in (-0.15, 0.15)
        ]
    )
    q = U @ np.linalg.pinv(T).T
    F = I + (q @ G.reshape(-1, T.shape[1]).T).reshape(len(q), -1, 4)
    D = F @ C
    J = (F * D).sum(2) / 2
    P = F + ((lam * np.log(J) - 1) / J)[:, :, None] * D
    f = np.einsum("cti,tij->cjt", P, G) * area
    A = f.reshape(-1, len(area))
    A = np.vstack([A, area[None, :] * np.linalg.norm(A) / np.linalg.norm(area)])
    R = np.linalg.qr(A, mode="r")
    # Backward elimination, dropping the least costly point at each step.
    target = R.sum(1)
    ids = np.arange(len(area))
    while len(ids) > count:
        M = R[:, ids]
        v = np.linalg.pinv(M)
        w = v @ target
        cost = w / np.linalg.norm(v, axis=1)
        ids = np.delete(ids, np.argmin(cost))
    w = nnls(R[:, ids], target)[0]
    keep = w > 1.0e-10
    return ids[keep], w[keep]


class Sampled(Model):
    def __init__(self, n, T, k, rule, mask=None):
        super().__init__(n, T, k, mask)
        ids, w = rule
        self.G = self.G[ids]
        self.weights = area[ids] * w
        self.K0 = (
            self.G.transpose(0, 2, 1) @ self.G * self.weights[:, None, None]
        ).sum(0)
        self.Kd = self.Kd[ids] * w[:, None]


def chord(model, p, u, plan=None):
    """Modified Newton with residual checks and periodic tangent refresh."""
    M = model
    G = M.G
    L = np.ascontiguousarray(G.transpose(1, 0, 2).reshape(-1, G.shape[-1]))
    Lw = np.ascontiguousarray(
        (G * M.weights[:, None, None]).transpose(1, 0, 2).reshape(-1, G.shape[-1])
    )
    coarse = isinstance(plan, Coarse)
    b = plan.b if coarse else M.b
    boundary = plan.boundary if coarse else M.boundary
    if coarse:
        # Reorder only local correction coordinates. Residual remains assembled.
        G, K0, Kd, H = plan.blocks
    else:
        K0, Kd, H = M.K0, M.Kd, M.H
    idx = M.interface if plan is None else plan.order
    age = 0
    refresh = 0
    last = np.inf
    mem = []
    accelerated = isinstance(plan, Accelerated)
    for it in range(65):
        q = u[M.ids]
        if getattr(plan, "forces", None):
            F, J, a, f = plan.forces(q, L, Lw, p, M.H, M.g, lam)
        else:
            F = (product(q, L, True)).reshape(M.nc, 4, -1)
            J, a, P = material(F, lam)
            f = product(P.reshape(M.nc, -1), Lw) - p[:, None] * (M.g + q @ M.H)
        R = np.bincount(M.ids.ravel(), f.ravel(), minlength=M.nd)
        norm = float(abs(R[M.free]).max())
        if norm < 1.0e-9:
            return u, dict(
                iterations=it,
                residual=norm,
                min_det=float(J.min()),
                factorizations=refresh,
            )
        if it == 0 or (
            it - age >= getattr(plan, "age", 6)
            or norm > last * getattr(plan, "ratio", 0.7)
            if accelerated
            else it - age >= 9 or norm > last * 0.6
        ):
            mem.clear()
            age = it
            refresh += 1
            # The quasi-Newton preconditioner can reuse a nearby cell's stiffness.
            select, group = (
                plan.groups if hasattr(plan, "groups") else (slice(None), slice(None))
            )
            if accelerated and it == 0 and not np.any(q):
                # At zero displacement the tangent depends only on the pressure.
                _, select, group = np.unique(
                    p + (M.centers[:, 0] == 0) * (1 + np.ptp(p)) if coarse else p,
                    return_index=True,
                    return_inverse=True,
                )
            if hasattr(plan, "zero") and it == 0 and not np.any(q):
                _, select, group = np.unique(
                    getattr(plan, "zero_classes", M.centers[:, 0] == 0),
                    return_index=True,
                    return_inverse=True,
                )
            A0 = a[select]
            J0 = J[select]
            D = F[select, ::-1, :].transpose(0, 2, 1) * [1, -1, -1, 1]
            h = (lam / J0 - A0) / J0
            native = None
            if getattr(plan, "fast_blocks", None) and not coarse:
                load = p[select] if it or np.any(q) else np.zeros(len(A0))
                native = plan.fast_blocks(D, h * M.weights, A0, G, K0, Kd, load, H, b)
            if native is not None:
                S, ET, back = native
                if len(S) != M.nc:
                    S = S[group]
            else:
                V = np.einsum("cti,tij->ctj", D, G)
                K = (product(A0, Kd)).reshape(len(A0), *K0.shape)
                K += K0
                K += V.transpose(0, 2, 1) @ ((h * M.weights)[..., None] * V)
                if not getattr(plan, "zero", False) or it != 0 or np.any(q):
                    K -= p[select, None, None] * H
                if coarse:
                    # Left-edge high modes are clamped. Zero pressure grouping cannot
                    # combine clamped and free cells when their local matrices differ.
                    fixed = plan.fixed_local[select]
                    rr, cc = np.nonzero(fixed)
                    K[rr, cc + b, :] = 0
                    K[rr, :, cc + b] = 0
                    K[rr, cc + b, cc + b] = 1
                inv = np.linalg.inv(K[:, b:, b:])
                E = inv @ K[:, b:, :b]
                S = K[:, :b, :b] - K[:, :b, b:] @ E
                if accelerated:
                    S = S[group]
                    ET = np.ascontiguousarray(E.transpose(0, 2, 1))
                    back = np.ascontiguousarray(np.concatenate((inv, -E), axis=2))
            if plan is None:
                A = coo_matrix(
                    (S.ravel(), M.sparsity), shape=(idx[-1] + 1,) * 2
                ).tocsc()
                lu = splu(A[idx, :][:, idx], permc_spec="COLAMD")
            else:
                lu = plan.factor(S)
        last = norm
        if coarse:
            f = np.ascontiguousarray(f[:, plan.perm])
            f[:, b : M.b] = R[plan.hi] * plan.weight
        if accelerated:
            g = f[:, :b] - grouped(group, ET, f[:, b:])
        else:
            g = f[:, :b] - (E.transpose(0, 2, 1) @ f[:, b:, None])[:, :, 0]
        rhs = np.bincount(boundary.ravel(), g.ravel())
        du = np.zeros_like(u)
        du[idx] = lu.solve(rhs[idx])
        if accelerated:
            local = grouped(
                group, back, np.concatenate((f[:, b:], du[boundary]), axis=1)
            )
        else:
            local = (inv @ f[:, b:, None] - E @ du[boundary][:, :, None])[:, :, 0]
        if coarse:
            du += (
                np.bincount(
                    plan.hi.ravel(), local[:, : plan.nhi].ravel(), minlength=M.nd
                )
                * plan.scale
            )
            du[M.internal] = local[:, plan.nhi :]
        else:
            du[M.internal] = local
        u -= getattr(plan, "mixer", mix)(mem, u, du) if accelerated else du
    raise RuntimeError(norm)


def predict(history):
    if len(history) == 1:
        return history[-1].copy()
    if len(history) == 2:
        return 2 * history[-1] - history[-2]
    return 3 * (history[-1] - history[-2]) + history[-3]


def full_chord(M, p, u, plan=None):
    """Full-mesh control with the same predictor, stopping and refresh rules."""
    idx = M.free if plan is None else plan.order
    age = 0
    refresh = 0
    last = np.inf
    mem = []
    accelerated = isinstance(plan, Accelerated)
    for it in range(65):
        raw = np.einsum("ctj,tij->cit", u[M.conn], B)
        F = np.ascontiguousarray(raw)
        J, a, P = material(F, lam)
        P = P.transpose(0, 2, 1) * area[None, :, None]
        f = np.einsum("cti,tij->ctj", P, B)
        fp = -p[:, None] * (M.g + u[M.press] @ M.H)
        R = np.bincount(M.conn.ravel(), f.ravel(), minlength=M.nd)
        R += np.bincount(M.press.ravel(), fp.ravel(), minlength=M.nd)
        norm = float(abs(R[idx]).max())
        if norm < 1.0e-9:
            return u, dict(
                iterations=it,
                residual=norm,
                min_det=float(J.min()),
                factorizations=refresh,
            )
        if it == 0 or (
            it - age >= getattr(plan, "age", 6)
            or norm > last * getattr(plan, "ratio", 0.7)
            if accelerated
            else it - age >= 9 or norm > last * 0.6
        ):
            mem.clear()
            age = it
            refresh += 1
            h = (lam / J - a) / J
            D = F[:, ::-1].transpose(0, 2, 1) * [1, -1, -1, 1]
            V = np.einsum("cti,tij->ctj", D, B)
            K = M.K0 + a[:, :, None, None] * M.Kd
            K += ((h * area)[..., None] * V)[:, :, :, None] * V[:, :, None, :]
            ptan = (
                np.zeros_like(p)
                if getattr(plan, "zero", False) and it == 0 and not np.any(u)
                else p
            )
            values = np.r_[K.ravel(), (-ptan[:, None] * M.H[M.pi, M.pj]).ravel()]
            if plan is None:
                A = coo_matrix((values, (M.rows, M.cols)), shape=(M.nd, M.nd)).tocsc()
                lu = splu(A[idx, :][:, idx], permc_spec="COLAMD")
            else:
                lu = plan.factor(values)
        last = norm
        if accelerated:
            du = np.zeros_like(u)
            du[idx] = lu.solve(R[idx])
            u -= mix(mem, u, du)
        else:
            u[idx] -= lu.solve(R[idx])
    raise RuntimeError(norm)
