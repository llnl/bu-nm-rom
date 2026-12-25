"""Solve on the first half of the symmetric branch. Keep all physical contacts."""

import numpy as np
from branch import inv, F, P
from rod import Rod, N, DS, centerline
import multi
import native

SIGN = np.array([1.0, 1.0, -1.0])
ANGLE = np.array([1.0, -1.0, -1.0])
M = P * N // 2


def start(red):
    with np.load("frozen.npz") as z:
        m = (
            Rod(np.zeros((M + 1, 3)), z["basis"], (z["ids"], z["weights"]))
            if red
            else Rod(np.zeros((M + 1, 3)))
        )
    if red:
        m.A = m.mirror
        m.B = m.B2
        m.G = m.G2
        m.mid_basis = (m.A[1:, :2] + m.A[:-1, :2]) * (DS / 2)
    m.fixed = np.array([0, 1, 2, m.nd - 2, m.nd - 1])
    m.force = np.broadcast_to([F, 0.0, 0.0], (len(m.w), 3))
    with np.load("start.npz") as z:
        h = z["sampled_q" if red else "full_q"][:, : m.nd].copy()
    return m, h


def expand(m, q):
    out = np.empty(2 * m.nd - 3)
    out[: m.nd] = q
    stride = m.width - 3
    nodes = np.arange(0, m.nd, stride)[:, None] + np.arange(3)
    out[nodes + m.nd - 3] = q[nodes[::-1]] * ANGLE + [0.0, 0.0, 2 * q[-1]]
    if m.reduced:
        out[m.ids[:, 3:-3] + m.nd - 3] = q[m.ids[::-1, 3:-3]]
    return out


def jacobian(m, y, i, j):
    if getattr(m, "native_contact", False):
        return native.jacobian(m, y, i, j, multi.STRIDE)
    # A cross-arm chord is the sum of two suffix integrals ending at midspan.
    a, b = ((y[1:, :2] + y[:-1, :2]) * 0.5).T
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    dv = np.stack(
        (-sa * cb, -ca * sb, ca * cb, -sa * sb, np.zeros_like(a), cb), 1
    ).reshape(M, 3, 2)
    if m.reduced:
        step = multi.STRIDE
        # Contract all fine segments of each contact interval in one small GEMM.
        D = (
            dv.reshape(m.np, N // step, step, 3, 2)
            .transpose(0, 1, 3, 2, 4)
            .reshape(m.np, N // step, 3, step * 2)
        )
        edges = D @ m.mid_basis.reshape(N // step, step * 2, m.width)
        # Suffix sums within each patch include the full contribution of every
        # later patch and zero contribution before the first loaded site.
        partial = np.cumsum(edges[:, ::-1], axis=1)[:, ::-1]
        table = np.zeros((m.np, N // step + 1, 3, m.width))
        table[:, :-1] = partial
        patch = np.arange(m.np)

        def suffix(ids):
            idx = ((ids[:, None] - patch * N) // step).clip(0, N // step)
            return table[patch, idx]

        w = suffix(i) + suffix(j) * SIGN[None, None, :, None]
        w[:, 1:, :, :3] += w[:, :-1, :, -3:]
        J = np.concatenate(
            (
                w[:, :, :, :-3].transpose(0, 2, 1, 3).reshape(len(i), 3, -1),
                w[:, -1, :, -3:],
            ),
            axis=2,
        )
    else:
        v = dv.transpose(1, 0, 2) * (DS / 2)
        buf = np.zeros((len(i), 3, M + 1, 3))
        for u, left, r in zip(buf, i, j):
            for a0, sign in ((left, 1.0), (r, SIGN[:, None, None])):
                z = v[:, a0:] * sign
                u[:, a0:-1, :2] += z
                u[:, a0 + 1 :, :2] += z
        J = buf.reshape(len(i), 3, -1)
    J[:, :, m.fixed] = 0
    return J


def evaluate(m, q):
    y = m.recover(q)
    if not np.isfinite(y).all() or abs(y[:, 1]).max() > 1.565:
        raise ArithmeticError("angle chart")
    fused = getattr(m, "fused", False)
    if fused:
        x, p = native.geometry(m, y, multi.STRIDE, multi.RADIUS)
    else:
        x = centerline(y)
        x = np.concatenate((x, x[-1] + (x[-1] - x[-2::-1]) * SIGN))
        p = multi.pairs(x)
    if hasattr(m, "adapt"):
        if len(p) and m.low:
            # Keep the first loaded patch and its outer neighbor at full rank.
            # The compiled search visits the first arm in increasing order.
            # Reflection supplies the other arm's matching contact.
            safe = max(0, int(p[0, 0]) // 64 - 1)
            if safe < m.low:
                m.low = safe
                m.cut = 15 * safe
                m.omit = m.omitted[safe]
                m.active = m.constraints[safe]
    if len(p) and getattr(m, "packed", False):
        return native.contact_step(
            m, q, y, x, p, multi.STRIDE, multi.RADIUS, multi.STIFF
        )
    if len(p) > 450 or np.any(p[:, 0] > M) or np.any(p[:, 1] < M):
        raise ArithmeticError("outside the cross-arm branch")
    if len(p):
        i, j = p[:, 0], 2 * M - p[:, 1]
        # Retain one representative of each mirror pair. A self-mirror pair
        # contributes half its energy to the half-domain problem.
        keep = i <= j
        i, j = i[keep], j[keep]
        if 2 * len(i) - np.count_nonzero(i == j) != len(p):
            raise ArithmeticError("unpaired contact")
        vec = x[2 * M - j] - x[i]
        d = np.linalg.norm(vec, axis=1)
        n = vec / d[:, None]
        delta = multi.RADIUS - d
        stiff = multi.STIFF * np.where(i == j, 0.5, 1.0)
        f = stiff * delta**2
        J = jacobian(m, y, i, j)
        loads = np.zeros((M + 1, 3))
        np.add.at(loads, i, f[:, None] * n)
        np.add.at(loads, j, f[:, None] * n * SIGN)
        if fused:
            loads[0, 0] += m.force[0, 0]
            np.cumsum(loads, axis=0, out=loads)
            r, K = native.assemble(m, q, loads)
            if m.reduced:
                r -= np.einsum("kij,ki->j", J, f[:, None] * n)
        elif m.reduced:
            local = m.force + np.cumsum(loads, axis=0)[m.indices]
            _, r, K = m.assemble(q, m.force, np.zeros(3), local)
            r -= np.einsum("kij,ki->j", J, f[:, None] * n)
        else:
            local = m.force + np.cumsum(loads, axis=0)[m.indices]
            _, r, K = m.assemble(q, local, np.zeros(3))
    else:
        _, r, K = m.assemble(q, m.force, np.zeros(3))
        f = np.zeros(0)
    t = r[-1]
    r[m.fixed] = 0
    if hasattr(m, "adapt"):
        r[m.omit] = 0
    err = abs(r).max()
    if err < 3e-10:
        # Return a force for each original pair, including reflected ones.
        if len(p):
            v = x[p[:, 1]] - x[p[:, 0]]
            f = multi.STIFF * (multi.RADIUS - np.linalg.norm(v, axis=1)) ** 2
        return x, p, f, t, err, None
    if len(p):
        H = (2 * stiff * delta + f / d)[:, None, None] * n[:, :, None] * n[
            :, None, :
        ] - (f / d)[:, None, None] * np.eye(3)
        # A chord spanning equal arc lengths on both arms has no z increment.
        keep = np.ones((len(i), 3), dtype=bool)
        keep[:, 2] = i != j
        G = J[keep]
        U = (H @ J)[keep]
        solve = native.solve if getattr(m, "condensation", False) else inv
        Z = solve(m, K, np.column_stack((-r, G.T)))
        dq = Z[:, 0] - Z[:, 1:] @ np.linalg.solve(
            np.eye(len(G)) + U @ Z[:, 1:], U @ Z[:, 0]
        )
    else:
        old = m.fixed
        try:
            if hasattr(m, "adapt"):
                m.fixed = m.active
            dq = inv(m, K, -r)
        finally:
            m.fixed = old
    return x, p, f, t, err, dq


def advance(m, history, target):
    a, q0 = history[-2]
    b, q1 = history[-1]
    q = q1 + (target - b) / (b - a) * (q1 - q0)
    q[-1] = np.pi * target
    if hasattr(m, "adapt"):
        m.adapt(m, q)
    try:
        if hasattr(m, "fast"):
            result = m.fast(m, q)
            if result is not None:
                state, *output = result
                history.append((target, state))
                return expand(m, state), *output
        for it in range(40):
            x, p, f, t, err, dq = evaluate(m, q)
            if dq is None:
                history.append((target, q))
                return expand(m, q), x, p, f, t, err, it
            if abs(dq).max() > 1.0:
                raise ArithmeticError("step")
            q += dq
        raise ArithmeticError(err)
    except (ArithmeticError, np.linalg.LinAlgError):
        if target - b < 1e-5:
            raise
        advance(m, history, (b + target) / 2)
        return advance(m, history, target)
