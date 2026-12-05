"""Smooth finite-range contact between nonlocal quadrature sites on a framed rod."""

import numpy as np
from scipy.spatial import cKDTree
from branch import model, inv
from rod import centerline, DS, N
from contact import D

STRIDE = 16
RADIUS = D + 0.004
STIFF = 6e5


def pairs(x):
    i, j = cKDTree(x[::STRIDE]).query_pairs(RADIUS, output_type="ndarray").T * STRIDE
    keep = j - i >= round(0.5 / DS)
    return np.column_stack((i[keep], j[keep]))


def derivatives(m, y, p):
    # Map increments of the angular coordinates to the vector joining two sites.
    a, b, _ = ((y[:-1] + y[1:]) / 2).T
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    dv = np.zeros((len(a), 3, 3))
    dv[:, 0, 0] = -sa * cb
    dv[:, 1, 0] = ca * cb
    dv[:, 0, 1] = -ca * sb
    dv[:, 1, 1] = -sa * sb
    dv[:, 2, 1] = cb
    dv *= DS * 0.5
    i, j = p.T
    if m.reduced:
        h = m.np // 2
        v = dv.reshape(m.np, N, 3, 3)
        blocks = np.concatenate(
            [v[:h] @ (m.A[1:] + m.A[:-1]), v[h:] @ (m.mirror[1:] + m.mirror[:-1])]
        )
        edges = blocks.reshape(m.np, N // STRIDE, STRIDE, 3, m.width).sum(2)
        ids = np.arange(0, len(a), STRIDE)
        mask = ((ids >= i[:, None]) & (ids < j[:, None])).reshape(len(i), m.np, -1)
        w = np.einsum("kpt,ptij->kipj", mask, edges)
        w[:, :, 1:, :3] += w[:, :, :-1, -3:]
        out = np.concatenate(
            (w[:, :, :, :-3].reshape(len(i), 3, -1), w[:, :, -1, -3:]), axis=2
        ).reshape(-1, m.nd)
    else:
        U = np.zeros((len(p), 3, len(y), 3))
        for u, (left, r) in zip(U, p):
            v = dv[left:r].transpose(1, 0, 2)
            u[:, left:r] += v
            u[:, left + 1 : r + 1] += v
        out = U.reshape(-1, m.nd)
    out[:, m.fixed] = 0
    return out.reshape(len(p), 3, -1)


def evaluate(m, q, linear=True):
    y = m.recover(q)
    if not np.all(np.isfinite(y)) or np.max(abs(y[:, 1])) > 1.565:
        raise ArithmeticError("angle chart")
    x = centerline(y)
    p = pairs(x)
    if len(p) > 450:
        raise ArithmeticError("too many trial contacts")
    if len(p):
        i, j = p.T
        vec = x[j] - x[i]
        d = np.linalg.norm(vec, axis=1)
        n = vec / d[:, None]
        overlap = RADIUS - d
        f = STIFF * overlap**2
        J = derivatives(m, y, p)
        loads = np.zeros_like(x)
        np.add.at(loads, i, f[:, None] * n)
        np.add.at(loads, j, -f[:, None] * n)
        internal = np.cumsum(loads, axis=0)[m.indices]
        E, r, K = m.assemble(q, m.force + internal, np.zeros(3))
        if m.reduced:
            E, r, _ = m.assemble(q, m.force, np.zeros(3))
            r -= np.einsum("kij,ki->j", J, f[:, None] * n)
        H = (2 * STIFF * overlap + f / d)[:, None, None] * n[:, :, None] * n[
            :, None, :
        ] - (f / d)[:, None, None] * np.eye(3)
    else:
        E, r, K = m.assemble(q, m.force, np.zeros(3))
        f = np.zeros(0)
    t = r[-1]
    r[m.fixed] = 0.0
    err = np.max(abs(r))
    if not linear or err < 1.0e-9:
        return x, p, f, t, err, None
    if len(p):
        # Apply the Woodbury update for the coupled pair forces.
        G = J.reshape(-1, m.nd)
        U = (H @ J).reshape(-1, m.nd)
        Z = inv(m, K, np.column_stack((-r, G.T)))
        dq = Z[:, 0] - Z[:, 1:] @ np.linalg.solve(
            np.eye(len(G)) + U @ Z[:, 1:], U @ Z[:, 0]
        )
    else:
        dq = inv(m, K, -r)
    return x, p, f, t, err, dq


def solve(m, q, turn, verbose=False):
    q = q.copy()
    q[-1] = 2 * np.pi * turn
    for it in range(40):
        x, p, f, t, err, dq = evaluate(m, q)
        if verbose:
            print("iter", it, round(err, 10), len(p), round(f.sum(), 4), flush=True)
        if err < 1.0e-9:
            return q, x, p, f, t, err, it
        if abs(dq).max() > 1.0:
            raise ArithmeticError("step")
        q += dq
        # Remove antisymmetric drift, then check the entire free residual next iteration.
        ids = np.arange(0, m.nd, m.stride)[:, None] + np.arange(3)
        q[ids] = 0.5 * (q[ids] + q[ids[::-1]] * [1, -1, -1] + [0, 0, q[-1]])
        if m.reduced:
            c = m.ids[:, 3:-3]
            q[c] = 0.5 * (q[c] + q[c[::-1]])
    raise ArithmeticError(err)


def start(red):
    m = model(red)
    m.fixed = np.r_[m.fixed, m.nd - 1]
    data = np.load("start.npz")
    q = data["sampled_q" if red else "full_q"]
    return m, list(q)


def advance(m, history, target):
    a, q0 = history[-2]
    b, q1 = history[-1]
    try:
        state = solve(m, q1 + (target - b) / (b - a) * (q1 - q0), target)
    except (ArithmeticError, np.linalg.LinAlgError):
        if target - b < 1e-5:
            raise
        advance(m, history, (b + target) / 2)
        return advance(m, history, target)
    history.append((target, state[0]))
    return state
