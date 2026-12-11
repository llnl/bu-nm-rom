import numpy as np
from scipy.linalg import solve_banded

from contact import gradient
from rod import DS, MOD, N, Rod, centerline

P = 64
L = P * N * DS
F = 3.0
B = 1.0
C = MOD[2]
K = np.sqrt(F + (np.pi / L) ** 2)
MC = 2 * K


def model(reduced):
    data = np.load("frozen.npz")
    rest = np.zeros((N * P + 1, 3))
    m = (
        Rod(rest, data["basis"], (data["ids"], data["weights"]))
        if reduced
        else Rod(rest)
    )
    # Measure local coordinates outward from the middle on both halves.
    # No end-to-end symmetry is imposed on the coefficients.
    if reduced:
        m.A, m.mirror = m.mirror, m.A
        m.B, m.B2 = m.B2, m.B
        m.G, m.G2 = m.G2, m.G
    m.stride = m.width - 3
    m.mid = (m.nd - 3) // 2
    m.fixed = np.array([0, 1, 2, m.mid + 1, m.nd - 3, m.nd - 2])
    m.force = np.broadcast_to([F, 0, 0], (len(m.w), 3))
    return m


def seed(m, short):
    s = np.arange(N * P + 1) * DS
    a = 2 * np.sqrt(short / L) * np.sin(np.pi * s / L)
    phi = a * np.cos(K * (s - L / 2))
    t = a * np.sin(K * (s - L / 2))
    y = np.column_stack((phi, t, MC * s / C))
    q = y.ravel()
    if m.reduced:
        q = np.zeros(m.nd)
        q[m.ids[:, :3]] = y[:-1:N]
        q[-3:] = y[-1]
        diff = y[:-1].reshape(P, N, 3)[:, 1:] - (m.A[1:-1] @ q[m.ids].T).transpose(
            2, 0, 1
        )
        q[m.ids[:, 3:-3]] = diff.reshape(P, -1) @ m.A[1:-1, :, 3:-3].reshape(
            -1, m.width - 6
        )
        q[m.ids[P // 2 :, 3:-3]] = diff[P // 2 :].reshape(P // 2, -1) @ m.mirror[
            1:-1, :, 3:-3
        ].reshape(-1, m.width - 6)
    q[m.fixed] = 0.0
    return q, MC


def inv(m, ab, rhs):
    b = m.width - 1
    for i in m.fixed:
        ab[:, i] = 0.0
        k = np.arange(min(b, i) + 1)
        ab[k, i - k] = 0.0
        ab[0, i] = 1.0
    rhs[m.fixed] = 0
    mat = np.empty((2 * b + 1, m.nd))
    mat[b:] = ab
    for i in range(1, b + 1):
        mat[b - i, :i] = 0.0
        mat[b - i, i:] = ab[i, :-i]
    return solve_banded(
        (b, b), mat, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False
    )


def solve(m, q, mom, short, verbose=False):
    q = q.copy()
    for it in range(30):
        val, R, A = m.assemble(q, m.force, np.array([0.0, 0.0, mom]))
        y = m.recover(q)
        x = centerline(y)
        c = L - x[-1, 0] - short
        phase = R[m.mid + 1]
        R[m.fixed] = 0.0
        err = max(abs(R).max(), abs(c))
        if verbose:
            print(it, err, mom, phase, y[:, 1].max(), q[m.mid])
        if err < 1.0e-9:
            return q, mom, it, phase
        g = gradient(m, y, [0, len(y) - 1], np.array([-1.0, 0.0, 0.0]))
        rhs = np.column_stack((-R, np.zeros(m.nd)))
        rhs[-1, 1] = 1.0
        z = inv(m, A, rhs)
        dm = (-c - g @ z[:, 0]) / (g @ z[:, 1])
        q += z[:, 0] + dm * z[:, 1]
        mom += dm
    raise ValueError(err)
