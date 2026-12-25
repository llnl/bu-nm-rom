"""Fit one positive cubature rule per leaf cell using local pressure and boundary descriptors."""

from time import perf_counter

import numpy as np

from kernel import product
from leaf import geometry
from tissue import B, C, I, X, area, dofs, lam, training, tri


def descriptors(mask, p):
    y, x = np.where(mask)
    f = np.zeros(mask.shape)
    f[mask] = p
    near = np.stack(
        [
            np.roll(np.roll(f, dy, axis=0), dx, axis=1)[mask]
            for dy, dx in [(1, 0), (-1, 0), (0, 1), (0, -1)]
        ],
        1,
    )
    near[x == 0, 2] = 0
    near[x == mask.shape[1] - 1, 3] = 0
    near[y == 0, 0] = 0
    near[y == mask.shape[0] - 1, 1] = 0
    return np.column_stack(
        (p / 0.035, (near - p[:, None]) / 0.04, 0.65 * (near == 0), 1.3 * (x == 0))
    )


def gram_data(T):
    U = np.vstack(training()).reshape(-1, X.size)
    rng = np.random.default_rng(12)
    cases = [
        np.full(9, 0.005 + j * 0.02) if j < 5 else rng.uniform(0.002, 0.095, 9)
        for j in range(28)
    ]
    desc = np.vstack([descriptors(np.ones((3, 3), bool), p) for p in cases])
    G = B @ T[dofs(tri)]
    q = U @ np.linalg.pinv(T).T
    F = I + (q @ G.reshape(-1, T.shape[1]).T).reshape(len(q), -1, 4)
    D = F @ C
    J = (F * D).sum(2) / 2
    P = F + ((lam * np.log(J) - 1) / J)[:, :, None] * D
    A = np.einsum("cti,tij->ctj", P, G) * area[None, :, None]
    gram = A @ A.transpose(0, 2, 1)
    return desc, gram


def prune(H, count, checkpoints=()):
    # Each deletion is an exact unconstrained least-squares update for
    # the retained columns. Drop any negative weights before other points.
    n, t, _ = H.shape
    inv = np.linalg.inv(H)
    w = np.ones((n, t))
    used = np.zeros((n, t), bool)
    a = np.arange(n)
    saved = {}
    for step in range(t - count):
        diag = np.diagonal(inv, axis1=1, axis2=2)
        score = np.where(used, np.inf, w / np.sqrt(np.maximum(diag, 1.0e-30)))
        j = np.argmin(score, axis=1)
        col = inv[a, j, :].copy()
        d = col[a, j]
        w -= (w[a, j] / d)[:, None] * col
        inv -= (col / d[:, None])[:, :, None] * col[:, None, :]
        used[a, j] = True
        w[used] = 0
        if t - step - 1 in checkpoints:
            saved[t - step - 1] = positive(H, w.copy(), used)
    if checkpoints:
        return saved
    return positive(H, w, used)


def positive(H, w, used):
    # Refit negative weights using nonnegative least squares.
    for i in np.flatnonzero((w < 0).any(1)):
        from scipy.optimize import nnls

        R = np.linalg.cholesky(H[i]).T
        w[i, ~used[i]] = nnls(R[:, ~used[i]], R.sum(1))[0]
    return w


def generate(count=112, checkpoints=(), extra=None):
    t0 = perf_counter()
    d = np.load("rotation_basis.npz")
    desc, gram = gram_data(d["T"])
    mask, p, _ = geometry()
    x = descriptors(mask, p)
    # Each cell sees neighbors through pressure jumps, free faces and clamp status.
    dist = ((x[:, None, :] - desc[None, :, :]) ** 2).sum(2)
    weight = np.exp(-0.5 * (dist - dist.min(1)[:, None]) / 0.85**2)
    weight = 0.2 / len(desc) + 0.8 * weight / weight.sum(1)[:, None]
    weight = np.vstack((weight, np.full(len(desc), 1 / len(desc))))
    out = []
    for start in range(0, len(weight), 32):
        H = product(weight[start : start + 32], gram.reshape(len(gram), -1)).reshape(
            -1, 144, 144
        )
        if extra is not None:
            H += extra
        tr = np.trace(H, axis1=1, axis2=2)
        H += tr[:, None, None] * (
            np.outer(area, area) / (area @ area) + np.eye(144) * 1.0e-11
        )
        out.append(prune(H, count, checkpoints))
    if checkpoints:
        return {n: np.vstack([z[n] for z in out])[:-1] for n in checkpoints}
    w = np.vstack(out)
    pooled = w[-1]
    w = w[:-1]
    assert np.isfinite(w).all() and np.min(w) >= 0
    print(
        "Fit seconds",
        perf_counter() - t0,
        "unique supports",
        len(np.unique(w > 0, axis=0)),
        "samples",
        np.sum(w > 0, axis=1).min(),
        np.sum(w > 0, axis=1).max(),
        flush=True,
    )
    np.savez_compressed("cell_rules.npz", w=w, descriptors=x, pooled=pooled)
