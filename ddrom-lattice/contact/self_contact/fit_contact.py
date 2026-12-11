"""Positive empirical quadrature from the isolated strut training paths."""

import numpy as np
from scipy.linalg import inv
from solid import arch, Solid, dofs, MU, LAM, OUT
from solve import train

PATH = OUT / "rows3_m2"
DEST = PATH / "optimized"


def gram(z, states):
    x, e, ijk = arch(2)
    b = Solid(x, e)
    edge = dofs(np.flatnonzero((ijk[:, 2] == 0) | (ijk[:, 2] == 24)))
    ii = np.setdiff1d(np.arange(b.nd), edge)
    V = np.zeros((b.nd, len(edge) + z["basis"].shape[1]))
    V[edge, : len(edge)] = np.eye(len(edge))
    V[ii] = np.column_stack((z["lift"], z["basis"]))
    D = np.einsum("eair,eqaj->eqijr", V.reshape(-1, 3, V.shape[1])[e], b.G).reshape(
        -1, 9, V.shape[1]
    )
    G = np.zeros((len(D), len(D)))
    for batch in np.array_split(states, 20):
        h = np.einsum(
            "seai,eqaj->seqij", batch.reshape(len(batch), -1, 3)[:, e], b.G
        ).reshape(len(batch), -1, 3, 3)
        F = h + np.eye(3)
        B = np.linalg.inv(F).swapaxes(-1, -2)
        P = MU * F + (LAM * np.log(np.linalg.det(F)) - MU)[:, :, None, None] * B
        a = np.einsum("sqi,qir->srq", P.reshape(len(batch), -1, 9), D)
        a /= np.linalg.norm(a, axis=(1, 2))[:, None, None]
        a = a.reshape(-1, len(D))
        G += a.T @ a
    return G


def rules(G, caps):
    # Exact least-squares deletion cost, with tiny Tikhonov regularization.
    G = G + np.eye(len(G)) * np.max(G.diagonal()) * 1e-13
    H = inv(G)
    H = 0.5 * (H + H.T)
    ids = np.arange(len(G))
    x = np.ones(len(ids))
    result = {}
    while len(ids) > min(caps):
        j = np.argmin(x * x / H.diagonal()) if x.min() >= 0 else np.argmin(x)
        v = H[:, j] / H[j, j]
        x = np.delete(x - x[j] * v, j)
        H = np.delete(np.delete(H - np.outer(v, H[j]), j, axis=0), j, axis=1)
        ids = np.delete(ids, j)
        if len(ids) in caps and x.min() > 0:
            w = np.zeros(len(G))
            w[ids] = np.linalg.solve(G[np.ix_(ids, ids)], G.sum(1)[ids])
            if w.min() < 0:
                continue
            print(
                len(ids), w.max(), np.sqrt((w - 1) @ G @ (w - 1) / G.sum()), flush=True
            )
            result[str(len(ids))] = w
    return result


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    states = []
    z = train(states=states)
    original = np.load(PATH / "basis.npz")
    for key in ("lift", "basis"):
        np.testing.assert_allclose(z[key], original[key], atol=1e-10)
    G = gram(original, np.array(states))
    np.savez(
        DEST / "rules.npz",
        **rules(G, [736, 704, 672, 640, 576, 512, 448, 384, 320, 256, 192])
    )
