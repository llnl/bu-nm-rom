"""Compress the frozen nine-cell basis with complex POD and unit-cell correctors."""

import numpy as np

from hyper import fit
from tissue import (
    B,
    C,
    I,
    Q,
    X,
    area,
    corners,
    dofs,
    edges,
    lam,
    lift,
    m,
    s,
    training,
    tri,
)


def z(v):
    return v[..., ::2] + 1j * v[..., 1::2]


def real(A):
    out = np.empty((A.shape[0] * 2, A.shape[1] * 2))
    out[::2, ::2] = out[1::2, 1::2] = A.real
    out[1::2, ::2] = A.imag
    out[::2, 1::2] = -A.imag
    return out


def periodic():
    # Tangent correctors on one cell for three macroscopic strain components and pressure.
    H = np.eye(4) - C + (lam + 1) * np.outer(I, I)
    K = np.zeros_like(Q)
    for ids, L, w in zip(dofs(tri), B, area):
        K[np.ix_(ids, ids)] += w * (L.T @ H @ L)
    ids = np.arange(len(X))
    ids[edges[2, 1:-1]] = ids[edges[0, 1:-1]]
    ids[edges[3, 1:-1]] = ids[edges[1, 1:-1]]
    ids[::s][:4] = 0
    _, ii = np.unique(ids, return_inverse=True)
    Z = np.kron(np.eye(ii.max() + 1)[ii, 1:], np.eye(2))
    load = np.empty((X.size, 4))
    load[:, 3] = Q @ X.ravel()
    # Uniform affine fields.
    load[:, :3] = -K @ np.column_stack(
        [(X * [1, 0]).ravel(), (X * [0, 1]).ravel(), (X[:, ::-1]).ravel()]
    )
    A = Z @ np.linalg.solve(Z.T @ K @ Z, Z.T @ load)
    return A, K


def compressed(T, samples, e, r):
    A, _ = periodic()
    U = np.vstack(samples).reshape(-1, X.size)
    U = (U @ np.linalg.pinv(T).T) @ T.T
    off = z(U - U[:, corners] @ lift.T)
    C0 = z(A.T)
    out = np.zeros((len(X), 4 + 4 * e + r), dtype=complex)
    out[:, :4] = lift[::2, ::2]
    for j in range(2):
        ids = edges[j::2, 1:-1]
        w = off[:, ids].reshape(-1, 5)
        P = C0[:, ids[0]]
        P /= np.linalg.norm(P, axis=1)[:, None]
        V = np.linalg.svd(np.vstack([w, P * 100]), full_matrices=False)[2][:e].T
        for h, ind in enumerate(ids):
            start = 4 + (j + 2 * h) * e
            out[ind, start : start + e] = V
    # Compression of the boundary fit and local interior residual.
    Q = np.hstack(
        [
            off[:, edges[j, 1:-1]]
            @ out[edges[j, 1:-1], 4 + j * e : 4 + (j + 1) * e].conj()
            for j in range(4)
        ]
    )
    QQ = np.hstack(
        [
            C0[:, edges[j, 1:-1]]
            @ out[edges[j, 1:-1], 4 + j * e : 4 + (j + 1) * e].conj()
            for j in range(4)
        ]
    )
    ext = np.linalg.lstsq(Q, off[:, m:], rcond=1.0e-5)[0]
    out[m:, 4 : 4 + 4 * e] = ext.T
    Z = off[:, m:] - Q @ ext
    L = C0[:, m:] - QQ @ ext
    D = z(T[2 * m :, 28:].T)
    L = L / np.linalg.norm(L, axis=1)[:, None]
    out[m:, -r:] = np.linalg.svd(
        np.vstack([Z, L * 5, D[:6] * 0.01]), full_matrices=False
    )[2][:r].T
    return real(out)


def build():
    # Replay only the original 28 nine-cell problems. Leaf fields are never accessed.
    samples = training()
    T = np.load("frozen.npz")["T"]
    basis = compressed(T, samples, 3, 16)
    ids, w = fit(samples, basis, 112)
    assert basis.shape == (192, 64) and len(ids) == 112 and np.min(w) > 0
    np.savez("rotation_basis.npz", T=basis, ids=ids, weights=w)


if __name__ == "__main__":
    build()
