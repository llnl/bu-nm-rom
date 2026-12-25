"""Refit cell-specific rules from the original small problems and one cell corrector."""

import numpy as np
from scipy.ndimage import distance_transform_cdt

from cellwise import descriptors, generate
from leaf import geometry
from periodic import periodic
from tissue import B, C, I, Q, X, area, dofs, lam, tri


def levels():
    mask, p, lobe = geometry()
    y, x = np.where(mask)
    edge = distance_transform_cdt(np.pad(mask, 1), metric="taxicab")[1:-1, 1:-1][mask]
    end = np.array([78, 70, 56])[abs(lobe)]
    d = descriptors(mask, p)
    jump = np.max(abs(d[:, 1:5]) * (d[:, 5:9] == 0), axis=1)
    high = (x < 10) | (edge == 1) | (x >= end - 5) | (jump > 0.4)
    medium = (x < 16) | (edge <= 3) | (p > 0.055) | (jump > 0.16)
    return np.where(high, 2, np.where(medium, 1, 0))


def weights(bank, counts):
    lv = levels()
    w = np.ones((len(lv), 144))
    for i, n in enumerate(counts):
        if n != 144:
            w[lv == i] = bank[str(n)][lv == i]
    return w


def expansion_gram():
    T = np.load("rotation_basis.npz")["T"]
    A, K = periodic()
    affine = np.column_stack(
        [(X * [1, 0]).ravel(), (X * [0, 1]).ravel(), X[:, ::-1].ravel()]
    )
    E = affine + A[:, :3]
    u = A[:, 3] + E @ np.linalg.solve(E.T @ K @ E, E.T @ (Q @ X.ravel() - K @ A[:, 3]))
    G = B @ T[dofs(tri)]
    grad = np.einsum("tij,j->ti", G, np.linalg.lstsq(T, u, rcond=None)[0])
    P = grad @ (np.eye(4) - C + (lam + 1) * np.outer(I, I))
    f = np.einsum("ti,tij->tj", P, G) * area[:, None]
    return f @ f.T


if __name__ == "__main__":
    bank = {
        str(k): v
        for k, v in generate(100, (100, 112, 128), 0.05**2 * expansion_gram()).items()
    }
    adaptive = weights(bank, (100, 112, 128))
    assert np.array_equal((adaptive > 0).sum(1), np.take([100, 112, 128], levels()))
    assert np.isfinite(adaptive).all() and adaptive.min() >= 0
    np.savez_compressed("density_rules.npz", adaptive=adaptive, levels=levels())
