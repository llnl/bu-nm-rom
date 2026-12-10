"""Positive empirical quadrature for the nonlinear part of the cell potential."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from scipy.linalg import block_diag, solve
from scipy.optimize import nnls
from model import Model, Material, E, NU, HERE, OUT
from benchmark import snapshots_for_training

ROOT = OUT / "hyper"
MU = E / (2 * (1 + NU))
LAM = 2 * MU * NU / (1 - 2 * NU)


@lru_cache(None)
def native():
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "sample.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-std=c99",
                "-fPIC",
                "-shared",
                str(HERE / "sample.c"),
                "-lm",
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ct.CDLL(str(lib)).correction
    p, d = ct.c_void_p, ct.c_double
    fn.argtypes = [ct.c_int] * 3 + [p, p, p, d, d, p, p, p]
    fn.restype = d
    return fn


class Rule:
    def __init__(self, mat, weights):
        w = np.asarray(weights, dtype=float)
        if (
            w.shape != (8 * len(mat.conn),)
            or not np.isfinite(w).all()
            or w.min() < 0
            or not np.any(w)
        ):
            raise ValueError("one nonnegative weight per Gauss point required")
        self.ids = np.flatnonzero(w)
        self.nodes = np.ascontiguousarray(mat.conn[self.ids // 8])
        self.grad = np.ascontiguousarray(mat.grad[self.ids % 8])
        self.w = w[self.ids] * mat.weight
        self.nd = mat.nd
        self.fn = native()

    def __call__(self, u):
        u = np.ascontiguousarray(u, dtype=float)
        if u.ndim != 2 or u.shape[1] != self.nd or len(u) > np.iinfo(np.int32).max:
            raise ValueError("invalid local field")
        force = np.zeros_like(u)
        j = ct.c_double()
        en = self.fn(
            len(u),
            self.nd,
            len(self.w),
            self.nodes.ctypes.data,
            self.grad.ctypes.data,
            self.w.ctypes.data,
            MU,
            LAM,
            u.ctypes.data,
            force.ctypes.data,
            ct.byref(j),
        )
        return en, force, j.value


class Hyper(Model):
    def __init__(self, g, cell, basis, weights):
        super().__init__(g, cell, basis)
        self.rule = Rule(self.material, weights)
        self.stiffness = [lift.T @ (cell.k @ lift) for _, _, lift in self.parts]

    def evaluate(self, a):
        residual = np.zeros(self.size)
        en, j = 0.0, np.inf
        for (idx, ids, lift), k in zip(self.parts, self.stiffness):
            q = a[ids]
            linear = q @ k.T
            corr, f, jmin = self.rule(q @ lift.T)
            en += corr + 0.5 * np.einsum("ij,ij->", q, linear)
            j = min(j, jmin)
            linear += f @ lift
            residual += np.bincount(ids.ravel(), linear.ravel(), minlength=self.size)
        return float(en), residual, j


def training_matrix(c, basis):
    """Pointwise projected nonlinear forces from eight-cell FEM snapshots."""
    face, bubble = basis
    mat = Material(c)
    u = snapshots_for_training(c).reshape(-1, len(c.x), 3)
    # Superpose rigid tilts to cover the larger specimen's lateral motion.
    from scipy.spatial.transform import Rotation
    from model import PITCH

    x = c.x * PITCH / c.resolution
    rot = Rotation.from_rotvec(
        [[0, 0.10, 0], [0, -0.10, 0], [0.10, 0, 0], [-0.10, 0, 0]]
    ).as_matrix()
    # Use a deterministic 1-in-5 subset of the 240 local snapshots for each tilt.
    u = np.concatenate([u] + [(u[4::5] + x) @ r.T - x for r in rot])
    # Include all plate coordinates so the same rule applies on every layer.
    T = block_diag(face, face, face, face, np.eye(c.face_size), np.eye(c.face_size))
    V = np.column_stack((c.H @ T, bubble))
    v = V.reshape(len(c.x), 3, -1)
    cols = []
    for nodes in mat.conn:
        H = np.einsum("sai,qaj->qsij", u[:, nodes], mat.grad)
        F = H + np.eye(3)
        L = np.log(np.linalg.det(F))
        tr = np.trace(H, axis1=-2, axis2=-1)
        P = (LAM * L - MU)[..., None, None] * np.linalg.inv(F).swapaxes(-1, -2)
        P += (MU - LAM * tr)[..., None, None] * np.eye(3) - MU * H.swapaxes(-1, -2)
        d = np.einsum("air,qaj->qijr", v[nodes], mat.grad)
        cols.append(P.reshape(8, len(u), 9) @ d.reshape(8, 9, -1))
    A = np.concatenate(cols).transpose(1, 2, 0) * mat.weight
    A /= np.linalg.norm(A.sum(axis=2), axis=1)[:, None, None]
    return A.reshape(-1, A.shape[-1])


def rules(A, counts):
    """Greedy positive least squares with a compact Gram factorization."""
    G = A.T @ A
    R = np.linalg.cholesky(G + np.eye(len(G)) * np.trace(G) * 1e-15 / len(G)).T
    b = R.sum(axis=1)
    residual = b.copy()
    chosen = []
    norm = np.linalg.norm(R, axis=0)
    for step in range(1, max(counts) + 1):
        score = (R.T @ residual) / norm
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
        w = np.linalg.lstsq(R[:, chosen], b, rcond=None)[0] if step < 4 else None
        if w is None:
            w = solve(G[np.ix_(chosen, chosen)], G[chosen].sum(axis=1), assume_a="pos")
        if w.min() < 0:
            w = nnls(R[:, chosen], b)[0]
        residual = b - R[:, chosen] @ w
        if step in counts:
            weights = np.zeros(len(G))
            weights[chosen] = w
            yield weights
