"""Logarithmic non-inversion barrier on the eight corners of each Q1 brick."""

import ctypes as ct
import os
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from scipy import sparse

LIMIT = 0.01
START = 0.35 if os.environ.get("WOODPILE_GRID", "uniform2") == "uniform2" else 0.45


def start_for(n):
    """The four-pitch training coupon has its own valid 45% checkpoint."""
    if n == 4:
        return 0.45
    if n == 6 and os.environ.get("WOODPILE_GRID", "uniform2") == "uniform2":
        return 0.375
    return START


@lru_cache(None)
def kernel():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "guard.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-shared",
                "-fPIC",
                "-std=c99",
                str(Path(__file__).with_suffix(".c")),
                "-lm",
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ct.CDLL(str(path)).corners
    fn.argtypes = [ct.c_int] + [ct.c_void_p] * 4
    fn.restype = ct.c_double
    return fn


class Guard:
    def __init__(self, m):
        # The woodpile specimen imports its constitutive module from self_contact.
        from solid import E

        self.cells = np.ascontiguousarray(m.e, dtype=np.int32)
        self.fn = kernel()
        self.ref = None
        self.x = m.x
        self.ratios = np.empty(self.cells.shape)
        self.scan(m.x)
        self.ref = self.ratios.copy()
        assert np.min(abs(self.ref)) > 0
        # Independent of the empirical rule. Eight corner contributions per brick.
        self.scale = E * getattr(m, "full_weights", m.body.w).sum(1) / 8

    def scan(self, y):
        y = np.ascontiguousarray(y, dtype=np.float64)
        if y.shape != self.x.shape:
            raise ValueError("The deformation and reference meshes must match")
        return self.fn(
            len(self.cells),
            self.cells.ctypes.data,
            y.ctypes.data,
            self.ref.ctypes.data if self.ref is not None else None,
            self.ratios.ctypes.data,
        )

    def eval(self, u, derivatives=True):
        y = self.x + u.reshape(-1, 3)
        minimum = self.scan(y)
        if minimum >= LIMIT:
            return 0.0, None, None
        if not minimum > 0:
            return np.inf, None, None
        i, k = np.nonzero(self.ratios < LIMIT)
        z = self.ratios[i, k]
        d = z - LIMIT
        log = np.log(z / LIMIT)
        scale = self.scale[i]
        energy = -(scale * d**2) @ log
        if not derivatives:
            return energy, None, None
        nodes = self.cells[i[:, None], k[:, None] ^ np.array([0, 4, 2, 1])]
        edges = y[nodes[:, 1:]] - y[nodes[:, 0, None]]
        base = (
            np.cross(edges[:, [1, 2, 0]], edges[:, [2, 0, 1]])
            / self.ref[i, k, None, None]
        )
        grad = np.concatenate((-base.sum(1, keepdims=True), base), axis=1).reshape(
            -1, 12
        )
        dofs = (nodes[:, :, None] * 3 + np.arange(3)).reshape(-1, 12)
        D = sparse.csr_matrix(
            (grad.ravel(), dofs.ravel(), np.arange(len(i) + 1) * 12),
            shape=(len(i), y.size),
        )
        f = D.T @ (-scale * (2 * d * log + d * d / z))
        # Positive Gauss-Newton contribution for the search direction.
        second = scale * (-2 * log - 4 * d / z + (d / z) ** 2)
        K = (D.T @ (sparse.diags(second) @ D)).tocsr()
        return energy, f, K


def evaluate(model, u, depth, derivatives=True):
    if (
        not getattr(model, "guard_enabled", False)
        or depth <= model.height * start_for(model.n) + 1e-12
    ):
        return 0.0, None, None
    if not hasattr(model, "guard"):
        model.guard = Guard(model)
    return model.guard.eval(u, derivatives)
