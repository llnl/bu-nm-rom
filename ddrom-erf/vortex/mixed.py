"""Conservative, patch-local switching for mixtures of small and large cores."""

import ctypes as ct
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from hyper import qdeim
from reduction import patches
from multiscale import SMOOTH_LIMIT
from vortex import ROOT, WIND, GAMMA, DT, DX, SOUND


def build_mixed():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "mixed.dylib"
        subprocess.run(
            [
                "clang++",
                "-DPARALLEL",
                "-std=c++17",
                "-O3",
                "-ffp-contract=fast",
                "-dynamiclib",
                str(ROOT / "sample.cpp"),
                "-o",
                str(path),
            ],
            check=True,
        )
        f = ct.CDLL(str(path)).mixed
    a = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    i = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = [ct.c_int, i, i, a, i, a, a, a, a] + [ct.c_double] * 4
    f.restype = None
    return f


class Mixed:
    """Reference implementation for mixed scales, with full-grid stage storage."""

    def __init__(self, bank, n, kernel):
        if n not in (48, 256):
            raise ValueError("Mixed tests use 48 or 256 cells per side")
        self.n = n
        self.kernel = kernel
        self.bg = np.array([1.0, *WIND])[:, None, None]
        self.V = bank.smooth[0][:, :64].copy()
        self.S = bank.sharp[0][:, :160].copy()
        self.sampling = (*qdeim(bank.smooth[1], 28), *qdeim(bank.sharp[1], 60))
        self.work = np.empty((6, n, n))
        self.delta = np.empty((3, n, n))

    def classify(self, X):
        b = self.n // 8
        d = X - (X @ self.V) @ self.V.T
        residual = np.linalg.norm(d, axis=1)
        signal = np.linalg.norm(X, axis=1)
        cores = (residual > SMOOTH_LIMIT * signal.max()).reshape(b, b)
        # Include a moving buffer so a vortex can cross into a smooth patch.
        mask = np.logical_or.reduce(
            [np.roll(cores, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        ).ravel()
        return np.where(mask, 160, np.where(signal < 0.0003, 3, 64)).astype(np.int32)

    def solve(self, q, steps):
        b = self.n // 8
        if q.shape != (3, self.n, self.n):
            raise ValueError("Unexpected grid")
        X = patches(q - self.bg, 8)
        history = []
        ranks = []
        for t in range(steps + 1):
            if t % 4 == 0:
                rank = self.classify(X)
                mask = (rank == 160).astype(np.int32)
                groups = [
                    (np.flatnonzero(rank == r), V)
                    for r, V in [(3, self.V[:, :3]), (64, self.V), (160, self.S)]
                    if np.any(rank == r)
                ]
            ranks.append(rank)

            def project(Y):
                return [(Y[idx] @ V) for idx, V in groups]

            def reconstruct(z):
                flat = np.empty((b * b, 192))
                for (idx, V), a in zip(groups, z):
                    flat[idx] = a @ V.T
                return flat

            def grid(flat):
                return (
                    flat.reshape(b, b, 3, 8, 8)
                    .transpose(2, 0, 3, 1, 4)
                    .reshape(3, self.n, self.n)
                    + self.bg
                )

            base = project(X)
            state = grid(reconstruct(base))
            history.append(state)
            if t == steps:
                break
            for divisor in (3, 2, 1):
                self.kernel(
                    self.n,
                    mask,
                    *self.sampling,
                    state,
                    self.work,
                    self.delta,
                    *WIND,
                    GAMMA,
                    -DT * SOUND / DX,
                )
                inc = project(patches(self.delta, 8))
                X = reconstruct([a + v / divisor for a, v in zip(base, inc)])
                if divisor != 1:
                    state = grid(X)
        self.ranks = np.array(ranks).reshape(-1, b, b)
        return np.array(history)
