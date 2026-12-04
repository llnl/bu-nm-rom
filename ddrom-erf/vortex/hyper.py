"""Patch-local QDEIM for the nonlinear part of conservative momentum fluxes."""

import ctypes as ct
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from scipy.linalg import qr
from reduction import TRAIN, Model
from vortex import ROOT, WIND, GAMMA, SOUND, DT, DX, initial, integrate, average, flux


def corrections(q, wind):
    d = q[0] - 1
    p = (q[0] ** GAMMA - 1) / GAMMA - d
    fields = []
    for a in range(2):
        h = average(d, a)
        linear = q[a + 1] - wind[a] - wind[a] * h
        for b in range(2):
            f = flux(linear / (1 + h), average(q[b + 1], a), b) - flux(
                linear, wind[b], b
            )
            if a == b:
                f += np.roll(p, 1, a)
            fields.append(f)
    return np.array(fields)


def collateral():
    gram = np.zeros((64, 64))
    for i, (r, beta, u, v) in enumerate(TRAIN):
        q = initial(48, [(9.3 + i * 0.41, 13.7 - i * 0.37, r, beta)], (u, v))
        for state in integrate(q, 48):
            data = (
                corrections(state, (u, v))
                .reshape(4, 6, 8, 6, 8)
                .transpose(0, 1, 3, 2, 4)
                .reshape(-1, 64)
            )
            gram += data.T @ data
    return np.linalg.eigh(gram)[1][:, ::-1]


def qdeim(modes, k):
    # libROM QDEIM (square case), NM-ROM's precomputed gappy reconstruction.
    U = modes[:, :k]
    idx = np.sort(qr(U.T, pivoting=True, mode="economic")[2][:k])
    W = U @ np.linalg.pinv(U[idx])
    np.testing.assert_allclose(W @ U[idx], U, atol=1e-12)
    missing = np.setdiff1d(np.arange(64), idx)
    return np.r_[idx, missing].astype(np.int32), np.ascontiguousarray(W[missing].T)


def compile_kernel(parallel=True):
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "flux.dylib"
        subprocess.run(
            [
                "clang++",
                *(["-DPARALLEL"] if parallel else []),
                "-std=c++17",
                "-O3",
                "-ffp-contract=fast",
                "-dynamiclib",
                str(ROOT / "sample.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        func = ct.CDLL(str(lib)).evaluate
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    func.argtypes = [
        ct.c_int,
        ct.c_int,
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        array,
        array,
        array,
        array,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
    ]
    func.restype = ct.c_int
    return func


class Sampled(Model):
    def __init__(self, basis, rank, n, modes, k, kernel, tol=0.0):
        if (
            n not in (48, 256, 512, 1024, 2048)
            or basis.shape[0] != 192
            or not 1 <= k <= 64
            or tol < 0
        ):
            raise ValueError(
                "Expected supported grid, 8x8 patches, 1..64 samples and nonnegative cutoff"
            )
        super().__init__(basis, rank, n)
        self.k = k
        self.idx, self.W = qdeim(modes, k)
        self.kernel, self.tol = kernel, tol
        self.work = np.empty((6, n, n))
        self.delta = np.empty((3, n, n))
        self.active = []

    def rhs(self, z):
        q = self.decode(z)
        self.active.append(
            self.kernel(
                q.shape[-1],
                self.k,
                self.idx,
                self.W,
                q,
                self.work,
                self.delta,
                *WIND,
                GAMMA,
                -DT * SOUND / DX,
                self.tol,
            )
        )
        return self.project(self.delta)


class Accelerated(Sampled):
    """Use the system Accelerate BLAS for the same dense basis products on macOS."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gemm = ct.CDLL(
            "/System/Library/Frameworks/Accelerate.framework/Accelerate"
        ).cblas_dgemm
        a = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
        self.gemm.argtypes = [ct.c_int] * 6 + [
            ct.c_double,
            a,
            ct.c_int,
            a,
            ct.c_int,
            ct.c_double,
            a,
            ct.c_int,
        ]
        self.gemm.restype = None
        self.decoder = self.basis.T.copy()

    def multiply(self, x, b):
        x = np.ascontiguousarray(x, dtype=np.float64)
        m, k = x.shape
        if k != b.shape[0]:
            raise ValueError("Incompatible basis dimensions")
        n = b.shape[1]
        y = np.empty((m, n))
        self.gemm(101, 111, 111, m, n, k, 1.0, x, k, b, n, 0.0, y, n)
        return y

    def project(self, q):
        from reduction import patches

        return self.multiply(patches(q, self.side), self.basis)

    def decode(self, z):
        b, s = self.count, self.side
        fields = self.multiply(z, self.decoder).reshape(b, b, 3, s, s)
        q = fields.transpose(2, 0, 3, 1, 4).reshape(3, b * s, b * s)
        q += self.background
        return q
