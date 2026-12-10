"""Static condensation of the reference stiffness and direct sampled gradients."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from scipy.linalg import solve
from scipy.sparse import vstack, csr_matrix
from model import Model, HERE, assemble, Factor
from hyper import Rule, MU, LAM


@lru_cache(None)
def kernels():
    with TemporaryDirectory() as directory:
        path = Path(directory) / "gradients.so"
        cmd = [
            "cc",
            "-O3",
            "-std=c99",
            "-fPIC",
            "-shared",
            str(HERE / "gradients.c"),
            "-lm",
            "-o",
            str(path),
        ]
        if sys.platform == "darwin":
            cmd.extend(["-framework", "Accelerate"])
        subprocess.run(cmd, check=True)
        lib = ct.CDLL(str(path))
    p, i, d = ct.c_void_p, ct.c_int, ct.c_double
    lib.stress.argtypes = [i, i, p, p, d, d, p]
    lib.stress.restype = d
    if sys.platform == "darwin":
        lib.multiply.argtypes = [i, i, i, p, p, p]
        lib.multiply.restype = None
    return lib


def multiply(a, b, out):
    if sys.platform != "darwin":
        np.matmul(a, b, out=out)
        return
    m, k = a.shape
    n = b.shape[1]
    if (
        b.shape[0] != k
        or out.shape != (m, n)
        or not all(x.flags.c_contiguous and x.dtype == np.float64 for x in (a, b, out))
        or not out.flags.writeable
    ):
        raise ValueError("invalid matrix product")
    kernels().multiply(m, n, k, a.ctypes.data, b.ctypes.data, out.ctypes.data)


class Condensed(Model):
    def __init__(self, g, cell, basis, weights):
        self.nb = basis[1].shape[1]
        if self.nb < 1 or np.any(basis[1][cell.faces]):
            raise ValueError("interior modes must vanish on all interfaces")
        super().__init__(g, cell, basis)
        self.rule = Rule(self.material, weights)
        self.lib = kernels()
        self.ops = []
        for idx, ids, lift in self.parts:
            v = lift.reshape(-1, 3, lift.shape[1])
            D = np.einsum("sair,saj->sijr", v[self.rule.nodes], self.rule.grad)
            D = np.ascontiguousarray(D.reshape(-1, ids.shape[1]))
            dt = np.ascontiguousarray(D.T)
            self.ops.append(
                (
                    ids,
                    D,
                    dt,
                    np.empty((len(D), len(ids))),
                    np.empty((ids.shape[1], len(ids))),
                )
            )

    def trace_factor(self, matrix):
        return Factor(matrix)

    def setup_solver(self, blocks):
        b = self.nb
        self.stiffness = [k for _, k in blocks]
        self.ncell = len(self.g.ids)
        n = self.size - b * self.ncell
        self.ntrace = n - len(self.fixed)
        # Harmonic lifts are stiffness-orthogonal to zero-trace bubbles.
        # Thus the Schur complement is exactly the trace block.
        kbb = blocks[0][1][-b:, -b:]
        parts = []
        for ids, k in blocks:
            if np.linalg.norm(k[:-b, -b:]) > 1e-11 * np.linalg.norm(
                k
            ) or not np.allclose(k[-b:, -b:], kbb):
                raise ValueError("non-orthogonal or inconsistent bubble block")
            parts.append((ids[:, :-b], k[:-b, :-b]))
        trace = self.free[: self.ntrace]
        K = assemble(n, parts)
        self.factor = self.trace_factor(K[trace][:, trace])
        self.coupling = vstack(
            [K[trace][:, self.fixed], csr_matrix((b * self.ncell, len(self.fixed)))],
            format="csr",
        )
        self.inverse = solve(kbb, np.eye(b), assume_a="pos")

    def lu(self, rhs):
        t = self.ntrace
        out = np.empty(len(self.free))
        out[:t] = self.factor(rhs[:t])
        out[t:] = (rhs[t:].reshape(-1, self.nb) @ self.inverse.T).ravel()
        return out

    def evaluate(self, a):
        if np.shape(a) != (self.size,):
            raise ValueError("expected one reduced state vector")
        residual = np.zeros(self.size)
        en, j = 0.0, np.inf
        for (ids, D, dt, H, y), k in zip(self.ops, self.stiffness):
            q = np.ascontiguousarray(a[ids].T, dtype=np.float64)
            multiply(D, q, H)
            minimum = ct.c_double()
            corr = self.lib.stress(
                len(ids),
                len(self.rule.w),
                H.ctypes.data,
                self.rule.w.ctypes.data,
                MU,
                LAM,
                ct.byref(minimum),
            )
            if not np.isfinite(corr):
                return np.inf, residual, minimum.value
            multiply(dt, H, y)
            linear = k @ q
            en += corr + 0.5 * np.einsum("ij,ij->", q, linear)
            j = min(j, minimum.value)
            y += linear
            residual += np.bincount(ids.ravel(), y.T.ravel(), minlength=self.size)
        return float(en), residual, j
