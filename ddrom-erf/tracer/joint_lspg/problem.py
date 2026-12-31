"""ERF scalar tracer tests. Arrays are (output, x, z), FP64, periodic in x."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from numba import njit
from scipy import fft

from .training import DT, DX

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"

PLUMES = (
    (5.0, 2.7, 2.7, 1.0),
    (20.3, 6.4, 2.5, 0.81),
    (28.5, 10.2, 2.9, 0.95),
    (10.3, 13.8, 3.0, 0.86),
    (19.7, 17.7, 2.6, 0.93),
    (4.2, 21.6, 2.3, 0.78),
    (25.2, 25.7, 2.8, 1.0),
    (13.1, 29.4, 2.6, 0.88),
)


# Same CSR stencil and wind law as tracer/demo.py, independent of its trainer.
STENCIL = [
    (shift, coefficient / (6 * DX))
    for shift, coefficient in [(2, 1), (1, -6), (0, 3), (-1, 2)]
]


def wind_profile(z, speed):
    return speed * np.log1p(z / 0.1) / np.log1p(80 / 0.1)


def transport(n, speed):
    """Periodic third-order upwind flux divergence in x, one wind per height."""
    z = (np.arange(n) + 0.5) * DX
    wind = wind_profile(z, speed)
    identity = sp.eye(n, format="csr")
    i = np.arange(n)
    derivative = sum(weight * identity[(i - shift) % n] for shift, weight in STENCIL)
    return sp.kron(-derivative, sp.diags(wind), format="csr")


@dataclass(frozen=True)
class Case:
    name: str
    n: int
    steps: int
    stride: int

    @property
    def length(self):
        return self.n * DX

    @property
    def frames(self):
        return self.steps // self.stride + 1

    @property
    def times(self):
        return np.arange(self.frames) * DT * self.stride

    def field(self, n=None, t=0.0):
        n = n or self.n
        x = (np.arange(n) + 0.5) * self.length / n
        shifted = x[:, None] - wind_profile(x, 8.0) * t
        plumes = [(4.0, 4.0, 2.0, 1.0)] if self.name == "single" else PLUMES
        out = np.zeros((n, n))
        for xc, zc, r, a in plumes:
            delta = (shifted - xc + self.length / 2) % self.length - self.length / 2
            radial = np.hypot(delta, x - zc)
            out += (0.25 * a) * (1 + np.cos(np.pi * np.minimum(radial / r, 1.0)))
        return out


CASES = {
    s.name: s
    for s in [
        Case("single", 64, 80, 1),
        Case("eight", 256, 80, 1),
        Case("long", 256, 800, 4),
    ]
}


def norm(a):
    return np.sqrt(np.sum(np.square(a)))


def relative(a, b):
    return float(norm(a - b) / norm(b))


def stages(u, dt_rhs):
    a = u + dt_rhs(u) / 3
    b = u + dt_rhs(a) / 2
    return a, b, u + dt_rhs(b)


class Native:
    """Original monolithic CSR stencil and RK3 at the native resolution."""

    def __init__(self, case):
        self.case = case
        self.A = transport(case.n, 8)
        self.dofs = case.n**2

    def run(self, initial):
        s = self.case
        y = np.empty((s.frames, s.n, s.n))
        u = initial.ravel().copy()
        y[0] = initial
        for i in range(1, s.steps + 1):
            a = u + (DT / 3) * (self.A @ u)
            b = u + (DT / 2) * (self.A @ a)
            u = u + DT * (self.A @ b)
            if i % s.stride == 0:
                y[i // s.stride] = u.reshape(s.n, s.n)
        return y


def transfer(n, target, periodic, degree):
    """Local Lagrange interpolation of centered grid values. One-sided at z walls."""
    x = (np.arange(target) + 0.5) * n / target - 0.5
    left = np.floor(x).astype(int) - (degree - 1) // 2
    if not periodic:
        left = left.clip(0, n - degree - 1)
    cells = left[:, None] + np.arange(degree + 1)
    w = np.ones_like(cells, dtype=float)
    for i in range(degree + 1):
        for j in range(degree + 1):
            if i != j:
                w[:, i] *= (x - cells[:, j]) / (i - j)
    A = sp.csr_matrix(
        (w.ravel(), (cells % n).ravel(), np.arange(target + 1) * (degree + 1)),
        shape=(target, n),
    )
    A.eliminate_zeros()
    return A


@njit
def interpolate(values, ix, wx, iz, wz):
    """Two separable local interpolations. Work scales linearly with output size."""
    k = wx.shape[1]
    target = len(wx)
    n = values.shape[-1]
    result = np.empty((len(values), target, target))
    tmp = np.empty((n, target))
    for t in range(len(values)):
        for x in range(n):
            for z in range(target):
                v = 0.0
                for j in range(k):
                    v += wz[z, j] * values[t, iz[z, j], x]
                tmp[x, z] = v
        for x in range(target):
            for z in range(target):
                result[t, x, z] = wx[x, 0] * tmp[ix[x, 0], z]
            for j in range(1, k):
                for z in range(target):
                    result[t, x, z] += wx[x, j] * tmp[ix[x, j], z]
    return result


def index_weights(matrix, k):
    idx = np.zeros((matrix.shape[0], k), int)
    w = np.zeros((matrix.shape[0], k))
    for i, (lo, hi) in enumerate(zip(matrix.indptr, matrix.indptr[1:])):
        idx[i, : hi - lo] = matrix.indices[lo:hi]
        w[i, : hi - lo] = matrix.data[lo:hi]
    return idx, w


class Fourier:
    """All modes of the original RK3 stencil. No truncation or learned parameters."""

    def __init__(self, case, n, mult=1, degree=3):
        self.s, self.n, self.mult, self.dofs = case, n, mult, n * n
        x = (np.arange(n) + 0.5) * case.length / n
        wind = wind_profile(x, 8.0)
        q = np.exp(-2j * np.pi * np.fft.rfftfreq(n))
        h = (
            -DT
            * mult
            * n
            / (6 * case.length)
            * wind[:, None]
            * (q * q - 6 * q + 3 + 2 * q.conj())
        )
        step = 1 + h * (1 + 0.5 * h * (1 + h / 3))
        if np.max(abs(step)) > 1 + 1.0e-12 or case.steps % mult:
            raise ValueError("Unstable or nonintegral control")
        self.stride = max(case.stride, mult)
        if self.stride % mult or self.stride % case.stride:
            raise ValueError("Incompatible output schedule")
        self.increment = step ** (self.stride // mult)
        if n != case.n:
            self.xmap = transfer(n, case.n, True, degree)
            self.zmap = transfer(n, case.n, False, degree)
            self.maps = (
                *index_weights(self.xmap, degree + 1),
                *index_weights(self.zmap, degree + 1),
            )
        self.nframes = case.steps // self.stride + 1

    def run(self, initial):
        c = self.s
        spec = np.empty((self.nframes, *self.increment.shape), np.complex128)
        spec[0] = fft.rfft(initial.T, axis=-1)
        for i in range(1, self.nframes):
            np.multiply(spec[i - 1], self.increment, out=spec[i])
        coarse = fft.irfft(spec, n=self.n, axis=-1, overwrite_x=True)
        if self.n == c.n:
            out = coarse.transpose(0, 2, 1).copy()
        else:
            out = interpolate(coarse, *self.maps)
        stride = self.stride // c.stride
        if stride == 1:
            return out
        values = np.empty((c.frames, c.n, c.n))
        values[::stride] = out
        for j in range(1, stride):
            a = j / stride
            values[j::stride] = (1 - a) * out[:-1] + a * out[1:]
        return values
