"""2D Boussinesq density current, full grid and patchwise Galerkin projection.
Use prepare.py to fit the bases and generate the reference.
"""

import numpy as np
from scipy.fft import dstn, idstn
from pathlib import Path

H, DT = 50.0, 0.5
NZ, K, G, T0 = 128, 75.0, 9.81, 300.0
BLOCK = 8


def inverse_laplacian(nx):
    # Sine transform on cell centers, zero streamfunction on all walls.
    def eig(n):
        return -4 * np.sin(np.pi * np.arange(1, n + 1) / (2 * n)) ** 2 / H**2

    return 1 / (eig(NZ)[:, None] + eig(nx)[None, :])


def start(nx, cold, radius):
    x, z = np.meshgrid((np.arange(nx) + 0.5) * H, (np.arange(NZ) + 0.5) * H)
    r = np.minimum(1, np.hypot(x / radius, (z - 3000) / 2000))
    return np.stack((-cold * 0.5 * (1 + np.cos(np.pi * r)), np.zeros_like(x)))


def rhs(q, inv):
    # q = potential temperature anomaly and curl (w_x - u_z).
    psi = idstn(dstn(q[1]) * inv)
    a = np.empty((3, NZ + 2, q.shape[2] + 2))
    a[:2, 1:-1, 1:-1] = q
    a[2, 1:-1, 1:-1] = psi
    a[:, 0, 1:-1] = -a[:, 1, 1:-1]
    a[:, -1, 1:-1] = -a[:, -2, 1:-1]
    a[0, 0, 1:-1] = q[0, 0]
    a[0, -1, 1:-1] = q[0, -1]
    a[:, :, 0] = -a[:, :, 1]
    a[:, :, -1] = -a[:, :, -2]
    a[0, :, 0] = a[0, :, 1]
    a[0, :, -1] = a[0, :, -2]
    # Corner streamfunction gives exactly divergence-free face velocities.
    p = a[2]
    c = (p[:-1, :-1] + p[:-1, 1:] + p[1:, :-1] + p[1:, 1:]) * 0.25
    u = (c[:-1] - c[1:]) / H
    w = (c[:, 1:] - c[:, :-1]) / H
    f = a[:2, 1:-1]
    v = a[:2, :, 1:-1]
    fx = (0.5 * u - K / H) * f[:, :, 1:] + (0.5 * u + K / H) * f[:, :, :-1]
    fz = (0.5 * w - K / H) * v[:, 1:] + (0.5 * w + K / H) * v[:, :-1]
    out = (fx[:, :, :-1] - fx[:, :, 1:] + fz[:, :-1] - fz[:, 1:]) / H
    out[1] += G / (2 * H * T0) * (f[0, :, 2:] - f[0, :, :-2])
    return out


def patches(q):
    return q.reshape(2, NZ // 8, 8, -1, 8).transpose(0, 1, 3, 2, 4).reshape(2, -1, 64)


def front(x):
    # Rightmost -1 K contour in the bottom 500 m, linearly interpolated.
    m = x[:10].min(axis=0)
    ix = np.flatnonzero(m <= -1)
    if not len(ix):
        return np.nan
    j = ix[-1]
    if j == len(m) - 1:
        return H * len(m)
    return H * (j + 0.5 + (-1 - m[j]) / (m[j + 1] - m[j]))


def compare(full, reduced):
    err = np.linalg.norm(reduced - full, axis=(1, 2)) / np.linalg.norm(
        full, axis=(1, 2)
    )
    drift = np.max(abs(reduced.sum((1, 2)) / full[0].sum() - 1))
    return dict(
        relative_error=err[-1],
        max_error=err.max(),
        full_front_m=front(full[-1]),
        reduced_front_m=front(reduced[-1]),
        anomaly_integral_drift=drift,
        full_min_K=full[-1].min(),
        reduced_min_K=reduced[-1].min(),
    )


here = Path(__file__).resolve().parent


def trajectory(nx, cold, radius, end):
    """Yield state and derivative at 5 s intervals using SSPRK3."""
    q = start(nx, cold, radius)
    inv = inverse_laplacian(nx)
    last = int(end / DT)
    for i in range(last + 1):
        f = rhs(q, inv)
        if i % 10 == 0:
            if not np.isfinite(q).all():
                raise ValueError(f"Instability at step {i}")
            yield q, f
        if i == last:
            break
        b = q + DT * f
        b = 0.75 * q + 0.25 * (b + DT * rhs(b, inv))
        q = (q + 2 * (b + DT * rhs(b, inv))) / 3
