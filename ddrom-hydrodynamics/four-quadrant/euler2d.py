"""Cartesian DG(0) Euler fluxes and conservative subcell test equations."""

import numpy as np
from numba import njit

GAMMA = 1.4
# Rows SW, SE, NW, NE. Columns density, x velocity, y velocity, pressure.
CONFIG3 = np.array(
    [
        [0.138, 1.206, 1.206, 0.029],
        [0.5323, 0, 1.206, 0.3],
        [0.5323, 1.206, 0, 0.3],
        [1.5, 0, 0, 1.5],
    ]
)


def conserved(w):
    r, u, v, p = np.moveaxis(w, -1, 0)
    return np.stack(
        (r, r * u, r * v, p / (GAMMA - 1) + 0.5 * r * (u * u + v * v)), axis=-1
    )


def primitive(q):
    r, mx, my, e = np.moveaxis(q, -1, 0)
    u, v = mx / r, my / r
    return np.stack((r, u, v, (GAMMA - 1) * (e - 0.5 * (mx * u + my * v))), axis=-1)


def centers(n):
    return np.meshgrid(*[np.arange(0.5, n) / n] * 2)


def four_quadrants(n):
    x, y = centers(n)
    return conserved(CONFIG3[(x >= 0.5).astype(int) + 2 * (y >= 0.5)])


def pool(q, size):
    ny, nx, nv = q.shape
    return q.reshape(ny // size, size, nx // size, size, nv).mean(axis=(1, 3))


@njit(cache=True, inline="always")
def add_face(flux, left, right, axis):
    """Accumulate one oriented Rusanov flux. Exterior traces equal interior traces."""
    rl, xl, yl, el = left
    rr, xr, yr, er = right
    pl = (GAMMA - 1) * (el - 0.5 * (xl * xl + yl * yl) / rl)
    pr = (GAMMA - 1) * (er - 0.5 * (xr * xr + yr * yr) / rr)
    if min(pl, pr, rl, rr) <= 0:
        raise ValueError("Inadmissible Euler flux trace")
    ml, mr = left[axis + 1], right[axis + 1]
    ul, ur = ml / rl, mr / rr
    a = max(abs(ul) + np.sqrt(GAMMA * pl / rl), abs(ur) + np.sqrt(GAMMA * pr / rr))
    flux[0] += 0.5 * (ml + mr - a * (rr - rl))
    flux[1] += 0.5 * (ul * xl + ur * xr - a * (xr - xl))
    flux[2] += 0.5 * (ul * yl + ur * yr - a * (yr - yl))
    flux[axis + 1] += 0.5 * (pl + pr)
    flux[3] += 0.5 * (ul * (el + pl) + ur * (er + pr) - a * (er - el))


@njit(cache=True)
def balance(q, size, length):
    """Exactly sum fine face fluxes on each control-volume boundary; skip interior faces."""
    n = q.shape[0]
    m = n // size
    fx = np.zeros((m, m + 1, 4))
    fy = np.zeros((m + 1, m, 4))
    for i in range(n):
        for j in range(m + 1):
            lo, hi = max(j * size - 1, 0), min(j * size, n - 1)
            add_face(fx[i // size, j], q[i, lo], q[i, hi], 0)
            add_face(fy[j, i // size], q[lo, i], q[hi, i], 1)
    net = np.zeros(4)
    rhs = np.empty((m, m, 4))
    for i in range(m):
        for k in range(4):
            net[k] += fx[i, 0, k] - fx[i, m, k] + fy[0, i, k] - fy[m, i, k]
        for j in range(m):
            for k in range(4):
                rhs[i, j, k] = (
                    fx[i, j, k] - fx[i, j + 1, k] + fy[i, j, k] - fy[i + 1, j, k]
                ) * (m / (size * length))
    return rhs, net * (length / n)


def solve(
    initial,
    decoder,
    size,
    steps,
    frames,
    end,
    length=1.0,
    *,
    euler=False,
    observe=None,
):
    if steps % (frames - 1) or initial.shape[0] % size:
        raise ValueError("Output stride and subcells must divide the run evenly")
    z = initial.copy() if size == 1 else pool(initial, size)
    dt = end / steps
    saved, budgets = [], []
    initial_total = z.mean(axis=(0, 1)) * length**2
    net = np.zeros(4)
    for i in range(steps + 1):
        q = decoder(z) if decoder is not None else z
        if observe is not None:
            observe(i, q, z.mean(axis=(0, 1)) * length**2 - initial_total - net)
        if i % (steps // (frames - 1)) == 0:
            saved.append(q.copy())
            budgets.append(z.mean(axis=(0, 1)) * length**2 - initial_total - net)
        if i == steps:
            break
        k1, b1 = balance(q, size, length)
        stage = z + dt * k1
        if euler:
            z = stage
            net += dt * b1
            continue
        q1 = decoder(stage) if decoder is not None else stage
        k2, b2 = balance(q1, size, length)
        z += 0.5 * dt * (k1 + k2)
        net += 0.5 * dt * (b1 + b2)
    return np.stack(saved), np.stack(budgets)
