"""Periodic isentropic restriction of ERF's staggered, dry vortex benchmark."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
GOLD = ROOT.parent / "reference/erf.npz"
DX, DT = 0.5, 0.0005
GAMMA = 1.4
RHO = 1e5 / (287 * 300)
SOUND = np.sqrt(GAMMA * 287 * 300)
MACH = 1.1952286093343936
BETA = 1.1088514254079065
WIND = (MACH / np.sqrt(2), MACH / np.sqrt(2))


def gold():
    """Return ERF density, two velocities and pressure on the invariant plane."""
    with np.load(GOLD, allow_pickle=False) as data:
        return data["vortex"]


def average(q, axis):
    return (q + np.roll(q, 1, axis)) * 0.5


def initial(n, vortices, wind=WIND):
    """Cell density and face momenta, nondimensionalized by rho_inf and sound speed."""
    length = n * DX
    coord = (np.arange(n) + 0.5) * DX
    temperature = np.ones((n, n))
    u = np.full((n, n), wind[0], dtype=float)
    v = np.full((n, n), wind[1], dtype=float)
    for xc, yc, radius, beta in vortices:

        def distance(pos, center):
            return ((pos - center + length / 2) % length - length / 2) / radius

        x = distance(coord[:, None], xc)
        y = distance(coord[None, :], yc)
        xf = distance(coord[:, None] - DX / 2, xc)
        yf = distance(coord[None, :] - DX / 2, yc)
        temperature -= 0.5 * (GAMMA - 1) * beta**2 * np.exp(-x * x - y * y)
        u -= y * beta * np.exp(-0.5 * (xf * xf + y * y))
        v += x * beta * np.exp(-0.5 * (x * x + yf * yf))
    rho = temperature ** (1 / (GAMMA - 1))
    return np.array([rho, average(rho, 0) * u, average(rho, 1) * v])


def flux(velocity, mass, axis):
    left = np.roll(velocity, 1, axis)
    positive = (5 * left + 2 * velocity - np.roll(velocity, 2, axis)) / 6
    negative = (5 * velocity + 2 * left - np.roll(velocity, -1, axis)) / 6
    return mass * np.where(mass >= 0, positive, negative)


def divergence(xflux, yflux):
    return np.roll(xflux, -1, 0) - xflux + np.roll(yflux, -1, 1) - yflux


def increment(state):
    rho, mx, my = state
    u, v = mx / average(rho, 0), my / average(rho, 1)
    p = rho**GAMMA / GAMMA
    du = divergence(flux(u, average(mx, 0), 0), flux(u, average(my, 0), 1))
    dv = divergence(flux(v, average(mx, 1), 0), flux(v, average(my, 1), 1))
    return (-DT * SOUND / DX) * np.array(
        [divergence(mx, my), du + p - np.roll(p, 1, 0), dv + p - np.roll(p, 1, 1)]
    )


def output(q):
    rho, mx, my = q
    u, v = mx / average(rho, 0), my / average(rho, 1)
    return np.array(
        [
            rho * RHO,
            SOUND * (u + np.roll(u, -1, 0)) / 2,
            SOUND * (v + np.roll(v, -1, 1)) / 2,
            1e5 * rho**GAMMA,
        ]
    )


def integrate(q, steps, model=None):
    state = q if model is None else model.encode(q)

    def rhs(z):
        if model is None:
            return increment(z)
        return model.rhs(z)

    for step in range(steps + 1):
        yield state if model is None else model.decode(state)
        if step < steps:
            first = state + rhs(state) / 3
            second = state + rhs(first) / 2
            state = state + rhs(second)
