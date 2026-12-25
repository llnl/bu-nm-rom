"""Conservative local POD Galerkin reduction of a one-dimensional Euler DG(0) solver."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr
from scipy.optimize import brentq

GAMMA = 1.4
LEFT = (1.0, 0.0, 1.0)
RIGHT = (0.125, 0.0, 0.1)


def conserved(primitive):
    rho, u, p = np.moveaxis(np.asarray(primitive, dtype=float), -1, 0)
    return np.stack((rho, rho * u, p / (GAMMA - 1) + 0.5 * rho * u * u), axis=-1)


def primitive(state):
    rho, momentum, energy = np.moveaxis(state, -1, 0)
    u = momentum / rho
    return np.stack((rho, u, (GAMMA - 1) * (energy - 0.5 * momentum * u)), axis=-1)


def physical_flux(state):
    rho, momentum, energy = np.moveaxis(state, -1, 0)
    u = momentum / rho
    p = (GAMMA - 1) * (energy - 0.5 * momentum * u)
    flux = np.stack((momentum, momentum * u + p, u * (energy + p)), axis=-1)
    speed = abs(u) + np.sqrt(GAMMA * p / rho)
    return flux, speed


def faces(state):
    """Rusanov flux with transmissive exterior faces."""
    f, a = physical_flux(state)
    interior = 0.5 * (
        f[:-1] + f[1:] - np.maximum(a[:-1], a[1:])[:, None] * np.diff(state, axis=0)
    )
    return np.concatenate((f[:1], interior, f[-1:]))


def sod_waves():
    """Star states and four wave speeds of the standard Sod Riemann problem."""
    g = GAMMA
    r_l, _, p_l = LEFT
    r_r, _, p_r = RIGHT
    a_l = np.sqrt(g * p_l / r_l)
    a_r = np.sqrt(g * p_r / r_r)

    def rare(p):
        return 2 * a_l / (g - 1) * ((p / p_l) ** ((g - 1) / (2 * g)) - 1)

    def shock(p):
        return (p - p_r) * np.sqrt(2 / ((g + 1) * r_r) / (p + (g - 1) / (g + 1) * p_r))

    p = brentq(lambda v: rare(v) + shock(v), p_r, p_l)
    u = shock(p)
    rho_star = r_l * (p / p_l) ** (1 / g)
    b = (g - 1) / (g + 1)
    ratio = p / p_r
    shock_speed = a_r * np.sqrt((g + 1) / (2 * g) * ratio + (g - 1) / (2 * g))
    tail = u - a_l * (p / p_l) ** ((g - 1) / (2 * g))
    return (
        (rho_star, u, p),
        (r_r * (ratio + b) / (b * ratio + 1), u, p),
        (-a_l, tail, u, shock_speed),
    )


def exact(x, t, x0=0.5):
    """Exact Sod solution sampled at x, in primitive variables."""
    if t == 0:
        return np.where((x < x0)[:, None], LEFT, RIGHT)
    left_star, right_star, (head, tail, contact, shock) = sod_waves()
    g = GAMMA
    r_l, _, p_l = LEFT
    a_l = -head
    xi = (x - x0) / t
    field = np.tile(LEFT, (len(x), 1))
    fan = (xi > head) & (xi < tail)
    a = 2 / (g + 1) * (a_l - (g - 1) * xi[fan] / 2)
    field[fan] = np.column_stack(
        (
            r_l * (a / a_l) ** (2 / (g - 1)),
            2 * (a_l + xi[fan]) / (g + 1),
            p_l * (a / a_l) ** (2 * g / (g - 1)),
        )
    )
    field[xi >= tail] = left_star
    field[xi >= contact] = right_star
    field[xi >= shock] = RIGHT
    return field


class FullDG:
    def __init__(self, cells):
        self.cells = cells

    def encode(self, q):
        return q

    def decode(self, q):
        return q

    def rhs(self, q):
        flux = faces(q)
        return -self.cells * np.diff(flux, axis=0), flux[0] - flux[-1]


def initial_tube(width, case, rng, family="riemann"):
    """Random primitive states on an independent padded local tube."""
    if family == "contact":
        velocity = rng.uniform(0.18, 1.15)
        pressure = rng.uniform(0.18, 1.4)
        left = (rng.uniform(0.48, 1.4), velocity, pressure)
        right = (rng.uniform(0.10, 0.43), velocity, pressure)
    elif family == "shock":
        # Rankine-Hugoniot conditions for a right-going compressive Euler shock.
        rho, u, p = (
            rng.uniform(0.12, 0.65),
            rng.uniform(-0.3, 0.3),
            rng.uniform(0.09, 0.5),
        )
        ratio = rng.uniform(1.4, 5.8)
        b = (GAMMA - 1) / (GAMMA + 1)
        post = rho * (ratio + b) / (b * ratio + 1)
        jump = np.sqrt((ratio - 1) * p * (1 / rho - 1 / post))
        left, right = (post, u + jump, p * ratio), (rho, u, p)
    elif family == "broad":
        left = (rng.uniform(0.6, 1.45), rng.uniform(-0.45, 0.6), rng.uniform(0.6, 1.6))
        right = (
            rng.uniform(0.12, 0.48),
            rng.uniform(-0.45, 0.45),
            rng.uniform(0.09, 0.55),
        )
    elif family == "riemann":
        left = (
            rng.uniform(0.78, 1.25),
            rng.uniform(-0.16, 0.18),
            rng.uniform(0.70, 1.35),
        )
        right = (
            rng.uniform(0.11, 0.32),
            rng.uniform(-0.14, 0.17),
            rng.uniform(0.09, 0.30),
        )
    else:
        raise ValueError(f"Unknown local tube family {family}")
    if case % 2:
        left, right = right, left
        if family != "riemann":
            left = (left[0], -left[1], left[2])
            right = (right[0], -right[1], right[2])
    cut = rng.integers(width, 3 * width)
    return np.where(
        (np.arange(4 * width) < cut)[:, None], conserved(left), conserved(right)
    )


def local_runs(width, cases, seed, family="riemann"):
    """Yield sampled times, states and fluxes from independent four-tile tubes."""
    rng = np.random.default_rng(seed)
    for k in range(cases):
        q = initial_tube(width, k, rng, family)
        dt = 0.22
        if family != "riemann":
            dt = min(dt, 0.65 / physical_flux(q)[1].max())
        # Time in units of one fine-cell width.
        for step in range(4 * width + 1):
            f = faces(q)
            if step % 4 == 0:
                yield k, step, q, f
            stage = q - dt * np.diff(f, axis=0)
            q = 0.5 * (q + stage - dt * np.diff(faces(stage), axis=0))


def training_samples(width, cases=16, seed=73):
    """Save the two central tiles of each local solve."""
    states = []
    fluxes = []
    for _, _, q, f in local_runs(width, cases, seed):
        for start in (width, 2 * width):
            local = q[start : start + width]
            states.append(local - local.mean(axis=0))
            inside = f[start : start + width + 1]
            line = inside[0] + np.arange(1, width)[:, None] / width * (
                inside[-1] - inside[0]
            )
            fluxes.append(inside[1:-1] - line)
    return np.stack(states), np.stack(fluxes)


def pod(samples):
    # Each field contributes equal total snapshot energy to the common spatial basis.
    scaled = samples / np.maximum(
        np.sqrt(np.sum(samples * samples, axis=(0, 1))), 1.0e-14
    )
    matrix = scaled.transpose(1, 0, 2).reshape(samples.shape[1], -1)
    vals, vecs = np.linalg.eigh(matrix @ matrix.T)
    return vecs[:, ::-1], np.maximum(vals[::-1], 0)


@dataclass
class Library:
    basis: np.ndarray
    flux_modes: np.ndarray
    state_energy: np.ndarray
    flux_energy: np.ndarray


def train(width, rank, flux_rank, cases=16, seed=73):
    if width < 4 or not 1 <= rank <= width or not 1 <= flux_rank < width:
        raise ValueError("Invalid tile width or basis dimensions")
    states, fluxes = training_samples(width, cases, seed)
    phi, energy = pod(states)
    constant = np.ones(width) / np.sqrt(width)
    basis = np.linalg.qr(np.column_stack((constant, phi[:, : rank - 1])))[0]
    psi, fenergy = pod(fluxes)
    return Library(basis, psi[:, :flux_rank], energy, fenergy)


class LocalDG:
    """Assemble the reduced weak divergence with one numerical flux per tile interface."""

    def __init__(self, library, tiles, samples=None):
        self.basis = B = library.basis
        self.width, self.rank = B.shape
        self.tiles = tiles
        self.cells = tiles * self.width
        delta = np.diff(B, axis=0).T
        if samples is None:
            self.ids = np.arange(self.width - 1)
            self.weights = delta
            self.left = B[0]
            self.right = -B[-1]
        else:
            psi = library.flux_modes
            if not psi.shape[1] <= samples <= self.width - 1:
                raise ValueError("Need at least one sampled face per flux mode")
            # Q-DEIM pivots followed by oversampling at the largest leverage scores.
            piv = qr(psi.T, pivoting=True, mode="economic")[2][: psi.shape[1]].tolist()
            while len(piv) < samples:
                inverse = np.linalg.pinv(psi[piv].T @ psi[piv])
                leverage = np.einsum("ij,jk,ik->i", psi, inverse, psi)
                leverage[piv] = -np.inf
                piv.append(int(np.argmax(leverage)))
            self.ids = np.sort(piv)
            self.weights = delta @ psi @ np.linalg.pinv(psi[self.ids])
            xi = np.arange(1, self.width) / self.width
            # Interpolate deviations from the line between exact interface fluxes.
            self.left = B[0] + (delta @ (1 - xi) - self.weights @ (1 - xi[self.ids]))
            self.right = -B[-1] + (delta @ xi - self.weights @ xi[self.ids])
        nodes = np.unique(np.r_[0, self.ids, self.ids + 1, self.width - 1])
        self.evaluation_basis = B[nodes]
        self.a = np.searchsorted(nodes, self.ids)
        self.b = np.searchsorted(nodes, self.ids + 1)
        self.weights = self.cells * self.weights
        self.left = self.cells * self.left[:, None]
        self.right = self.cells * self.right[:, None]

    def encode(self, q):
        return self.basis.T @ q.reshape(self.tiles, self.width, 3)

    def decode(self, c):
        return (self.basis @ c).reshape(-1, 3)

    def rhs(self, c):
        q = self.evaluation_basis @ c
        flux, speed = physical_flux(q)
        a, b = self.a, self.b
        inside = 0.5 * (
            flux[:, a]
            + flux[:, b]
            - np.maximum(speed[:, a], speed[:, b])[:, :, None] * (q[:, b] - q[:, a])
        )
        interface = 0.5 * (
            flux[:-1, -1]
            + flux[1:, 0]
            - np.maximum(speed[:-1, -1], speed[1:, 0])[:, None]
            * (q[1:, 0] - q[:-1, -1])
        )
        shared = np.concatenate((flux[:1, 0], interface, flux[-1:, -1]))
        rhs = (
            self.weights @ inside
            + self.left * shared[:-1, None]
            + self.right * shared[1:, None]
        )
        return rhs, shared[0] - shared[-1]


def simulate(model, steps, frames=41, t_end=0.2):
    if steps < 1 or frames < 2 or frames > steps + 1 or model.cells % 2:
        raise ValueError("Use an even mesh and between 2 and steps+1 output frames")
    x = (np.arange(model.cells) + 0.5) / model.cells
    q0 = conserved(exact(x, 0))
    y = model.encode(q0)
    output = np.rint(np.linspace(0, steps, frames)).astype(int)
    history = [model.decode(y)]
    balance = [np.zeros(3)]
    boundary = np.zeros(3)
    dt = t_end / steps
    for step in range(1, steps + 1):
        k, f = model.rhs(y)
        stage = y + dt * k
        k2, f2 = model.rhs(stage)
        y = 0.5 * (y + stage + dt * k2)
        boundary += 0.5 * dt * (f + f2)
        if step == output[len(history)]:
            q = model.decode(y)
            if not np.all(np.isfinite(q)) or np.min(primitive(q)[:, [0, 2]]) <= 0:
                raise FloatingPointError("Nonphysical output state")
            history.append(q)
            balance.append((q - q0).mean(axis=0) - boundary)
    return output * dt, np.stack(history), np.array(balance)
