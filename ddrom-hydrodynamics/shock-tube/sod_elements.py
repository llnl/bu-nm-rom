"""Conservative POD-Galerkin and shallow gated elements for the 1D Euler equations."""

import itertools

import numpy as np
from autoencoder import sigmoid_table
from numba import njit
from shock_tube import GAMMA, primitive


@njit(cache=True, inline="always")
def numerical_flux(rl, ml, el, rr, mr, er, contact):
    if min(rl, rr) <= 0:
        raise ValueError("Inadmissible Euler density")
    ul, ur = ml / rl, mr / rr
    pl, pr = (GAMMA - 1) * (el - 0.5 * ml * ul), (GAMMA - 1) * (er - 0.5 * mr * ur)
    if min(pl, pr) <= 0:
        raise ValueError("Inadmissible Euler trace")
    cl, cr = np.sqrt(GAMMA * pl / rl), np.sqrt(GAMMA * pr / rr)
    speed = max(abs(ul) + cl, abs(ur) + cr)
    # A material contact has delta q = delta rho * (1,u,u²/2) and travels at u.
    # Cancel the excess Rusanov diffusion on this field for near-isobaric,
    # near-isovelocity jumps. Taper continuously back to Rusanov for acoustic waves.
    correction = velocity = 0.0
    if contact:
        jump = abs(rr - rl) / (rr + rl)
        acoustic = abs(pr - pl) / (pr + pl) + abs(ur - ul) / (cl + cr)
        if jump > 1.0e-13 and acoustic < 0.1 * jump:
            velocity = 0.5 * (ul + ur)
            correction = (
                (1 - acoustic / (0.1 * jump)) * (speed - abs(velocity)) * (rr - rl)
            )
    return (
        0.5 * (ml + mr - speed * (rr - rl) + correction),
        0.5 * (pl + pr + ml * ul + mr * ur - speed * (mr - ml) + velocity * correction),
        0.5
        * (
            ul * (el + pl)
            + ur * (er + pr)
            - speed * (er - el)
            + 0.5 * velocity * velocity * correction
        ),
    )


@njit(cache=True)
def shared_flux(lo, hi, contact):
    n = len(lo)
    f = np.empty((n + 1, 3))
    for i in range(n + 1):
        left = hi[i - 1] if i else lo[0]
        right = lo[i] if i < n else hi[-1]
        f[i] = numerical_flux(
            left[0], left[1], left[2], right[0], right[1], right[2], contact
        )
    return f


def train_mode(snapshots, width, size):
    """First odd spatial POD mode of centered subelements from the two central tiles."""
    cov = np.zeros((3, size, size))
    for q in snapshots:
        chunks = q[width : 3 * width].reshape(-1, size, 3)
        # Antisymmetrization removes the constant and enforces reflection symmetry.
        odd = 0.5 * (chunks - chunks[:, ::-1])
        for k in range(3):
            x = odd[:, :, k]
            cov[k] += x.T @ x
    scaled = cov / np.maximum(cov.trace(axis1=1, axis2=2), 1.0e-20)[:, None, None]
    vals, vec = np.linalg.eigh(scaled.sum(axis=0))
    mode = 0.5 * (vec[:, -1] - vec[::-1, -1])
    if vals[-1] <= 0 or abs(mode[-1]) < 1.0e-12:
        raise ValueError(
            "Training data do not resolve a leading odd mode with distinct traces"
        )
    mode /= mode[-1]
    if np.any(np.diff(mode) < 0):
        raise ValueError("POD training produced a nonmonotone leading odd mode")
    return mode, vals[-1] / vals.sum()


@njit(cache=True)
def limited_modes(mean, coeff):
    """Scale each fluctuation in its fixed POD space; leave subelement means intact."""
    n = len(mean)
    out = np.empty_like(coeff)
    for i in range(n):
        for k in range(3):
            a = coeff[i, k]
            dl = mean[i, k] - mean[max(0, i - 1), k]
            dr = mean[min(i + 1, n - 1), k] - mean[i, k]
            if a * dl > 0 and a * dr > 0:
                out[i, k] = np.copysign(min(abs(a), abs(dl), abs(dr)), a)
            else:
                out[i, k] = 0.0
        # A single contraction toward the mean protects pressure at both extreme
        # traces. Concavity then protects all intermediate points of the line.
        theta = 1.0
        rho, momentum, energy = mean[i]
        ar, am, ae = out[i]
        for sign in (-1.0, 1.0):
            r, m, e = (
                rho + sign * theta * ar,
                momentum + sign * theta * am,
                energy + sign * theta * ae,
            )
            if r <= 0 or 2 * r * e - m * m <= 1.0e-12:
                a, b = 0.0, theta
                for _ in range(32):
                    t = 0.5 * (a + b)
                    r, m, e = (
                        rho + sign * t * ar,
                        momentum + sign * t * am,
                        energy + sign * t * ae,
                    )
                    if r > 0 and 2 * r * e - m * m > 1.0e-12:
                        a = t
                    else:
                        b = t
                theta = a
        for k in range(3):
            out[i, k] *= theta
    return out


@njit(cache=True)
def pod_rhs(z, mode, indices, weights, inv_h, modal_factor, contact):
    mean = z[0]
    a = z[1]
    lo, hi = mean - a, mean + a
    shared = shared_flux(lo, hi, contact)
    rate = np.empty_like(z)
    for i in range(len(mean)):
        for k in range(3):
            rate[0, i, k] = (shared[i, k] - shared[i + 1, k]) * inv_h
            rate[1, i, k] = -shared[i, k] - shared[i + 1, k]
        for j in range(len(indices)):
            f = indices[j]
            left, right = mode[f], mode[f + 1]
            inner = numerical_flux(
                mean[i, 0] + left * a[i, 0],
                mean[i, 1] + left * a[i, 1],
                mean[i, 2] + left * a[i, 2],
                mean[i, 0] + right * a[i, 0],
                mean[i, 1] + right * a[i, 1],
                mean[i, 2] + right * a[i, 2],
                contact,
            )
            for k in range(3):
                rate[1, i, k] += weights[j] * inner[k]
        for k in range(3):
            rate[1, i, k] *= modal_factor
    return rate, shared[0] - shared[-1]


class LinearElement:
    """Advance a mean and a limited POD coefficient per field and eight-cell block."""

    def __init__(self, cells, mode, samples=3, *, contact=False):
        self.contact = contact
        self.cells = cells
        self.mode = mode
        self.size = len(mode)
        if cells % self.size or not 1 <= samples < self.size:
            raise ValueError("Check subelement size and interior face count")
        # Lump positive POD weak-divergence weights within each face cluster.
        # The representative face is nearest the weighted mean modal coordinate.
        delta = np.diff(mode)
        mid = 0.5 * (mode[:-1] + mode[1:])
        self.ids = []
        self.weights = []
        edges = np.rint(np.linspace(0, self.size - 1, samples + 1)).astype(int)
        for lo, hi in itertools.pairwise(edges):
            faces = np.arange(lo, hi)
            w = delta[faces]
            if w.sum() == 0:
                continue
            self.ids.append(
                faces[np.argmin(abs(mid[faces] - np.average(mid[faces], weights=w)))]
            )
            self.weights.append(w.sum())
        self.ids = np.array(self.ids)
        self.weights = np.array(self.weights)
        self.modal_factor = cells / (mode @ mode)

    def encode(self, q):
        blocks = q.reshape(-1, self.size, 3)
        return np.stack(
            (blocks.mean(axis=1), (self.mode @ blocks) / (self.mode @ self.mode))
        )

    def limit(self, z):
        z[1] = limited_modes(z[0], z[1])
        return z

    def decode(self, z):
        return (z[0, :, None, :] + self.mode[:, None] * z[1, :, None, :]).reshape(-1, 3)

    def rhs(self, z):
        return pod_rhs(
            z,
            self.mode,
            self.ids,
            self.weights,
            self.cells / self.size,
            self.modal_factor,
            self.contact,
        )


def _silu_coefficients():
    """Cubic Hermite coefficients in unit cell coordinates, 16 intervals per unit."""
    x = np.linspace(-16.0, 16.0, 513)
    sigmoid = 1 / (1 + np.exp(-x))
    value = x * sigmoid
    slope = (sigmoid + value * (1 - sigmoid)) / 16
    delta = np.diff(value)
    return np.column_stack((value[:-1], slope[:-1], 3 * delta - 2 * slope[:-1] - slope[1:],
                            slope[:-1] + slope[1:] - 2 * delta))


TABULATED_SILU = 3
_SILU_CUBICS = _silu_coefficients()


@njit(cache=True, inline="always")
def tabulated_silu(x):
    if -16.0 <= x < 16.0:
        position = x * 16.0 + 256.0
        i = min(int(position), len(_SILU_CUBICS) - 1)
        t = position - i
        a, b, c, d = _SILU_CUBICS[i]
        return a + t * (b + t * (c + t * d))
    return x / (1 + np.exp(-x))


@njit(cache=True)
def gate_profile(
    z,
    size,
    scales,
    hidden,
    bias,
    output,
    offset,
    table,
    ends,
    threshold,
    contact=False,
    activation=0,
    face_traces=False,
    coordinates=None,
):
    """Reconstruct conservative front profiles on either the two ends or all bins."""
    n = len(z)
    bins = 2 if ends else table.shape[1]
    result = np.empty((n, bins, 3))
    resolution = len(table) - 1
    for i in range(n):
        left, right = max(i - 1, 0), min(i + 1, n - 1)
        ll, rr = max(i - 2, 0), min(i + 2, n - 1)
        if face_traces and (
            z[left, 0] == z[i, 0] == z[right, 0]
            and z[left, 1] == z[i, 1] == z[right, 1]
            and z[left, 2] == z[i, 2] == z[right, 2]
        ):
            rho, m, e = z[i]
            if rho <= 0 or 2 * rho * e <= m * m:
                raise ValueError("Inadmissible group mean")
            for j in range(bins):
                for k in range(3):
                    result[i, j, k] = z[i, k]
            continue
        rho_min = rho_max = z[i, 0]
        pmin = umin = np.inf
        pmax = 0.0
        umax = -np.inf
        for j in range(left, right + 1):
            rho, m, e = z[j]
            p = e - 0.5 * m * m / rho
            rho_min, rho_max = min(rho_min, rho), max(rho_max, rho)
            pmin, pmax = min(pmin, p), max(pmax, p)
            if contact:
                u = m / rho
                umin, umax = min(umin, u), max(umax, u)
        density_jump = (rho_max - rho_min) / (rho_max + rho_min)
        pressure_jump = (pmax - pmin) / (pmax + pmin)
        sensor = max(density_jump, pressure_jump)
        material = 0.0
        if contact and density_jump > 1.0e-6:
            acoustic = pressure_jump + (umax - umin) / (
                2 * np.sqrt(GAMMA * (GAMMA - 1) * pmin / rho_max)
            )
            material = max(0.0, 1 - 10 * acoustic / density_jump)
        for k in range(3):
            center = z[i, k]
            dl, dr = center - z[left, k], z[right, k] - center
            if dl * dr <= 0:
                for j in range(bins):
                    result[i, j, k] = center
                continue
            span = dl + dr
            slope = np.copysign(min(0.5 * abs(span), 2 * min(abs(dl), abs(dr))), span)
            frac = dl / span
            weight = material
            if sensor >= threshold and material < 1 - 1.0e-12:
                denom = abs(span) + 1.0e-8 * scales[k]
                near, far = abs(z[left, k] - z[ll, k]), abs(z[rr, k] - z[right, k])
                x0 = 2 * abs(frac - 0.5)
                x1 = np.log1p(abs(span) / scales[k])
                x2 = np.log1p(min(10.0, min(near, far) / denom))
                x3 = np.log1p(min(10.0, max(near, far) / denom))
                pre = offset
                for j in range(len(bias)):
                    affine = (
                        bias[j]
                        + x0 * hidden[0, j]
                        + x1 * hidden[1, j]
                        + x2 * hidden[2, j]
                        + x3 * hidden[3, j]
                    )
                    if activation == 0:
                        value = np.tanh(affine)
                    elif activation == 1:
                        square = affine * affine
                        value = affine * (27 + square) / (27 + 9 * square)
                    elif activation == TABULATED_SILU:
                        value = tabulated_silu(affine)
                    else:
                        value = affine / (1 + np.exp(-affine))
                    pre += output[j] * value
                weight += (1 - material) / (1 + np.exp(-pre))
            idx = min(int(frac * resolution), resolution - 1)
            rem = frac * resolution - idx
            for j in range(bins):
                col = (table.shape[1] - 1) * j if ends else j
                coord = (col + 0.5) / size
                if face_traces:
                    coord = max(0.0, min(1.0, (col - 0.5) / size))
                if coordinates is not None:
                    coord = coordinates[col]
                linear = slope * (coord - 0.5)
                sharp = span * (
                    table[idx, col]
                    + rem * (table[idx + 1, col] - table[idx, col])
                    - frac
                )
                result[i, j, k] = center + linear + weight * (sharp - linear)
        rho, momentum, energy = z[i]
        if rho <= 0 or 2 * rho * energy <= momentum * momentum:
            raise ValueError("Inadmissible group mean")
        density_lo = min(result[i, 0, 0], result[i, -1, 0])
        energy_lo = min(result[i, 0, 2], result[i, -1, 2])
        momentum_lo = min(result[i, 0, 1], result[i, -1, 1])
        momentum_hi = max(result[i, 0, 1], result[i, -1, 1])
        if material > 0:
            # A material wave changes density at constant velocity and pressure.
            # These conservative increments have zero mean over the decoded group.
            velocity = momentum / rho
            dm_left = velocity * (result[i, 0, 0] - rho)
            dm_right = velocity * (result[i, -1, 0] - rho)
            # Bound the convex blend even if its two profiles have opposite slopes.
            momentum_lo += material * (momentum + min(dm_left, dm_right) - momentum_lo)
            momentum_hi += material * (momentum + max(dm_left, dm_right) - momentum_hi)
            energy_lo += material * (
                energy + 0.5 * velocity**2 * (density_lo - rho) - energy_lo
            )
            for j in range(bins):
                dm = velocity * (result[i, j, 0] - rho)
                result[i, j, 1] += material * (momentum + dm - result[i, j, 1])
                result[i, j, 2] += material * (
                    energy + 0.5 * velocity * dm - result[i, j, 2]
                )
        # Contract the bounded box toward the mean identically for both decodes.
        floor = 1.0e-8 * (energy - 0.5 * momentum * momentum / rho)
        bound = max(abs(momentum_lo), abs(momentum_hi))
        if density_lo <= 0 or 2 * density_lo * (energy_lo - floor) <= bound * bound:
            lo, hi = 0.0, 1.0
            for _ in range(32):
                t = 0.5 * (lo + hi)
                r = rho + t * (density_lo - rho)
                e = energy + t * (energy_lo - energy)
                m = max(
                    abs(momentum + t * (momentum_lo - momentum)),
                    abs(momentum + t * (momentum_hi - momentum)),
                )
                if r > 0 and 2 * r * (e - floor) > m * m:
                    lo = t
                else:
                    hi = t
            for j in range(bins):
                for k in range(3):
                    result[i, j, k] = z[i, k] + lo * (result[i, j, k] - z[i, k])
    return result


class NonlinearElement:
    """Advance group means by decoding the two fine-cell traces at each interface."""

    def __init__(self, cells, size, scales, gate, threshold=0.02, *, contact=False):
        self.contact = contact
        if cells % size:
            raise ValueError("Subelement size must divide the mesh")
        self.cells, self.size = cells, size
        self.args = (
            size,
            scales,
            gate.hidden,
            gate.bias,
            gate.output,
            float(gate.offset),
            sigmoid_table(size),
        )
        self.threshold = threshold
        self.activation = ("tanh", "rational", "silu").index(gate.activation)

    def encode(self, q):
        return q.reshape(-1, self.size, 3).mean(axis=1)

    def decode(self, z):
        return gate_profile(
            z, *self.args, False, self.threshold, self.contact, self.activation
        ).reshape(-1, 3)

    def rhs(self, z):
        ends = gate_profile(
            z, *self.args, True, self.threshold, self.contact, self.activation
        )
        f = shared_flux(ends[:, 0], ends[:, 1], self.contact)
        return (f[:-1] - f[1:]) * (self.cells / self.size), f[0] - f[-1]


class CompiledDG:
    def __init__(self, cells, *, contact=False):
        self.cells = cells
        self.contact = contact

    @staticmethod
    def encode(q):
        return q.copy()

    @staticmethod
    def decode(q):
        return q

    def rhs(self, q):
        f = shared_flux(q, q, self.contact)
        return self.cells * (f[:-1] - f[1:]), f[0] - f[-1]


@njit(cache=True, inline="always")
def check_saved_cell(rho, momentum, energy):
    if not np.isfinite(rho) or rho <= 0.0:
        raise FloatingPointError("Inadmissible saved state")
    velocity = momentum / rho
    pressure = (GAMMA - 1) * (energy - 0.5 * momentum * velocity)
    if not np.isfinite(velocity) or not np.isfinite(pressure) or pressure <= 0.0:
        raise FloatingPointError("Inadmissible saved state")


@njit(cache=True)
def save_cell_averages(q, initial_means, boundary, out, next_q=None, fraction=0.0):
    """Check native bin averages and fill every repeated common-grid cell."""
    if q.shape != initial_means.shape or len(out) % len(q):
        raise ValueError("Decoded cells must tile the output grid")
    ratio = len(out) // len(q)
    change = np.zeros(3)
    for i in range(len(q)):
        rho, momentum, energy = q[i]
        if next_q is not None:
            rho += fraction * (next_q[i, 0] - rho)
            momentum += fraction * (next_q[i, 1] - momentum)
            energy += fraction * (next_q[i, 2] - energy)
        check_saved_cell(rho, momentum, energy)
        change[0] += rho - initial_means[i, 0]
        change[1] += momentum - initial_means[i, 1]
        change[2] += energy - initial_means[i, 2]
        for j in range(i * ratio, (i + 1) * ratio):
            out[j, 0], out[j, 1], out[j, 2] = rho, momentum, energy
    return change / len(q) - boundary


def rollout(model, initial, steps, frames, end):
    """SSP-RK2, including limiting both POD stages and identical saved-output checks."""
    if initial.shape != (model.cells, 3) or steps < 1 or not 2 <= frames <= steps + 1:
        raise ValueError("Incompatible initial state or output schedule")
    z = model.encode(initial)
    limit = getattr(model, "limit", None)
    if limit:
        z = limit(z)
    dt = end / steps
    schedule = np.rint(np.linspace(0, steps, frames)).astype(int)
    times = schedule * dt
    decode = getattr(model, "decode_native", model.decode)
    ratio = getattr(model, "output_repeat", 1)
    initial_means = initial if ratio == 1 else initial.reshape(-1, ratio, 3).mean(axis=1)
    saved = np.empty((frames, model.cells, 3))
    budgets = np.empty((frames, 3))
    frame = 0
    boundary = np.zeros(3)
    advance = getattr(model, "advance", None)
    it = 0
    while True:
        if it == schedule[frame]:
            budgets[frame] = save_cell_averages(decode(z), initial_means, boundary, saved[frame])
            frame += 1
        if it == steps:
            break
        if advance is not None:
            count = schedule[frame] - it
            z, net = advance(z, count, dt)
            boundary += net
            it += count
            continue
        k, b = model.rhs(z)
        stage = z + dt * k
        if limit:
            stage = limit(stage)
        k2, b2 = model.rhs(stage)
        z = 0.5 * (z + stage + dt * k2)
        if limit:
            z = limit(z)
        boundary += 0.5 * dt * (b + b2)
        it += 1
    return times, saved, budgets
