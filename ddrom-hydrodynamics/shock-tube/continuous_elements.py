"""Continuous face traces for trained POD and conservative gated shock elements."""

import numpy as np
from numba import njit
from scipy.special import expit

from autoencoder import sigmoid_table
from pareto_elements import LinearDG, limit_pod, linear_dg_rhs
from shock_tube import GAMMA
from sod_elements import (
    CompiledDG,
    LinearElement,
    NonlinearElement,
    gate_profile,
    limited_modes,
    numerical_flux,
    pod_rhs,
    shared_flux,
)


@njit(cache=True)
def modal_steps(z, count, dt, blocks, contact, inverse_mass, trace_fraction=1.0):
    boundary = np.zeros(3)
    for _ in range(count):
        rate, load = linear_dg_rhs(z, blocks, contact, inverse_mass, trace_fraction)
        stage = z + dt * rate
        stage[1] = limited_modes(stage[0], stage[1])
        rate, second = linear_dg_rhs(stage, blocks, contact, inverse_mass, trace_fraction)
        z = 0.5 * (z + stage + dt * rate)
        z[1] = limited_modes(z[0], z[1])
        boundary += 0.5 * dt * (load + second)
    return z, boundary


class BatchedLinearDG(LinearDG):
    """DG(1) timing control using the same compiled RK loop as continuous POD."""

    trace_fraction = 1.0

    def rhs(self, z):
        return linear_dg_rhs(z, self.elements, self.contact, 3.0, self.trace_fraction)

    def advance(self, z, count, dt):
        return modal_steps(z, count, dt, self.elements, self.contact, 3.0, self.trace_fraction)


@njit(cache=True)
def cell_modal_steps(z, count, dt, mode, ids, weights, blocks, modal_factor, contact):
    boundary = np.zeros(3)
    for _ in range(count):
        rate, first = pod_rhs(z, mode, ids, weights, blocks, modal_factor, contact)
        stage = z + dt * rate
        stage[1] = limited_modes(stage[0], stage[1])
        rate, second = pod_rhs(stage, mode, ids, weights, blocks, modal_factor, contact)
        z = 0.5 * (z + stage + dt * rate)
        z[1] = limited_modes(z[0], z[1])
        boundary += 0.5 * dt * (first + second)
    return z, boundary


class BatchedCellPOD(LinearElement):
    """Advance the sampled cell-flux POD equations between requested outputs."""

    def advance(self, z, count, dt):
        return cell_modal_steps(z, count, dt, self.mode, self.ids, self.weights,
                                self.cells // self.size, self.modal_factor, self.contact)


class ContinuousPOD(BatchedLinearDG):
    """Weak Galerkin projection on a continuous interpolant of a trained odd mode."""

    def __init__(self, cells, mode, contact=True, *, output_cells=None):
        size = len(mode)
        if cells % size:
            raise ValueError("The learned element must tile the mesh")
        super().__init__(cells // size, cells if output_cells is None else output_cells, contact)
        # Interpolate center samples and extrapolate half a bin to each physical
        # face. Normalize the traces to ±1. Integrate each linear segment exactly.
        edge = mode[-1] + 0.5 * (mode[-1] - mode[-2])
        coords = np.r_[0.0, (np.arange(size) + 0.5) / size, 1.0]
        values = np.r_[-edge, mode, edge] / edge
        widths = np.diff(coords)
        self.mass = (
            np.sum(
                widths * (values[:-1] ** 2 + values[:-1] * values[1:] + values[1:] ** 2)
            )
            / 3
        )
        bins = self.cells // self.elements
        if bins == size:
            edges = np.interp(np.linspace(0.0, 1.0, size + 1), coords, values)
            self.xi = 0.25 * (edges[:-1] + 2 * values[1:-1] + edges[1:])
        else:
            # Integrate the same continuous learned mode on the requested output bins.
            cumulative = np.r_[0.0, np.cumsum(widths * (values[1:] + values[:-1]) / 2)]
            edges = np.linspace(0.0, 1.0, bins + 1)
            i = np.minimum(np.searchsorted(coords, edges, side="right") - 1, len(widths) - 1)
            offset = edges - coords[i]
            integral = cumulative[i] + offset * (values[i] + 0.5 * offset * np.diff(values)[i] / widths[i])
            self.xi = bins * np.diff(integral)

    def rhs(self, z):
        return linear_dg_rhs(z, self.elements, self.contact, 1 / self.mass, self.trace_fraction)

    def advance(self, z, count, dt):
        # For monotone phi, integral F(q) phi' dx = integral_{-1}^1 F(m+y*a) dy.
        return modal_steps(z, count, dt, self.elements, self.contact, 1 / self.mass, self.trace_fraction)


def trace_table(size, steepness=10.0):
    table = sigmoid_table(size, steepness)
    mean = np.arange(1, len(table) - 1) / (len(table) - 1)
    intercept = np.log(-np.expm1(-steepness * mean)) - np.log(
        np.expm1(steepness * (1 - mean))
    )
    return np.column_stack(
        (
            np.r_[0.0, expit(intercept), 1.0],
            table,
            np.r_[0.0, expit(intercept + steepness), 1.0],
        )
    )


@njit(cache=True, inline="always")
def euler_flux(r, m, e):
    u = m / r
    p = (GAMMA - 1) * (e - 0.5 * m * u)
    return m, m * u + p, u * (e + p)


@njit(cache=True)
def hancock_update(z, ends, ratio, contact):
    blocks = len(z)
    for i in range(blocks):
        lo, hi = ends[i, 0], ends[i, 1]
        fl = euler_flux(lo[0], lo[1], lo[2])
        fr = euler_flux(hi[0], hi[1], hi[2])
        for k in range(3):
            delta = 0.5 * ratio * (fl[k] - fr[k])
            lo[k] += delta
            hi[k] += delta
        if (
            lo[0] <= 0
            or hi[0] <= 0
            or 2 * lo[0] * lo[2] <= lo[1] ** 2
            or 2 * hi[0] * hi[2] <= hi[1] ** 2
        ):
            for k in range(3):
                lo[k] = hi[k] = z[i, k]
    prev = euler_flux(ends[0, 0, 0], ends[0, 0, 1], ends[0, 0, 2])
    first = prev
    for i in range(blocks):
        left = ends[i, 1]
        right = ends[i + 1, 0] if i + 1 < blocks else left
        flux = numerical_flux(
            left[0], left[1], left[2], right[0], right[1], right[2], contact
        )
        for k in range(3):
            z[i, k] += ratio * (prev[k] - flux[k])
        if z[i, 0] <= 0 or 2 * z[i, 0] * z[i, 2] <= z[i, 1] ** 2:
            raise ValueError("Inadmissible updated group mean")
        prev = flux
    return np.array((first[0] - prev[0], first[1] - prev[1], first[2] - prev[2]))


@njit(cache=True)
def contract_gate_faces(ends, means, acoustic_fraction, material_fraction):
    """Scale face fluctuations, with a separate coefficient at material contacts."""
    if acoustic_fraction == material_fraction == 1.0:
        return
    for i in range(len(means)):
        fraction = acoustic_fraction
        if material_fraction != acoustic_fraction:
            left, right = max(i - 1, 0), min(i + 1, len(means) - 1)
            rl, ml, el = means[left]
            rr, mr, er = means[right]
            ul, ur = ml / rl, mr / rr
            pl = (GAMMA - 1) * (el - 0.5 * ml * ul)
            pr = (GAMMA - 1) * (er - 0.5 * mr * ur)
            jump = abs(rr - rl) / (rl + rr)
            if jump > 1e-6:
                sound = np.sqrt(GAMMA * pl / rl) + np.sqrt(GAMMA * pr / rr)
                acoustic = abs(pr - pl) / (pr + pl) + abs(ur - ul) / sound
                material = max(0.0, 1.0 - 10.0 * acoustic / jump)
                fraction += material * (material_fraction - acoustic_fraction)
        for side in range(2):
            for k in range(3):
                ends[i, side, k] = means[i, k] + fraction * (ends[i, side, k] - means[i, k])


@njit(cache=True)
def gated_steps(z, count, dt, blocks, args, threshold, contact, activation,
                trace_fraction=1.0, material_fraction=None):
    """MUSCL–Hancock half-time face prediction, one decoder call per time step."""
    if material_fraction is None:
        material_fraction = trace_fraction
    boundary = np.zeros(3)
    for _ in range(count):
        ends = gate_profile(z, *args, True, threshold, contact, activation, True)
        contract_gate_faces(ends, z, trace_fraction, material_fraction)
        boundary += dt * hancock_update(z, ends, dt * blocks, contact)
    return z, boundary


class ContinuousGate(NonlinearElement):
    """Use analytic sigmoid/slope face values while saving conservative bin averages."""

    trace_fraction = 1.0
    material_fraction = None

    def __init__(self, cells, size, scales, gate, contact=True, *, steepness=10.0):
        super().__init__(cells, size, scales, gate, contact=contact)
        self.args = (*self.args[:-1], trace_table(size, steepness))

    def decode(self, z):
        full = gate_profile(
            z, *self.args, False, self.threshold, self.contact, self.activation, True
        )
        return full[:, 1:-1, :].reshape(-1, 3)

    def rhs(self, z):
        faces = gate_profile(
            z, *self.args, True, self.threshold, self.contact, self.activation, True
        )
        material = self.trace_fraction if self.material_fraction is None else self.material_fraction
        contract_gate_faces(faces, z, self.trace_fraction, material)
        f = shared_flux(faces[:, 0], faces[:, 1], self.contact)
        return (f[:-1] - f[1:]) * (self.cells / self.size), f[0] - f[-1]

    def advance(self, z, count, dt):
        return gated_steps(
            z,
            count,
            dt,
            self.cells // self.size,
            self.args,
            self.threshold,
            self.contact,
            self.activation,
            self.trace_fraction,
            self.trace_fraction if self.material_fraction is None else self.material_fraction,
        )


@njit(cache=True)
def fine_steps(q, count, dt, cells, contact):
    boundary = np.zeros(3)
    for _ in range(count):
        f = shared_flux(q, q, contact)
        stage = q + dt * cells * (f[:-1] - f[1:])
        g = shared_flux(stage, stage, contact)
        q = 0.5 * (q + stage + dt * cells * (g[:-1] - g[1:]))
        boundary += 0.5 * dt * (f[0] - f[-1] + g[0] - g[-1])
    return q, boundary


class BatchedDG0(CompiledDG):
    def advance(self, q, count, dt):
        return fine_steps(q, count, dt, self.cells, self.contact)


class ContinuousModalPOD:
    """Several continuous POD coordinates on one physical element."""

    def __init__(self, cells, basis):
        size, rank = basis.shape
        if cells % size:
            raise ValueError("The learned element must tile the mesh")
        self.cells, self.size = cells, size
        coords = np.r_[0.0, (np.arange(size) + 0.5) / size, 1.0]
        nodes = np.vstack(
            (1.5 * basis[0] - 0.5 * basis[1], basis, 1.5 * basis[-1] - 0.5 * basis[-2])
        )
        # Two Gauss samples integrate the mass exactly on each linear segment.
        mids = 0.5 * (nodes[:-1] + nodes[1:])
        delta = np.diff(nodes, axis=0) / (2 * np.sqrt(3))
        mass = sum(
            q.T @ (q * (np.diff(coords) / 2)[:, None])
            for q in (mids - delta, mids + delta)
        )
        self.nodes = np.linalg.solve(np.linalg.cholesky(mass), nodes.T).T
        # Normalize the constant to match the existing per-block limiter.
        self.nodes /= np.sqrt(size)

        def values(points):
            return np.column_stack([np.interp(points, coords, v) for v in self.nodes.T])

        edges = values(np.linspace(0, 1, size + 1))
        self.bin_basis = 0.25 * (edges[:-1] + 2 * self.nodes[1:-1] + edges[1:])
        nq = min(size, 2 * rank)
        partitions = values(np.linspace(0, 1, nq + 1))
        # Midpoints of modal chords preserve discrete integration by parts for
        # linear fluxes, even when several interpolation segments are lumped.
        self.quad = 0.5 * (partitions[:-1] + partitions[1:])
        self.derivative = np.diff(partitions, axis=0).T

    def encode(self, q):
        return self.bin_basis.T @ q.reshape(-1, self.size, 3)

    def decode(self, z):
        return (self.bin_basis @ z).reshape(-1, 3)

    def limit(self, z):
        return limit_pod(z, self.nodes[:, 1:] @ z[:, 1:], self.size)

    def rhs(self, z):
        left, right = self.nodes[0] @ z, self.nodes[-1] @ z
        shared = shared_flux(left, right, True)
        q = self.quad @ z
        rho, m, e = q[..., 0], q[..., 1], q[..., 2]
        u = m / rho
        p = (GAMMA - 1) * (e - 0.5 * m * u)
        if np.any(rho <= 0) or np.any(p <= 0):
            raise ValueError("Inadmissible volume quadrature state")
        flux = np.stack((m, m * u + p, u * (e + p)), axis=-1)
        rate = self.cells * (
            self.nodes[0, :, None] * shared[:-1, None, :]
            - self.nodes[-1, :, None] * shared[1:, None, :]
            + self.derivative @ flux
        )
        return rate, shared[0] - shared[-1]


def subgroup_table(submeans, bins, steepness=10.0):
    """Interleave exact sigmoid face values and bin averages on a macroelement."""
    averages = sigmoid_table(submeans * bins, steepness)
    fractions = np.arange(1, len(averages) - 1) / (len(averages) - 1)
    intercept = np.log(-np.expm1(-steepness * fractions)) - np.log(
        np.expm1(steepness * (1 - fractions))
    )
    cols = []
    coords = []
    for i in range(submeans + 1):
        coords.append(i / submeans)
        cols.append(np.r_[0.0, expit(intercept + steepness * i / submeans), 1.0])
        if i < submeans:
            for j in range(bins):
                k = i * bins + j
                coords.append((k + 0.5) / (submeans * bins))
                cols.append(averages[:, k])
    return np.column_stack(cols), np.asarray(coords)


@njit(cache=True)
def subgroup_profile(
    z, submeans, args, coords, bins, ends_only, threshold, contact, activation
):
    blocks = len(z) // submeans
    macro = np.zeros((blocks, 3))
    for i in range(len(z)):
        for k in range(3):
            macro[i // submeans, k] += z[i, k] / submeans
    shape = gate_profile(
        macro, *args, False, threshold, contact, activation, True, coords
    )
    nout = 2 if ends_only else bins
    out = np.empty((len(z), nout, 3))
    for i in range(len(z)):
        block = i // submeans
        base = (i % submeans) * (bins + 1)
        avg = np.zeros(3)
        for k in range(3):
            for j in range(bins):
                avg[k] += shape[block, base + 1 + j, k] / bins
        # Bound both the original monotone field profiles and the material
        # reconstruction on this entire element. The same bounds apply to a
        # restricted trace evaluation and to the full piecewise profile.
        low = macro[block].copy()
        high = macro[block].copy()
        for b in range(max(0, block - 1), min(blocks, block + 2)):
            for k in range(3):
                low[k] = min(low[k], macro[b, k])
                high[k] = max(high[k], macro[b, k])
        u = macro[block, 1] / macro[block, 0]
        for k, coeff in ((1, u), (2, 0.5 * u * u)):
            a = macro[block, k] + coeff * (low[0] - macro[block, 0])
            b = macro[block, k] + coeff * (high[0] - macro[block, 0])
            low[k] = min(low[k], a, b)
            high[k] = max(high[k], a, b)
        lower = low - avg
        upper = high - avg
        theta = 1.0
        for attempt in range(48):
            r = z[i, 0] + theta * lower[0]
            e = z[i, 2] + theta * lower[2]
            m = max(abs(z[i, 1] + theta * lower[1]), abs(z[i, 1] + theta * upper[1]))
            if r > 0 and 2 * r * e > m * m:
                break
            theta *= 0.5
        for j in range(nout):
            pos = base + j * (bins + 1) if ends_only else base + 1 + j
            for k in range(3):
                out[i, j, k] = z[i, k] + theta * (shape[block, pos, k] - avg[k])
    return out


@njit(cache=True)
def subgroup_steps(
    z, count, dt, submeans, args, coords, threshold, contact, activation
):
    net = np.zeros(3)
    for _ in range(count):
        ends = subgroup_profile(
            z, submeans, args, coords, 1, True, threshold, contact, activation
        )
        net += dt * hancock_update(z, ends, dt * len(z), contact)
    return z, net


class MultiMeanGate(ContinuousGate):
    """One trained macroelement profile with several independently evolved submeans."""

    def __init__(self, cells, size, scales, gate, submeans, *, steepness=10.0):
        super().__init__(cells, size, scales, gate, steepness=steepness)
        if size % submeans:
            raise ValueError("Subgroups must partition the trained element")
        self.submeans = submeans
        self.bins = size // submeans
        table, self.coords = subgroup_table(submeans, self.bins, steepness)
        self.args = (*self.args[:-1], table)
        table, self.face_coords = subgroup_table(submeans, 1, steepness)
        self.face_args = (*self.args[:-1], table)

    def encode(self, q):
        return q.reshape(-1, self.bins, 3).mean(axis=1)

    def decode(self, z):
        return subgroup_profile(
            z,
            self.submeans,
            self.args,
            self.coords,
            self.bins,
            False,
            self.threshold,
            self.contact,
            self.activation,
        ).reshape(-1, 3)

    def rhs(self, z):
        faces = subgroup_profile(
            z,
            self.submeans,
            self.face_args,
            self.face_coords,
            1,
            True,
            self.threshold,
            self.contact,
            self.activation,
        )
        f = shared_flux(faces[:, 0], faces[:, 1], self.contact)
        return len(z) * (f[:-1] - f[1:]), f[0] - f[-1]

    def advance(self, z, count, dt):
        return subgroup_steps(
            z,
            count,
            dt,
            self.submeans,
            self.face_args,
            self.face_coords,
            self.threshold,
            self.contact,
            self.activation,
        )


@njit(cache=True)
def subgroup_cell_rhs(z, submeans, args, coords, bins, threshold, contact, activation):
    # Group means telescope: only the two outer native bin averages enter.
    cells = subgroup_profile(z, submeans, args, coords, bins, False, threshold, contact, activation)
    f = shared_flux(cells[:, 0], cells[:, -1], contact)
    return len(z) * (f[:-1] - f[1:]), f[0] - f[-1]


@njit(cache=True)
def subgroup_rk2(z, count, dt, submeans, args, coords, bins, threshold, contact, activation):
    net = np.zeros(3)
    for _ in range(count):
        d, first = subgroup_cell_rhs(z, submeans, args, coords, bins, threshold, contact, activation)
        stage = z + dt * d
        d, second = subgroup_cell_rhs(stage, submeans, args, coords, bins, threshold, contact, activation)
        z = 0.5 * (z + stage + dt * d)
        net += 0.5 * dt * (first + second)
    return z, net


class CellAverageGate(MultiMeanGate):
    """Conservative subgroup decoder projected on the native DG(0) residual.

    Use native bin averages at interfaces and SSP-RK2, at every latent rank.
    The continuous-trace Hancock model remains a separate discretization.
    """

    def rhs(self, z):
        return subgroup_cell_rhs(z, self.submeans, self.args, self.coords, self.bins,
                                 self.threshold, self.contact, self.activation)

    def advance(self, z, count, dt):
        return subgroup_rk2(z, count, dt, self.submeans, self.args, self.coords, self.bins,
                            self.threshold, self.contact, self.activation)
