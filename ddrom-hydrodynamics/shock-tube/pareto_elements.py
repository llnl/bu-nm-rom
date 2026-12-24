"""Additional full-DG and Galerkin elements for the Sod cost–accuracy study."""

import numpy as np
from numba import njit
from shock_tube import GAMMA
from sod_elements import limited_modes, numerical_flux, shared_flux


class CommonOutput:
    """Time each solver through the same 41 fine-grid reconstructions and checks."""

    def __init__(self, model, cells):
        self.model = model
        self.cells = cells
        self.ratio, remainder = divmod(cells, model.cells)
        if remainder:
            raise ValueError("Nested uniform meshes are required")
        self.decode_native = model.decode
        self.output_repeat = self.ratio
        self.rhs = model.rhs
        if hasattr(model, "limit"):
            self.limit = model.limit
        if hasattr(model, "advance"):
            self.advance = model.advance

    def encode(self, q):
        if self.ratio > 1:
            q = q.reshape(-1, self.ratio, 3).mean(axis=1)
        return self.model.encode(q)

    def decode(self, z):
        q = self.model.decode(z)
        return q if self.ratio == 1 else np.repeat(q, self.ratio, axis=0)


@njit(cache=True)
def linear_dg_rhs(z, elements, contact, inverse_modal_mass=3.0, trace_fraction=1.0):
    mean, slope = z[0], z[1]
    face_slope = slope if trace_fraction == 1.0 else trace_fraction * slope
    faces = shared_flux(mean - face_slope, mean + face_slope, contact)
    rate = np.empty_like(z)
    # On [-1,1] the two-point Gauss rule has unit weights at ±1/sqrt(3).
    for i in range(elements):
        f0 = f1 = f2 = 0.0
        for node in (-1 / np.sqrt(3.0), 1 / np.sqrt(3.0)):
            rho = mean[i, 0] + node * slope[i, 0]
            m = mean[i, 1] + node * slope[i, 1]
            e = mean[i, 2] + node * slope[i, 2]
            u = m / rho
            p = (GAMMA - 1) * (e - 0.5 * m * u)
            f0 += m
            f1 += m * u + p
            f2 += u * (e + p)
        volume = (f0, f1, f2)
        for k in range(3):
            rate[0, i, k] = elements * (faces[i, k] - faces[i + 1, k])
            rate[1, i, k] = (
                inverse_modal_mass
                * elements
                * (volume[k] - faces[i, k] - faces[i + 1, k])
            )
    return rate, faces[0] - faces[-1]


class LinearDG:
    """Degree-one Legendre DG with transmissive boundaries and a stage slope limiter."""

    def __init__(self, elements, cells, contact=True):
        self.elements, self.cells, self.contact = elements, cells, contact
        bins, remainder = divmod(cells, elements)
        if remainder or bins < 2:
            raise ValueError("DG(1) requires at least two common samples per element")
        self.xi = 2 * (np.arange(bins) + 0.5) / bins - 1

    def encode(self, q):
        blocks = q.reshape(self.elements, -1, 3)
        return np.stack((blocks.mean(axis=1), (self.xi @ blocks) / (self.xi @ self.xi)))

    def decode(self, z):
        return (z[0, :, None, :] + self.xi[:, None] * z[1, :, None, :]).reshape(-1, 3)

    def limit(self, z):
        z[1] = limited_modes(z[0], z[1])
        return z

    def rhs(self, z):
        return linear_dg_rhs(z, self.elements, self.contact)


@njit(cache=True)
def limit_pod(z, deviations, size):
    """Limit each modal fluctuation to adjacent means, then protect pressure."""
    means = z[:, 0, :] / np.sqrt(size)
    for i in range(len(z)):
        mean = means[i]
        theta = np.ones(3)
        for k in range(3):
            left = means[max(0, i - 1), k] - mean[k]
            right = means[min(len(z) - 1, i + 1), k] - mean[k]
            lower, upper = min(0.0, left, right), max(0.0, left, right)
            for j in range(deviations.shape[1]):
                d = deviations[i, j, k]
                if d > 1.0e-14:
                    theta[k] = min(theta[k], upper / d)
                elif d < -1.0e-14:
                    theta[k] = min(theta[k], lower / d)
        contraction = 1.0
        for j in range(deviations.shape[1]):
            dr = theta[0] * deviations[i, j, 0]
            dm = theta[1] * deviations[i, j, 1]
            de = theta[2] * deviations[i, j, 2]
            r, m, e = (
                mean[0] + contraction * dr,
                mean[1] + contraction * dm,
                mean[2] + contraction * de,
            )
            if r <= 0 or 2 * r * e - m * m <= 1.0e-12:
                lo, hi = 0.0, contraction
                for _ in range(32):
                    mid = 0.5 * (lo + hi)
                    r, m, e = mean[0] + mid * dr, mean[1] + mid * dm, mean[2] + mid * de
                    if r > 0 and 2 * r * e - m * m > 1.0e-12:
                        lo = mid
                    else:
                        hi = mid
                contraction = lo
        for k in range(3):
            z[i, 1:, k] *= theta[k] * contraction
    return z


@njit(cache=True)
def projected_cell_fluxes(cells, basis, blocks):
    """Project each tile's boundary and interior DG(0) fluxes onto its tests."""
    faces = shared_flux(blocks[:, 0], blocks[:, -1], True)
    width, rank = basis.shape
    rate = np.empty((len(blocks), rank, 3))
    for i in range(len(blocks)):
        for m in range(rank):
            for k in range(3):
                rate[i, m, k] = basis[0, m] * faces[i, k] - basis[-1, m] * faces[i + 1, k]
        for j in range(width - 1):
            left, right = blocks[i, j], blocks[i, j + 1]
            flux = numerical_flux(left[0], left[1], left[2], right[0], right[1], right[2], True)
            for m in range(rank):
                for k in range(3):
                    rate[i, m, k] += (basis[j + 1, m] - basis[j, m]) * flux[k]
    return cells * rate, faces[0] - faces[-1]


class ModalPOD:
    """Full interior quadrature for a constant and multiple trained orthonormal modes."""

    def __init__(self, cells, basis):
        self.cells = cells
        self.basis = np.ascontiguousarray(basis)
        self.size = basis.shape[0]
        if cells % self.size:
            raise ValueError("POD elements must tile the mesh")

    def encode(self, q):
        return self.basis.T @ q.reshape(-1, self.size, 3)

    def decode(self, z):
        return (self.basis @ z).reshape(-1, 3)

    def limit(self, z):
        if self.basis.shape[1] == self.size:
            # A complete cell-average space uses the native DG(0) stage policy.
            return z
        return limit_pod(z, self.basis[:, 1:] @ z[:, 1:], self.size)

    def rhs(self, z):
        return projected_cell_fluxes(self.cells, self.basis, self.basis @ z)
