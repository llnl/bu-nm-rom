"""Exact space–time comparisons of Rayleigh–Taylor finite-element fields.

The overlay integrates each product on intersections of both triangulations.
The sparse mixed operators act on native RT vectors, including the horizontal
periodic identification and omitted homogeneous velocity wall values.
"""

from dataclasses import dataclass
from math import gcd, lcm
from operator import index

import numpy as np
import scipy.sparse as sp
from skfem.quadrature import get_quadrature_tri


@dataclass(frozen=True)
class Grid:
    """Structured RT mesh descriptor without a solver or matrix factors."""

    n: int
    width: int = 4

    def __post_init__(self):
        object.__setattr__(self, "n", index(self.n))
        object.__setattr__(self, "width", index(self.width))
        if self.n < 2 or self.width < 1:
            raise ValueError("Expected at least two cells per unit and positive domain width")

    @property
    def velocity_size(self):
        return 2 * self.n * self.width * (2 * self.n - 1)

    @property
    def concentration_size(self):
        return self.n * self.width * (self.n + 1)


def _grid(mesh):
    if getattr(mesh, "height", 1.0) != 1.0:
        raise ValueError("Rayleigh–Taylor scoring requires a unit-height domain")
    return Grid(mesh.n, mesh.width)


def _clip(polygon, offset, sign):
    """Keep the closed half-plane satisfying sign * (y - x - offset) <= 0."""
    if not polygon:
        return []
    result = []
    current = polygon[-1]
    distance = sign * (current[1] - current[0] - offset)
    for following in polygon:
        next_distance = sign * (following[1] - following[0] - offset)
        if (distance > 0) != (next_distance > 0):
            fraction = distance / (distance - next_distance)
            result.append(tuple(a + fraction * (b - a) for a, b in zip(current, following)))
        if next_distance <= 0:
            result.append(following)
        current, distance = following, next_distance
    return result


def _overlay(a, b):
    """Measure intersections in one common block of a² and b² source cells.

    Both meshes split each cell from its lower-left to its upper-right corner.
    As in the earlier Kelvin–Helmholtz comparison, every rectangular overlay
    cell is clipped by each source diagonal before triangulation.
    """
    size = lcm(a, b)
    left_step, right_step = size // a, size // b
    bounds = sorted(set(range(0, size + 1, left_step)) | set(range(0, size + 1, right_step)))
    intervals = list(zip(bounds, bounds[1:]))
    triangles, left_cells, right_cells = [], [], []
    for x0, x1 in intervals:
        i, ii = x0 // left_step, x0 // right_step
        for y0, y1 in intervals:
            j, jj = y0 // left_step, y0 // right_step
            rect = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
            for half, sign in enumerate((1, -1)):
                left = _clip(rect, (j - i) * left_step, sign)
                for other_half, other_sign in enumerate((1, -1)):
                    intersection = _clip(left, (jj - ii) * right_step, other_sign)
                    for q, r in zip(intersection[1:], intersection[2:]):
                        p = intersection[0]
                        jacobian = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
                        if jacobian > 0:
                            triangles.append((p, q, r))
                            left_cells.append((i, j, half))
                            right_cells.append((ii, jj, other_half))
    return np.asarray(triangles, dtype=float) / size, np.asarray(left_cells), np.asarray(right_cells)


_VERTICES = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [0, 1], [1, 1]]], dtype=int)
_GRADIENT = np.array([[[-1, 0], [1, -1], [0, 1]], [[0, -1], [-1, 1], [1, 0]]], dtype=float)
_EDGE_START = np.array([0, 1, 2])
_EDGE_END = np.array([1, 2, 0])


def _functions(grid, triangles, points):
    i, j, half = triangles.T
    x = grid.n * points[..., 0] - i[:, None]
    y = grid.n * points[..., 1] - j[:, None]
    lower = half[:, None] == 0
    p1 = np.stack((1. - np.where(lower, x, y), np.where(lower, x - y, y - x),
                   np.where(lower, y, x)), axis=-1)
    gradient = grid.n * _GRADIENT[half, None]
    first, second = _EDGE_START, _EDGE_END
    p2 = np.concatenate((p1 * (2. * p1 - 1.), 4. * p1[..., first] * p1[..., second]), axis=-1)
    derivative = np.concatenate(((4. * p1[..., None] - 1.) * gradient,
                                 4. * (p1[..., first, None] * gradient[..., second, :]
                                       + p1[..., second, None] * gradient[..., first, :])), axis=-2)
    return p1, p2, derivative[..., 0], derivative[..., 1]


def _indices(grid, triangles, blocks, cells_per_block):
    corners = _VERTICES[triangles[:, 2]]
    vertices = cells_per_block * blocks[:, None, None, :] + triangles[None, :, None, :2] + corners[None]
    nx = grid.width * grid.n
    c_dofs = vertices[..., 1] * nx + vertices[..., 0] % nx

    edges = vertices[..., _EDGE_START, :] + vertices[..., _EDGE_END, :]
    x, y = np.moveaxis(np.concatenate((2 * vertices, edges), axis=-2), -1, 0)
    u_dofs = (y - 1) * (2 * nx) + x % (2 * nx)
    u_dofs[(y == 0) | (y == 2 * grid.n)] = -1
    return c_dofs.astype(np.int32), u_dofs.astype(np.int32)


def _assembly(left_dofs, right_dofs, left_size, right_size, weight):
    shape = (*left_dofs.shape, right_dofs.shape[-1])
    rows = np.broadcast_to(left_dofs[..., :, None], shape).ravel()
    cols = np.broadcast_to(right_dofs[..., None, :], shape).ravel()
    active = (rows >= 0) & (cols >= 0)
    rows, cols = rows[active], cols[active]

    def operator(left, right):
        local = np.einsum("tqi,tq,tqj->tij", left, weight, right, optimize=True)
        values = np.tile(local.ravel(), len(left_dofs))[active]
        return sp.coo_matrix((values, (rows, cols)), shape=(left_size, right_size)).tocsr()

    return operator


@dataclass
class _Operators:
    velocity_mass: sp.csr_matrix
    curl: sp.csr_matrix
    concentration_mass: sp.csr_matrix

    @classmethod
    def integrate(cls, left, right):
        """Construct mixed mass and curl Gram operators in native ordering."""
        if left.width != right.width:
            raise ValueError("Candidate and reference widths must agree")
        count = gcd(left.n, right.n)
        a, b = left.n // count, right.n // count
        vertices, left_cells, right_cells = _overlay(a, b)
        vertices /= count
        first = vertices[:, 1] - vertices[:, 0]
        second = vertices[:, 2] - vertices[:, 0]
        jacobian = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        np.testing.assert_allclose(jacobian.sum() * count**2 / 2., 1., atol=5e-14, rtol=0.)
        quad, weights = get_quadrature_tri(4)
        points = vertices[:, None, 0] + first[:, None] * quad[0, :, None] + second[:, None] * quad[1, :, None]
        weights = jacobian[:, None] * weights
        blocks = np.indices((left.width * count, count)).reshape(2, -1).T
        c_dofs, u_dofs = _indices(left, left_cells, blocks, a)
        C_dofs, U_dofs = _indices(right, right_cells, blocks, b)
        psi, phi, x, y = _functions(left, left_cells, points)
        Psi, Phi, X, Y = _functions(right, right_cells, points)

        assemble = _assembly(u_dofs, U_dofs, left.velocity_size, right.velocity_size, weights)
        curl = sp.bmat(((assemble(y, Y), assemble(-y, X)), (assemble(x, -Y), assemble(x, X))), format="csr")
        velocity_mass = assemble(phi, Phi)
        del assemble
        assemble = _assembly(c_dofs, C_dofs, left.concentration_size, right.concentration_size, weights)
        return cls(velocity_mass, curl, assemble(psi, Psi))

    def inner(self, left_velocity, left_c, right_velocity, right_c):
        count = len(left_velocity)
        result = np.empty((count, 3))
        size = left_velocity.shape[1] // 2
        other = right_velocity.shape[1] // 2

        def contract(left, matrix, right):
            return np.einsum("ij,ji->i", left, matrix @ right.T)

        for offset in range(0, count, 4):
            rows = slice(offset, offset + 4)
            left, right = left_velocity[rows], right_velocity[rows]
            result[rows, 0] = (contract(left[:, :size], self.velocity_mass, right[:, :other])
                               + contract(left[:, size:], self.velocity_mass, right[:, other:]))
            result[rows, 1] = contract(left, self.curl, right)
            result[rows, 2] = contract(left_c[rows], self.concentration_mass, right_c[rows])
        return result

    def inner_concentration(self, left, right):
        return np.concatenate([np.einsum("ij,ji->i", left[i:i+4], self.concentration_mass @ right[i:i+4].T)
                               for i in range(0, len(left), 4)])


def _error_squared(candidate, reference, cross):
    squared = candidate + reference - 2. * cross
    if np.any(squared < -2e-11 * np.maximum(candidate, reference)):
        raise ArithmeticError("Common-refinement integration produced a materially negative error energy")
    return np.maximum(squared, 0.)


def _metrics(times, error, reference):
    if not (np.isfinite(error).all() and np.isfinite(reference).all()):
        raise ArithmeticError("Nonfinite trajectory norm")
    error = np.maximum(error, 0.)
    reference = np.maximum(reference, 0.)
    reference_peak = np.max(reference)
    energy = np.trapezoid(reference, x=times)
    peak_error = np.max(error)

    def ratio(numerator, denominator):
        return float(np.sqrt(numerator / denominator)) if denominator > 0. else None

    return {"space_time_relative_l2": ratio(np.trapezoid(error, x=times), energy),
            "terminal_relative_l2": ratio(error[-1], reference[-1]),
            "maximum_relative_to_peak_reference": ratio(peak_error, reference_peak),
            "space_time_absolute_l2": float(np.sqrt(np.trapezoid(error, x=times)))}


def _trajectory(mesh, times, u, c):
    times, u, c = (np.asarray(array, dtype=float) for array in (times, u, c))
    if (times.ndim != 1 or len(times) < 2 or np.any(np.diff(times) <= 0.)
            or u.shape != (len(times), 2 * mesh.velocity_size)
            or c.shape != (len(times), mesh.concentration_size)
            or not all(np.isfinite(arr).all() for arr in (times, u, c))):
        raise ValueError("Expected ordered finite samples in the native RT velocity and scalar layouts")
    return times, u, c


class Scorer:
    """Score full or reduced trajectories against one fixed fine FEM reference."""

    def __init__(self, reference_mesh, ref_times, ref_u, ref_c):
        self.reference = _grid(reference_mesh)
        self.times, self.u, self.c = _trajectory(self.reference, ref_times, ref_u, ref_c)
        self.change = self.c - self.c[0]
        self.native = _Operators.integrate(self.reference, self.reference)
        self.energy = self.native.inner(self.u, self.c, self.u, self.c)
        self.change_energy = self.native.inner_concentration(self.change, self.change)
        self.candidate = None
        self.mixed = None
        self.candidate_native = None

    def score(self, candidate_mesh, times, u, c):
        candidate = _grid(candidate_mesh)
        times, u, c = _trajectory(candidate, times, u, c)
        if times.shape != self.times.shape or not np.allclose(times, self.times, atol=2e-12, rtol=0.):
            raise ValueError("Candidate and reference must share the same output times")
        if candidate.width != self.reference.width:
            raise ValueError("Candidate and reference widths must agree")
        change = c - c[0]
        if candidate == self.reference:
            du, dc = u - self.u, c - self.c
            field_error = self.native.inner(du, dc, du, dc)
            delta = change - self.change
            change_error = self.native.inner_concentration(delta, delta)
        else:
            if candidate != self.candidate:
                # Limit each sweep process to a single active candidate operator cache.
                self.candidate = None
                self.mixed = self.candidate_native = None
                self.mixed = _Operators.integrate(candidate, self.reference)
                self.candidate_native = _Operators.integrate(candidate, candidate)
                self.candidate = candidate
            field_error = _error_squared(self.candidate_native.inner(u, c, u, c), self.energy,
                                         self.mixed.inner(u, c, self.u, self.c))
            change_error = _error_squared(self.candidate_native.inner_concentration(change, change),
                                          self.change_energy,
                                          self.mixed.inner_concentration(change, self.change))
        squared = np.column_stack((field_error, change_error))
        energy = np.column_stack((self.energy, self.change_energy))
        names = ("velocity", "vorticity", "concentration", "concentration_normalized_by_evolution")
        return {key: _metrics(self.times, error, reference)
                for key, error, reference in zip(names, squared.T, energy.T)}

    def score_archive(self, path, n):
        """Read a trajectory archive containing native `times`, `u`, and `c`."""
        with np.load(path, allow_pickle=False) as archive:
            return self.score(Grid(n, self.reference.width), archive["times"], archive["u"], archive["c"])
