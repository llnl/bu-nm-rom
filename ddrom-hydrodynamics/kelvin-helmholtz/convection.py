"""Exact degree-five skew convection for full and local reduced velocities."""

import ctypes
from functools import lru_cache
from hashlib import sha256
from time import perf_counter

import numpy as np
import skfem as fe

from native import compile_kernel
from tiles import _grid_order


def triangle_rule():
    """Return the positive seven-point degree-five rule on the unit triangle."""
    root = np.sqrt(15.)
    a, b = (6. + root) / 21., (6. - root) / 21.
    points = np.array([[1. / 3., a, a, 1. - 2. * a, b, b, 1. - 2. * b],
                       [1. / 3., a, 1. - 2. * a, a, b, 1. - 2. * b, b]])
    weights = np.r_[9. / 80., np.repeat((155. + root) / 2400., 3),
                   np.repeat((155. - root) / 2400., 3)]
    return points, weights


@lru_cache(maxsize=1)
def _degree5_kernel():
    library, metadata = compile_kernel("degree5_convection.c", contraction="fast")
    kernel = library.assemble_degree5
    ints = np.ctypeslib.ndpointer(dtype=np.intc, flags="C_CONTIGUOUS")
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    kernel.argtypes = [ctypes.c_int, ctypes.c_int, ints, ints] + [doubles] * 6
    kernel.restype = None
    return kernel, metadata


def convection_evaluator(fem):
    """Return a drop-in evaluator for the periodic affine Taylor–Hood mesh."""
    basis = fem.V
    if basis.Nbfun != 6 or basis.X.shape[0] != 2 or basis.mapping.invA.ndim != 3:
        raise ValueError("Degree-five convection requires six-node affine P2 triangles")
    ndof = fem.P.shape[1]
    geometry = np.column_stack((np.moveaxis(basis.mapping.invA, 2, 0).reshape(-1, 4),
                                np.abs(basis.mapping.detA)))
    transforms, groups, counts = np.unique(geometry, axis=0, return_inverse=True, return_counts=True)
    group_ends = np.ascontiguousarray(np.cumsum(counts), dtype=np.intc)
    grouped_indices = np.argsort(groups.ravel(), kind="stable")
    connectivity = np.ascontiguousarray(fem.P.indices[basis.element_dofs[:, grouped_indices].T], dtype=np.intc)

    points, weights = triangle_rule()
    tabulation = [basis.elem.lbasis(points, index) for index in range(basis.Nbfun)]
    phi = np.stack([values for values, _ in tabulation])
    grad_xi, grad_eta = np.moveaxis(np.stack([grad for _, grad in tabulation]), 1, 0)
    # The eighth SIMD lane has zero value, gradient, and integration weight.
    values = np.ascontiguousarray(np.pad(phi, ((0, 0), (0, 1))))
    grad_ref = np.stack([np.pad(grad, ((0, 0), (0, 1))) for grad in (grad_xi, grad_eta)])
    grad_phys = np.einsum("gij,imq->gjmq", transforms[:, :4].reshape(-1, 2, 2), grad_ref)
    grad_x = np.ascontiguousarray(grad_phys[:, 0])
    grad_y = np.ascontiguousarray(grad_phys[:, 1])
    weighted_test = np.ascontiguousarray(transforms[:, 4, None, None] * values * np.r_[weights, 0.])

    kernel, metadata = _degree5_kernel()
    num_groups = len(counts)

    def evaluate(velocity):
        if velocity.shape != (2, ndof):
            raise ValueError(f"Expected a velocity array of shape {(2, ndof)}")
        state = np.ascontiguousarray(velocity, dtype=np.float64)
        load = np.zeros_like(state)
        kernel(num_groups, ndof, group_ends, connectivity, values, grad_x, grad_y, weighted_test, state, load)
        return load

    evaluate.provenance = {"backend": "C exact affine P2 degree-five element assembly",
                           "exact_degree": 5, "active_quadrature_points": 7,
                           "quadrature_lanes": 8, "geometry_groups": num_groups,
                           "element_count": len(connectivity), **metadata}
    return evaluate


def point_geometry(tile):
    """Return x-fast element nodes, physical P2 tables, and unscaled FE weights.

    Tables have axes (element, local node, quadrature point). Weights have
    axes (element, quadrature point) and include the physical Jacobian.
    """
    grid = np.arange(tile.m + 1) / tile.n
    mesh = fe.MeshTri.init_tensor(grid, grid)
    basis = fe.Basis(mesh, fe.ElementTriP2(), quadrature=triangle_rule())
    ordering = np.argsort(_grid_order(basis, 2 * tile.n))
    nodes = np.ascontiguousarray(ordering[basis.element_dofs.T])
    fields = [values[0] for values in basis.basis]
    phi = np.stack(fields, axis=1)
    dx = np.stack([field.grad[0] for field in fields], axis=1)
    dy = np.stack([field.grad[1] for field in fields], axis=1)
    return nodes, phi, dx, dy, basis.dx


def preintegrate(tile):
    """Integrate the antisymmetric element tensor and pack identical geometries."""
    elements, phi, dx, dy, weights = point_geometry(tile)
    n_elements = len(elements)
    tables = np.column_stack([table.reshape(n_elements, -1) for table in (phi, dx, dy, weights)])
    _, representative, groups, counts = np.unique(tables, axis=0, return_index=True,
                                                   return_inverse=True, return_counts=True)
    j, k = np.triu_indices(6, 1)
    values, weighted = phi[representative], phi[representative] * weights[representative, None, :]
    tensor = np.zeros((len(representative), len(j), 16))
    for component, derivative in enumerate((dx[representative], dy[representative])):
        # Pair (j,k) contributes with opposite signs to the k and j test rows.
        skew = derivative[:, j] * weighted[:, k] - derivative[:, k] * weighted[:, j]
        tensor[:, :, 8 * component:8 * component + 6] = .5 * (skew @ values.swapaxes(-1, -2))

    scalar_nodes = (2 * tile.m + 1)**2
    interior, trace = tile.interior[:len(tile.interior) // 2], tile.boundary[:len(tile.boundary) // 2]
    assert np.array_equal(tile.interior[len(interior):], interior + scalar_nodes)
    assert np.array_equal(tile.boundary[len(trace):], trace + scalar_nodes)
    positions = np.empty(scalar_nodes, dtype=np.intc)
    positions[interior] = np.arange(len(interior), dtype=np.intc)
    positions[trace] = ~np.arange(len(trace), dtype=np.intc)
    order = np.argsort(groups.ravel(), kind="stable")
    group_ends = np.ascontiguousarray(np.cumsum(counts), dtype=np.intc)
    connectivity = np.ascontiguousarray(positions[elements[order]], dtype=np.intc)
    return group_ends, connectivity, tensor, len(interior), len(trace)


@lru_cache(maxsize=1)
def _tile_kernel():
    library, metadata = compile_kernel("direct_interleaved.c", contraction="fast")
    evaluate = library.interleaved_tile_tensor_convection
    ints = np.ctypeslib.ndpointer(dtype=np.intc, flags="C_CONTIGUOUS")
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    evaluate.argtypes = [ctypes.c_int] * 4 + [ints] * 2 + [doubles] * 7
    evaluate.restype = None
    return evaluate, metadata


class RectangularConvection:
    """Apply the exact preintegrated skew tensor on each rectangular-grid tile."""

    def __init__(self, model, origin, decoder=None):
        started = perf_counter()
        self.model, self.decoder = model, decoder
        tile = model.tile
        if origin.shape != (2, 4 * model.nx * model.ny) or not np.isfinite(origin).all():
            raise ValueError("Initial velocity does not match the rectangular periodic mesh")
        self.groups, self.connectivity, original, ni, nb = preintegrate(tile)
        self.tensor = np.zeros((len(self.groups), 12, 16))
        self.tensor[:, :6, :15] = original[:, :, :6].swapaxes(1, 2)
        self.tensor[:, 6:, :15] = original[:, :, 8:14].swapaxes(1, 2)
        coords = model.nodes.reshape(-1, model.nodes.shape[-1])
        self.sizes = (len(coords), ni, nb, len(self.groups))
        self.test_lift = np.ascontiguousarray(model._T)
        self.trial_lift = (self.test_lift if decoder is None
                           else np.column_stack((self.test_lift, decoder.correction_modes)))
        self.origin_interior = np.ascontiguousarray(origin.ravel()[coords[:, tile.interior]])
        self.origin_trace = np.ascontiguousarray(origin.ravel()[coords[:, tile.boundary]])
        nodes = np.where(self.connectivity >= 0, self.connectivity, ni + ~self.connectivity)
        self.node_offsets = np.ascontiguousarray(2 * nodes, dtype=np.intc)
        self.interior_load = np.empty_like(self.origin_interior)
        self.trace_load = np.empty_like(self.origin_trace)
        self.packed_velocity = np.empty((ni + nb, 2))
        self.packed_load = np.empty_like(self.packed_velocity)
        self.kernel, compiled = _tile_kernel()
        self.provenance = {
            "backend": "Exact preintegrated P2 two-pair contraction with interleaved nodes",
            "exact_degree": 5, "element_count": len(coords) * len(self.connectivity),
            "convection_workers": 1, "node_layout": "interleaved u,v with pre-offset connectivity",
            "tensor_sha256": sha256(self.tensor.tobytes()).hexdigest(),
            "original_tensor_sha256": sha256(original.tobytes()).hexdigest(),
            "node_offsets_sha256": sha256(self.node_offsets.tobytes()).hexdigest(),
            "precomputation_seconds": perf_counter() - started, **compiled,
        }

    def __call__(self, state):
        if state.shape != self.model.shape:
            raise ValueError(f"Expected reduced state shape {self.model.shape}")
        local = state.ravel()[self.model._vi]
        trial = (local if self.decoder is None else np.column_stack((local, self.decoder.coefficients(local))))
        interior = trial @ self.trial_lift.T
        interior += self.origin_interior
        trace = self.origin_trace + local[:, self.model.r:]
        self.kernel(*self.sizes, self.groups, self.node_offsets, self.tensor, interior, trace,
                    self.interior_load, self.trace_load, self.packed_velocity, self.packed_load)
        reduced = self.interior_load @ self.test_lift
        reduced[:, self.model.r:] += self.trace_load
        return self.model._scatter(reduced)
