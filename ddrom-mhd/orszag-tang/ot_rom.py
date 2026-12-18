"""Shared local OT POD with the bu-nm-rom two-phase Gauss–Newton solver."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsmr

from ddom_burgers.api import NormalMatrixPhaseEvaluation, ReducedResidualGradientEvaluation
from ddom_burgers.ddrom import (GaussNewtonConfig, ReducedLinearSolverConfig,
                               solve_gauss_newton_time_step)
from ddom_burgers.grid import CellCenteredGrid

from ot_jacobian import flux_jacobian_blocks


@dataclass(frozen=True)
class TileLayout:
    nsub: int
    local_size: int

    @property
    def size(self):
        return self.nsub * self.local_size

    @property
    def state_size(self):
        return self.size

    def state_slice(self, sid):
        return slice(sid * self.local_size, (sid + 1) * self.local_size)

    def to_canonical_dict(self):
        return {"nsub": self.nsub, "local_size": self.local_size, "ordering": "tile-major"}


@dataclass
class ROMCache:
    model_token: object
    generation: int
    blocks: tuple
    consumed: bool = False


def _vector(x, size):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (size,) or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite vector of length {size}")
    return x


class OTDDROMModel:
    """One reduced vector per tile, coupled through the complete physical residual."""

    def __init__(self, fom, reference, pod):
        self.fom = fom
        self.pod = pod
        self.grid = CellCenteredGrid(-fom.lx/2, fom.lx/2, -fom.ly/2, fom.ly/2, fom.nx, fom.ny)
        nt, _, sy, sx = fom.shape
        self.state_layout = TileLayout(nt, 6 * sy * sx)
        self.reduced_layout = TileLayout(nt, pod.rank)
        self.reference = fom._state(reference).flatten()
        self.reference.setflags(write=False)
        self.decoder = pod.decoder(fom)
        self._generation = 0

    def encode_global(self, x):
        """Least-squares projection in the six physical fields."""
        x = np.asarray(x, dtype=np.float64)
        if x.shape == self.fom.shape:
            x = x.ravel()
        delta = _vector(x, self.state_layout.size) - self.reference
        if self.pod.representation == "state":
            return self.decoder.T @ delta
        # The curl couples boundary DOFs and removes local orthonormality.
        result = lsmr(self.decoder, delta, atol=1e-13, btol=1e-13,
                      maxiter=3*self.reduced_layout.size)
        if result[1] not in (0, 1, 2, 4, 5):
            raise RuntimeError(f"POD projection failed with LSMR status {result[1]}")
        return result[0]

    def decode_global(self, z):
        return self.reference + self.decoder @ _vector(z, self.reduced_layout.size)

    def assemble_residual_gradient_phase(self, z_new, x_old, *, t_new, dt):
        """Accumulate g = sum W_s.T R_s for owned residual rows on each tile."""
        start = perf_counter()
        if not np.isfinite(t_new):
            raise ValueError("t_new must be finite")
        m = self.fom
        x = self.decode_global(z_new)
        trial = x.reshape(m.shape)
        previous = _vector(x_old, self.state_layout.size).reshape(m.shape)
        residual = m.backward_euler_residual(trial, previous, dt).ravel()

        # Project the owned flux derivatives before taking differences. No
        # full-order square Jacobian or global dense reduced Jacobian is needed.
        flux = sparse.vstack([block @ self.decoder
                              for block in flux_jacobian_blocks(m, trial, dt, 2)], format="csr")
        gradient = np.zeros(self.reduced_layout.size)
        blocks = []
        for sid in range(self.state_layout.nsub):
            rows = self.state_layout.state_slice(sid)
            w = self.decoder[rows] - dt * (m._difference_matrix[rows] @ flux)
            gradient += w.T @ residual[rows]
            blocks.append(w)
        if not np.isfinite(gradient).all():
            raise FloatingPointError("Nonfinite OT reduced gradient")
        self._generation += 1
        cache = ROMCache(self, self._generation, tuple(blocks))
        info = {"normal_matrix_materialized": False, "t_new": t_new, "dt": dt}
        evaluation = ReducedResidualGradientEvaluation(
            x, residual, gradient, perf_counter() - start, info)
        return evaluation, cache

    def assemble_normal_matrix_phase(self, cache, *, matrix_format):
        """Accumulate H = sum W_s.T W_s with off-tile blocks retained."""
        start = perf_counter()
        if not isinstance(cache, ROMCache) or cache.model_token is not self:
            raise ValueError("Cache belongs to a different OT reduced model")
        if cache.generation != self._generation:
            raise RuntimeError("Reduced cache is stale")
        if cache.consumed:
            raise RuntimeError("Reduced cache already consumed")
        if matrix_format not in ("dense", "csr", "csc", "csc_lower"):
            raise ValueError("Use a dense or sparse direct reduced solver")
        cache.consumed = True
        size = self.reduced_layout.size
        normal = sparse.csr_matrix((size, size))
        for block in cache.blocks:
            normal += block.T @ block
        if matrix_format == "dense":
            normal = normal.toarray()
        elif matrix_format == "csc":
            normal = normal.tocsc()
        elif matrix_format == "csc_lower":
            normal = sparse.tril(normal, format="csc")
        return NormalMatrixPhaseEvaluation(normal, matrix_format, perf_counter() - start, {})

    def step(self, z_old, dt, *, t_new, config=None, solver="dense_direct"):
        """Advance from the decoded old state. Propagate any failed nonlinear solve."""
        if config is None:
            config = GaussNewtonConfig(absolute_gradient_tolerance=1e-10,
                                       relative_gradient_tolerance=1e-8,
                                       relative_residual_change_tolerance=1e-4,
                                       hessian_symmetry_tolerance=1e-12, max_iterations=20)
        result, decoded, _ = solve_gauss_newton_time_step(
            self, z_old, self.decode_global(z_old), t_new=t_new, dt=dt,
            gauss_newton_config=config, linear_solver_config=ReducedLinearSolverConfig(solver))
        if result.status != "converged":
            raise RuntimeError(f"OT Gauss–Newton failed at t={t_new:g}: {result.failure_reason}")
        if result.records and result.records[-1].residual_rel >= 1:
            raise RuntimeError(f"OT Gauss–Newton did not reduce the residual at t={t_new:g}")
        return result, decoded.reshape(self.fom.shape)
