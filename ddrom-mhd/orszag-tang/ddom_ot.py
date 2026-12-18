"""Domain-decomposed full-order residual for periodic planar ideal MHD."""
from dataclasses import dataclass, field
from functools import cached_property
from numbers import Integral
from time import perf_counter

import numpy as np
from scipy import sparse

from athena_ot import AthenaBlock, HALO
from ot_jacobian import (JacobianPhase, LinearizationCache, ResidualPhase,
                         difference_matrix, spatial_jacobian)


@dataclass(frozen=True)
class OTDDFOMModel:
    """Equal rectangular tiles in x-fastest order, with no duplicated unknowns.

    Canonical shape is (6, ny, nx). DD shape is (nsub_y*nsub_x, 6, sy, sx).
    Channels are density, x and y momentum, total energy, left Bx, bottom By.
    """

    nx: int
    ny: int
    nsub_x: int = 1
    nsub_y: int = 1
    lx: float = 1.0
    ly: float = 1.0
    gamma: float = 5 / 3
    vortex: bool = False
    _generation: int = field(default=0, init=False, repr=False, compare=False)

    def __post_init__(self):
        for n, count in ((self.nx, self.nsub_x), (self.ny, self.nsub_y)):
            if not (isinstance(n, Integral) and isinstance(count, Integral) and count > 0
                    and n % count == 0 and n // count >= 4):
                raise ValueError("Each axis must divide evenly into tiles of at least 4 cells")
        if not (np.isfinite([self.lx, self.ly, self.gamma]).all()
                and self.lx > 0 and self.ly > 0 and self.gamma > 1):
            raise ValueError("Require finite positive lengths and gamma > 1")

    @property
    def shape(self):
        return self.nsub_x * self.nsub_y, 6, self.ny // self.nsub_y, self.nx // self.nsub_x

    @cached_property
    def _block(self):
        _, _, sy, sx = self.shape
        return AthenaBlock(sx, sy, self.lx / self.nsub_x, self.ly / self.nsub_y,
                           self.gamma, vortex=self.vortex)

    def from_fom_state(self, q):
        """Permute a canonical state into contiguous, independently owned tiles."""
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (6, self.ny, self.nx):
            raise ValueError(f"Expected canonical shape {(6, self.ny, self.nx)}")
        _, _, sy, sx = self.shape
        tiles = q.reshape(6, self.nsub_y, sy, self.nsub_x, sx).transpose(1, 3, 0, 2, 4)
        return np.ascontiguousarray(tiles.reshape(self.shape))

    def _state(self, q):
        q = np.asarray(q, dtype=np.float64)
        if q.shape != self.shape or not np.isfinite(q).all():
            raise ValueError(f"Expected a finite DD state of shape {self.shape}")
        return q

    def to_fom_state(self, q):
        """Scatter owned tiles into canonical order."""
        _, _, sy, sx = self.shape
        tiles = self._state(q).reshape(self.nsub_y, self.nsub_x, 6, sy, sx)
        return tiles.transpose(2, 0, 3, 1, 4).reshape(6, self.ny, self.nx)

    def _window(self, values, sid, low, high):
        """Gather a haloed tile directly from its owners, including diagonal neighbors."""
        _, _, sy, sx = self.shape
        by, bx = divmod(sid, self.nsub_x)
        iy = (by * sy + np.arange(-low, sy + high)) % self.ny
        ix = (bx * sx + np.arange(-low, sx + high)) % self.nx
        row, j = divmod(iy[:, None], sy)
        col, i = divmod(ix, sx)
        return values[row * self.nsub_x + col, :, j, i].transpose(2, 0, 1)

    def rhs(self, q, dt, order=2):
        """Return L(q,dt), the conservative time derivative in DD ordering."""
        q = self._state(q)
        nt, _, sy, sx = self.shape
        faces = np.empty((nt, 9, sy, sx))
        for sid in range(nt):
            # One extra sample on each high side completes the outer staggered face.
            padded = self._window(q, sid, HALO, HALO + 1)
            faces[sid] = self._block.evaluate(padded, dt, order)

        return self._divergence(faces)

    def _divergence(self, faces):
        # The right/top fluxes and EMFs come from the adjacent owners. Both
        # subdomains use the same floating-point value at a common interface.
        nt = self.shape[0]
        dx, dy = self.lx / self.nx, self.ly / self.ny
        result = np.empty(self.shape)
        for sid in range(nt):
            flux = self._window(faces, sid, 0, 1)
            fx, fy, ez = flux[:4], flux[4:8], flux[8]
            result[sid, :4] = (-np.diff(fx[:, :-1, :], axis=2) / dx
                               - np.diff(fy[:, :, :-1], axis=1) / dy)
            result[sid, 4] = -np.diff(ez[:, :-1], axis=0) / dy
            result[sid, 5] = np.diff(ez[:-1, :], axis=1) / dx
        return result

    def rhs_jvp(self, q, direction, dt, order=2):
        """Apply the spatial Jacobian without materializing a matrix."""
        q, v = self._state(q), self._state(direction)
        nt, _, sy, sx = self.shape
        faces = np.empty((nt, 9, sy, sx))
        for sid in range(nt):
            faces[sid] = self._block.tangent(
                self._window(q, sid, HALO, HALO + 1), dt, order,
                self._window(v, sid, HALO, HALO + 1))
        return self._divergence(faces)

    def backward_euler_jvp(self, new, direction, dt):
        """Apply I - dt * dL₂/dq at the trial state, with old state and dt fixed."""
        v = self._state(direction)
        return v - dt * self.rhs_jvp(new, v, dt)

    @cached_property
    def _difference_matrix(self):
        return difference_matrix(self)

    def rhs_jacobian(self, q, dt, order=2):
        """Spatial Jacobian in flattened DD ordering, as a SciPy CSR matrix."""
        return spatial_jacobian(self, self._state(q), dt, order)

    def backward_euler_jacobian(self, new, dt):
        """Derivative of the implicit residual with respect to the trial state."""
        spatial = self.rhs_jacobian(new, dt)
        return sparse.eye(spatial.shape[0], format="csr") - dt * spatial

    def assemble_residual_phase(self, x_new, x_old, *, t_new, dt):
        """Burgers-style backward-Euler residual phase for flat DD solver vectors."""
        start = perf_counter()
        if not np.isfinite(t_new):
            raise ValueError("t_new must be finite")

        def unpack(x):
            x = np.asarray(x, dtype=np.float64)
            return x.reshape(self.shape) if x.ndim == 1 else self._state(x)

        trial = unpack(x_new).copy()
        trial.setflags(write=False)
        residual = self.backward_euler_residual(trial, unpack(x_old), dt)
        object.__setattr__(self, "_generation", self._generation + 1)
        cache = LinearizationCache(self, self._generation, trial, float(dt))
        metadata = {"jacobian_materialized": False, "t_new": t_new, "dt": dt}
        return ResidualPhase(residual.ravel(), perf_counter() - start, metadata), cache

    def assemble_jacobian_phase(self, cache):
        """Consume the most recent trial exactly once, on its originating model."""
        start = perf_counter()
        if not isinstance(cache, LinearizationCache) or cache.model_token is not self:
            raise ValueError("Cache belongs to a different OT model")
        if cache.generation != self._generation:
            raise RuntimeError("Residual cache is stale")
        if cache.consumed:
            raise RuntimeError("Residual cache already consumed")
        cache.consumed = True
        matrix = self.backward_euler_jacobian(cache.trial, cache.dt)
        return JacobianPhase(matrix, perf_counter() - start, {"nnz": matrix.nnz})

    def step(self, old, dt):
        """Athena++ VL2. Refresh all neighbor data at the predictor state."""
        old = self._state(old)
        half = old + (0.5 * dt) * self.rhs(old, dt, order=1)
        return old + dt * self.rhs(half, dt, order=2)

    def residual(self, new, old, dt):
        """Fully discrete native VL2 defect for any proposed end state."""
        return self._state(new) - self.step(old, dt)

    def residual_jacobian(self):
        """The explicit VL2 defect is affine in its trial state at fixed old and dt."""
        return sparse.eye(int(np.prod(self.shape)), format="csr")

    def step_jvp(self, old, direction, dt):
        """Derivative of the two-stage VL2 prediction with respect to the old state."""
        old, v = self._state(old), self._state(direction)
        half = old + (0.5 * dt) * self.rhs(old, dt, order=1)
        dhalf = v + (0.5 * dt) * self.rhs_jvp(old, v, dt, order=1)
        return v + dt * self.rhs_jvp(half, dhalf, dt, order=2)

    def backward_euler_residual(self, new, old, dt):
        """Optional nonlinear DD residual as in Burgers, evaluated at the new state."""
        new = self._state(new)
        return new - self._state(old) - dt * self.rhs(new, dt, order=2)

    def div_b(self, q):
        """Discrete magnetic divergence in canonical cell order."""
        bx, by = self.to_fom_state(q)[4:6]
        return ((np.roll(bx, -1, axis=1) - bx) / (self.lx / self.nx)
                + (np.roll(by, -1, axis=0) - by) / (self.ly / self.ny))
