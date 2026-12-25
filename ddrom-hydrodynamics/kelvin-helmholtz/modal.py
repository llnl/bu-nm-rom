"""Pressure-nullspace Fourier operators and reduced IMEX time integration."""

import ctypes
from functools import lru_cache
from time import perf_counter

import numpy as np
import scipy.linalg as la
from scipy.fft import irfft2, rfft2

from native import compile_kernel
from tiles import _fourier_map


def _matvec(a, b):
    return (a @ b[..., None])[..., 0]


def _adjoint(matrix):
    return matrix.conj().swapaxes(-1, -2)


def _hermitian(matrix):
    return (matrix + _adjoint(matrix)) * .5


def _columns(waves, rows, columns):
    """Store each individual matrix in column-major order for batched BLAS."""
    return np.zeros((*waves, columns, rows), dtype=np.complex128).swapaxes(-1, -2)


class RectangularFourierModes:
    """Diagonalize reduced velocity in the pressure nullspace of each Fourier block."""

    def __init__(self, model, dt, nu):
        ny, nx, velocity_size = model.shape
        pressure_size = model.pshape[-1]
        self.waves = waves = (ny, nx // 2 + 1)
        self.physical_shape = (ny, nx)
        self.modal_size = velocity_size - pressure_size + 1
        self.basis = _columns(waves, velocity_size, self.modal_size)
        self.loads = _columns(waves, self.modal_size + pressure_size, velocity_size)
        self.pressure_mass = _columns(waves, pressure_size, self.modal_size)
        self.pressure_diffusion = _columns(waves, pressure_size, self.modal_size)
        eigenvalues = np.zeros((*waves, self.modal_size))
        for iy, ix in np.ndindex(waves):
            mode = iy, ix
            phase = 2. * np.pi * np.asarray(mode) / self.physical_shape
            V = _fourier_map(model._v, velocity_size, phase)
            P = _fourier_map(model._p, pressure_size, phase)
            M = _hermitian(V.conj().T @ (model.M @ V))
            K = _hermitian(V.conj().T @ (model.K @ V))
            first = 1 if mode == (0, 0) else 0
            B = (P.conj().T @ (model.B @ V))[first:]
            d = 1. / np.sqrt(M.diagonal().real)
            scaled_B = B * d
            e = 1. / la.norm(scaled_B, axis=1)
            Q, R = la.qr((e[:, None] * scaled_B).conj().T, mode="full")
            rows = B.shape[0]
            R = R[:rows]
            pivots = np.abs(R.diagonal())
            if not np.all(np.isfinite(pivots)) or pivots.min(initial=1.) <= 1e-11:
                raise ArithmeticError(f"Unexpected Fourier pressure row dependency at {mode}")
            N = d[:, None] * Q[:, rows:]
            lam, X = la.eigh(_hermitian(N.conj().T @ (K @ N)),
                            _hermitian(N.conj().T @ (M @ N)), check_finite=False)
            Z = N @ X
            count = lam.size
            S = e[:, None] * la.solve_triangular(R, Q[:, :rows].conj().T * d)
            self.basis[mode][:, :count] = Z
            self.loads[mode][:count] = Z.conj().T
            self.loads[mode][self.modal_size + first:] = S
            self.pressure_mass[mode][first:, :count] = S @ (M @ Z)
            self.pressure_diffusion[mode][first:, :count] = nu * (S @ (K @ Z))
            eigenvalues[mode][:count] = lam
        self.start_inverse = 1. / (1. + dt * nu * eigenvalues)
        self.step_inverse = 1. / (1.5 + dt * nu * eigenvalues)

    @staticmethod
    def multiply(matrix, value):
        return (matrix @ value[..., None])[..., 0]

    def project(self, load):
        """Return the modal forcing and pressure recovery part of an assembled load."""
        return self.multiply(self.loads, rfft2(load, axes=(0, 1)))

    def inverse_fft(self, values):
        return irfft2(values, s=self.physical_shape, axes=(0, 1))


class TemporalConvection:
    """Extrapolate a missing load from the two most recent regular evaluations."""

    def __init__(self, evaluate, stride):
        self.evaluate = evaluate
        self.stride = stride
        self.evaluations = 0
        self.current = self.previous = None

    def __call__(self, state, step):
        if step % self.stride == 0:
            self.previous = self.current
            self.current = self.evaluate(state)
            self.evaluations += 1
            return self.current
        if self.previous is None:
            self.evaluations += 1
            return self.evaluate(state)
        fraction = (step % self.stride) / self.stride
        return self.current + fraction*(self.current-self.previous)


@lru_cache(maxsize=1)
def _update_kernel():
    library, metadata = compile_kernel("modal_update.c", contraction="off")
    update = library.modal_bdf2
    update.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] + [ctypes.c_void_p] * 9
    update.restype = ctypes.c_int
    return update, {"backend": "Serial fused diagonal BDF2 update", **metadata}


def address(array):
    return array.__array_interface__["data"][0]


class RectangularFusedStepper:
    """Advance diagonal assembled systems with BE startup and a fused BDF2 update."""

    def __init__(self, model, dt, nu, origin_viscous, load_evaluator, stride):
        self.dt = dt
        self.modes = RectangularFourierModes(model, dt, nu)
        self.phases = dict.fromkeys(("saddle", "convection", "mass"), 0.)
        self._index = 0
        self._modal = np.zeros((*self.modes.waves, self.modes.modal_size), dtype=np.complex128)
        self._previous_modal = self._modal
        self._physical = np.zeros(model.shape)
        self._origin = np.ascontiguousarray(self.modes.project(origin_viscous))

        def sample(_state):
            return self.modes.project(load_evaluator(self._physical_velocity()))

        self._convection = TemporalConvection(sample, stride)
        self._load = self._convection(None, 0)
        self._previous_load = self._load
        self._drive = self._origin + self._load
        self._memory = self._modal
        self._pressure = None
        self._has_next_load = True
        self.update, self.provenance = _update_kernel()
        self.provenance = {**self.provenance, "fourier_waves_yx": self.modes.waves,
                           "physical_tiles_yx": self.modes.physical_shape}
        self._next_modal = np.empty_like(self._modal)
        self._history_work = np.empty_like(self._modal)
        self._load_work = np.empty_like(self._origin)
        width = self._origin.shape[-1]
        self._dimensions = (self._origin.size // width, self.modes.modal_size, width)
        self._constant_pointers = (address(self.modes.step_inverse), address(self._origin))
        self._work_pointers = (address(self._history_work), address(self._load_work))

    @property
    def evaluations(self):
        return self._convection.evaluations

    def _physical_velocity(self):
        if self._physical is None:
            self._physical = self.modes.inverse_fft(self.modes.multiply(self.modes.basis, self._modal))
        return self._physical

    def step(self, *, prepare_next=True):
        if not self._has_next_load:
            raise RuntimeError("No convection load was prepared for another time step")
        start = perf_counter()
        if self._index == 0:
            inverse = self.modes.start_inverse
            next_modal = inverse * (self._memory - self.dt * self._drive[..., :self.modes.modal_size])
            if not np.isfinite(next_modal).all():
                raise FloatingPointError("Nonfinite DD-FEM modal velocity")
            self._previous_modal, self._modal = self._modal, next_modal
        else:
            load, previous_load = np.ascontiguousarray(self._load), np.ascontiguousarray(self._previous_load)
            if not self.update(*self._dimensions, self.dt, *self._constant_pointers,
                               address(load), address(previous_load), address(self._modal), address(self._previous_modal),
                               *self._work_pointers, address(self._next_modal)):
                raise FloatingPointError("Nonfinite DD-FEM modal velocity")
            self._memory, self._drive = self._history_work, self._load_work
            self._previous_modal, self._modal, self._next_modal = self._modal, self._next_modal, self._previous_modal
        self._index += 1
        self._physical = self._pressure = None
        self._has_next_load = prepare_next
        self.phases["saddle"] += perf_counter() - start
        if prepare_next:
            start = perf_counter()
            self._previous_load = self._load
            self._load = self._convection(None, self._index)
            self.phases["convection"] += perf_counter() - start

    def state(self):
        """Return generalized physical velocity and mean-zero trace pressure."""
        physical = self._physical_velocity()
        if self._pressure is None:
            modes = self.modes
            drive_pressure = self._drive[..., modes.modal_size:]
            if self._index == 0:
                rate = -self._drive[..., :modes.modal_size]
            else:
                alpha = 1. if self._index == 1 else 1.5
                rate = (alpha * self._modal - self._memory) / self.dt
            pressure = modes.multiply(modes.pressure_mass, rate) + drive_pressure
            if self._index:
                pressure += modes.multiply(modes.pressure_diffusion, self._modal)
            pressure = modes.inverse_fft(pressure)
            if not np.isfinite(pressure).all() or not np.isfinite(physical).all():
                raise FloatingPointError("Nonfinite recovered DD-FEM state")
            pressure -= pressure.mean()
            self._pressure = pressure
        return physical, self._pressure
