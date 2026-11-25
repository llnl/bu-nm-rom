"""Analytic verification solution for the approved periodic profile."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import numpy.typing as npt

from .grid import CellCenteredGrid
from .indexing import StateLayout

Float64Vector = npt.NDArray[np.float64]
Float64Matrix = npt.NDArray[np.float64]


@dataclass(frozen=True)
class ExactSolutionEvaluation:
    u: Float64Matrix
    v: Float64Matrix
    denominator: Float64Matrix
    amplitude: float
    k: float

    def __post_init__(self) -> None:
        u = np.ascontiguousarray(self.u, dtype=np.float64)
        v = np.ascontiguousarray(self.v, dtype=np.float64)
        denominator = np.ascontiguousarray(self.denominator, dtype=np.float64)
        if u.shape != v.shape or u.shape != denominator.shape:
            raise ValueError("u, v, and denominator must have identical shapes")
        if not (
            np.all(np.isfinite(u))
            and np.all(np.isfinite(v))
            and np.all(np.isfinite(denominator))
        ):
            raise ValueError("exact solution contains nonfinite values")
        if np.any(denominator <= 0.0):
            raise ValueError("analytic denominator must be strictly positive")
        amplitude = float(self.amplitude)
        k = float(self.k)
        if not math.isfinite(amplitude) or amplitude <= 0.0:
            raise ValueError("amplitude must be finite and positive")
        if not math.isfinite(k) or k <= 0.0:
            raise ValueError("k must be finite and positive")
        for array in (u, v, denominator):
            array.setflags(write=False)
        object.__setattr__(self, "u", u)
        object.__setattr__(self, "v", v)
        object.__setattr__(self, "denominator", denominator)
        object.__setattr__(self, "amplitude", amplitude)
        object.__setattr__(self, "k", k)

    def state(self) -> Float64Vector:
        if self.u.ndim != 2:
            raise ValueError("state construction requires a two-dimensional evaluation")
        layout = StateLayout(Nx=self.u.shape[1], Ny=self.u.shape[0])
        return layout.pack(self.u, self.v)


def evaluate_analytic_exact_solution(
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    t: float,
    nu: float,
    a0: float = 2.0,
    k: float = 4.0 * math.pi / 3.0,
) -> ExactSolutionEvaluation:
    """Evaluate the approved Cole--Hopf-type solution on broadcast coordinates."""

    t_value = float(t)
    nu_value = float(nu)
    a0_value = float(a0)
    k_value = float(k)
    for name, value in (("t", t_value), ("nu", nu_value), ("a0", a0_value), ("k", k_value)):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
    if t_value < 0.0:
        raise ValueError("the approved analytic profile is defined for t >= 0")
    if nu_value <= 0.0:
        raise ValueError("nu must be positive")
    if k_value <= 0.0:
        raise ValueError("k must be positive")

    x_array, y_array = np.broadcast_arrays(
        np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    )
    if not np.all(np.isfinite(x_array)) or not np.all(np.isfinite(y_array)):
        raise ValueError("coordinates must be finite")

    amplitude = math.exp(-2.0 * nu_value * k_value * k_value * t_value)
    # Since |cos(kx) cos(ky)| <= 1, this is a grid-independent positivity proof.
    if a0_value <= abs(amplitude):
        raise ValueError(
            "a0 must exceed |A(t)| so the analytic denominator is positive everywhere"
        )
    sin_x = np.sin(k_value * x_array)
    cos_x = np.cos(k_value * x_array)
    sin_y = np.sin(k_value * y_array)
    cos_y = np.cos(k_value * y_array)
    denominator = a0_value + amplitude * cos_x * cos_y
    coefficient = 2.0 * nu_value * k_value * amplitude
    u = coefficient * sin_x * cos_y / denominator
    v = coefficient * cos_x * sin_y / denominator
    return ExactSolutionEvaluation(
        u=np.ascontiguousarray(u, dtype=np.float64),
        v=np.ascontiguousarray(v, dtype=np.float64),
        denominator=np.ascontiguousarray(denominator, dtype=np.float64),
        amplitude=amplitude,
        k=k_value,
    )


def analytic_exact_fields(
    grid: CellCenteredGrid,
    *,
    t: float,
    nu: float,
    a0: float = 2.0,
    k: float | None = None,
) -> tuple[Float64Matrix, Float64Matrix]:
    if not isinstance(grid, CellCenteredGrid):
        raise TypeError("grid must be CellCenteredGrid")
    resolved_k = 2.0 * math.pi / (grid.x_max - grid.x_min) if k is None else float(k)
    evaluation = evaluate_analytic_exact_solution(
        grid.X,
        grid.Y,
        t=t,
        nu=nu,
        a0=a0,
        k=resolved_k,
    )
    return evaluation.u, evaluation.v


def analytic_exact_state(
    grid: CellCenteredGrid,
    *,
    t: float,
    nu: float,
    a0: float = 2.0,
    k: float | None = None,
) -> Float64Vector:
    u, v = analytic_exact_fields(grid, t=t, nu=nu, a0=a0, k=k)
    return StateLayout(Nx=grid.Nx, Ny=grid.Ny).pack(u, v)
