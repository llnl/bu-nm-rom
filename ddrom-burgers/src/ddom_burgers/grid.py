"""Uniform cell-centered Cartesian grids.

The public convention is a scalar field with shape ``(Ny, Nx)`` and
x-fast C-order flattening.  This module contains no numerical operator.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import math
import numbers
from typing import Any

import numpy as np
import numpy.typing as npt

Float64Vector = npt.NDArray[np.float64]
Float64Matrix = npt.NDArray[np.float64]


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _finite_float(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _readonly(array: npt.NDArray[Any]) -> npt.NDArray[Any]:
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class CellCenteredGrid:
    """Uniform rectangular grid whose degrees of freedom are cell centers."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    Nx: int
    Ny: int

    def __post_init__(self) -> None:
        x_min = _finite_float("x_min", self.x_min)
        x_max = _finite_float("x_max", self.x_max)
        y_min = _finite_float("y_min", self.y_min)
        y_max = _finite_float("y_max", self.y_max)
        Nx = _positive_int("Nx", self.Nx)
        Ny = _positive_int("Ny", self.Ny)
        if x_max <= x_min:
            raise ValueError(f"x_max must exceed x_min, got [{x_min}, {x_max}]")
        if y_max <= y_min:
            raise ValueError(f"y_max must exceed y_min, got [{y_min}, {y_max}]")
        object.__setattr__(self, "x_min", x_min)
        object.__setattr__(self, "x_max", x_max)
        object.__setattr__(self, "y_min", y_min)
        object.__setattr__(self, "y_max", y_max)
        object.__setattr__(self, "Nx", Nx)
        object.__setattr__(self, "Ny", Ny)

    @property
    def dx(self) -> float:
        return (self.x_max - self.x_min) / self.Nx

    @property
    def dy(self) -> float:
        return (self.y_max - self.y_min) / self.Ny

    @property
    def N(self) -> int:
        return self.Nx * self.Ny

    @cached_property
    def x(self) -> Float64Vector:
        values = self.x_min + (np.arange(self.Nx, dtype=np.float64) + 0.5) * self.dx
        return _readonly(np.ascontiguousarray(values, dtype=np.float64))  # type: ignore[return-value]

    @cached_property
    def y(self) -> Float64Vector:
        values = self.y_min + (np.arange(self.Ny, dtype=np.float64) + 0.5) * self.dy
        return _readonly(np.ascontiguousarray(values, dtype=np.float64))  # type: ignore[return-value]

    @cached_property
    def X(self) -> Float64Matrix:
        X, _ = np.meshgrid(self.x, self.y, indexing="xy")
        return _readonly(np.ascontiguousarray(X, dtype=np.float64))  # type: ignore[return-value]

    @cached_property
    def Y(self) -> Float64Matrix:
        _, Y = np.meshgrid(self.x, self.y, indexing="xy")
        return _readonly(np.ascontiguousarray(Y, dtype=np.float64))  # type: ignore[return-value]

    def to_canonical_dict(self) -> dict[str, float | int]:
        return {
            "x_min": self.x_min,
            "x_max": self.x_max,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "Nx": self.Nx,
            "Ny": self.Ny,
        }



def make_cell_centered_grid(
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    Nx: int,
    Ny: int,
) -> CellCenteredGrid:
    """Build and validate a :class:`CellCenteredGrid`."""

    return CellCenteredGrid(
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        Nx=Nx,
        Ny=Ny,
    )
