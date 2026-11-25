"""Immutable configuration for reduced linear solves."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numbers
from typing import Literal


ReducedLinearSolverName = Literal[
    "dense_direct",
    "sparse_direct",
    "sparse_cholesky",
    "cg",
]

_REDUCED_LINEAR_SOLVER_NAMES: tuple[ReducedLinearSolverName, ...] = (
    "dense_direct",
    "sparse_direct",
    "sparse_cholesky",
    "cg",
)


def _nonnegative_finite(name: str, value: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{name} must be float-convertible") from error
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


@dataclass(frozen=True)
class CGConfig:
    """Convergence controls for conjugate gradients."""

    rtol: float
    atol: float
    maxiter: int

    def __post_init__(self) -> None:
        rtol = _nonnegative_finite("cg.rtol", self.rtol)
        atol = _nonnegative_finite("cg.atol", self.atol)
        if rtol == 0.0 and atol == 0.0:
            raise ValueError("cg.rtol and cg.atol must not both be zero")
        object.__setattr__(self, "rtol", rtol)
        object.__setattr__(self, "atol", atol)
        object.__setattr__(
            self,
            "maxiter",
            _positive_integer("cg.maxiter", self.maxiter),
        )


@dataclass(frozen=True)
class BlockJacobiConfig:
    """Immutable controls for the block-Jacobi preconditioner setup."""

    block_shift: float = 0.0
    adaptive_shift: bool = False
    adaptive_initial_shift: float = 1.0e-14
    adaptive_shift_growth: float = 10.0
    adaptive_shift_max_attempts: int = 6

    def __post_init__(self) -> None:
        block_shift = _nonnegative_finite(
            "block_jacobi.block_shift",
            self.block_shift,
        )
        if type(self.adaptive_shift) is not bool:
            raise TypeError("block_jacobi.adaptive_shift must be a bool")
        adaptive_initial_shift = _nonnegative_finite(
            "block_jacobi.adaptive_initial_shift",
            self.adaptive_initial_shift,
        )
        if self.adaptive_shift and adaptive_initial_shift == 0.0:
            raise ValueError(
                "block_jacobi.adaptive_initial_shift must be positive when "
                "adaptive_shift is True"
            )
        adaptive_shift_growth = float(self.adaptive_shift_growth)
        if (
            not math.isfinite(adaptive_shift_growth)
            or adaptive_shift_growth <= 1.0
        ):
            raise ValueError(
                "block_jacobi.adaptive_shift_growth must be finite and "
                "greater than 1"
            )
        adaptive_shift_max_attempts = _positive_integer(
            "block_jacobi.adaptive_shift_max_attempts",
            self.adaptive_shift_max_attempts,
        )

        object.__setattr__(self, "block_shift", block_shift)
        object.__setattr__(
            self,
            "adaptive_initial_shift",
            adaptive_initial_shift,
        )
        object.__setattr__(
            self,
            "adaptive_shift_growth",
            adaptive_shift_growth,
        )
        object.__setattr__(
            self,
            "adaptive_shift_max_attempts",
            adaptive_shift_max_attempts,
        )


@dataclass(frozen=True)
class ReducedLinearSolverConfig:
    """Select one solver while retaining reusable optional CG controls."""

    name: ReducedLinearSolverName
    cg: CGConfig | None = None
    preconditioner: BlockJacobiConfig | None = None

    def __post_init__(self) -> None:
        if self.name not in _REDUCED_LINEAR_SOLVER_NAMES:
            raise ValueError(
                "name must be 'dense_direct', 'sparse_direct', "
                "'sparse_cholesky', or 'cg', "
                f"got {self.name!r}"
            )
        if self.cg is not None and not isinstance(self.cg, CGConfig):
            raise TypeError("cg must be None or CGConfig")
        if self.preconditioner is not None and not isinstance(
            self.preconditioner,
            BlockJacobiConfig,
        ):
            raise TypeError(
                "preconditioner must be None or BlockJacobiConfig"
            )
        if self.name == "cg" and self.cg is None:
            raise TypeError("cg must be provided as CGConfig for the cg solver")


@dataclass(frozen=True)
class GaussNewtonConfig:
    """Convergence controls for one reduced nonlinear solve."""

    absolute_gradient_tolerance: float
    relative_gradient_tolerance: float
    relative_residual_change_tolerance: float
    hessian_symmetry_tolerance: float
    max_iterations: int

    def __post_init__(self) -> None:
        absolute_tolerance = _nonnegative_finite(
            "absolute_gradient_tolerance",
            self.absolute_gradient_tolerance,
        )
        relative_tolerance = _nonnegative_finite(
            "relative_gradient_tolerance",
            self.relative_gradient_tolerance,
        )
        residual_change_tolerance = _nonnegative_finite(
            "relative_residual_change_tolerance",
            self.relative_residual_change_tolerance,
        )
        if absolute_tolerance == 0.0 and relative_tolerance == 0.0:
            raise ValueError(
                "absolute_gradient_tolerance and "
                "relative_gradient_tolerance must not both be zero"
            )
        symmetry_tolerance = _nonnegative_finite(
            "hessian_symmetry_tolerance",
            self.hessian_symmetry_tolerance,
        )
        max_iterations = _positive_integer(
            "max_iterations",
            self.max_iterations,
        )

        object.__setattr__(
            self,
            "absolute_gradient_tolerance",
            absolute_tolerance,
        )
        object.__setattr__(
            self,
            "relative_gradient_tolerance",
            relative_tolerance,
        )
        object.__setattr__(
            self,
            "relative_residual_change_tolerance",
            residual_change_tolerance,
        )
        object.__setattr__(
            self,
            "hessian_symmetry_tolerance",
            symmetry_tolerance,
        )
        object.__setattr__(self, "max_iterations", max_iterations)


__all__ = [
    "BlockJacobiConfig",
    "CGConfig",
    "GaussNewtonConfig",
    "ReducedLinearSolverConfig",
    "ReducedLinearSolverName",
]
