"""Low-level immutable configuration values used by the frozen FOM core.

The Phase-2.5 user execution path loads its single self-contained JSON directly
in ``run_fom.py``. This module intentionally contains no experiment profile,
schema dispatcher, registry, resolver, factory, or JSON loader.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from .metadata import stable_json_hash

BoundaryType = Literal["periodic", "homogeneous_dirichlet", "homogeneous_neumann"]
BoundarySide = Literal["west", "east", "south", "north"]

_BOUNDARY_TYPES: tuple[str, ...] = (
    "periodic",
    "homogeneous_dirichlet",
    "homogeneous_neumann",
)
_BOUNDARY_SIDES: tuple[BoundarySide, ...] = ("west", "east", "south", "north")


def _finite(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _positive(name: str, value: float) -> float:
    result = _finite(name, value)
    if result <= 0.0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _nonnegative(name: str, value: float) -> float:
    result = _finite(name, value)
    if result < 0.0:
        raise ValueError(f"{name} must be nonnegative, got {result}")
    return result


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _boolean(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be bool")
    return value


def _expect_literal(name: str, value: str, choices: tuple[str, ...]) -> str:
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {value!r}")
    return value


def _close(a: float, b: float, *, atol: float = 1.0e-14) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=atol)


@dataclass(frozen=True)
class PhysicsConfig:
    nu: float = 5.0e-3

    def __post_init__(self) -> None:
        object.__setattr__(self, "nu", _positive("nu", self.nu))

    def validate(self) -> None:
        self.__post_init__()

    def to_canonical_dict(self) -> dict[str, object]:
        return {"nu": self.nu}

    def config_hash(self) -> str:
        return stable_json_hash(self.to_canonical_dict())


@dataclass(frozen=True)
class NumericsConfig:
    epsilon_up: float = 1.5e-6
    spatial_discretization: Literal["cell_centered_fv"] = "cell_centered_fv"
    time_discretization: Literal["backward_euler"] = "backward_euler"

    def __post_init__(self) -> None:
        object.__setattr__(self, "epsilon_up", _positive("epsilon_up", self.epsilon_up))
        _expect_literal(
            "spatial_discretization", self.spatial_discretization, ("cell_centered_fv",)
        )
        _expect_literal(
            "time_discretization", self.time_discretization, ("backward_euler",)
        )

    def validate(self) -> None:
        self.__post_init__()

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "epsilon_up": self.epsilon_up,
            "spatial_discretization": self.spatial_discretization,
            "time_discretization": self.time_discretization,
        }

    def config_hash(self) -> str:
        return stable_json_hash(self.to_canonical_dict())


@dataclass(frozen=True)
class TimeConfig:
    t0: float
    T: float
    dt: float
    include_t0: bool = True

    def __post_init__(self) -> None:
        t0 = _finite("t0", self.t0)
        T = _finite("T", self.T)
        dt = _positive("dt", self.dt)
        if T <= t0:
            raise ValueError(f"T must exceed t0, got t0={t0}, T={T}")
        increments = (T - t0) / dt
        rounded = round(increments)
        tolerance = 64.0 * np.finfo(np.float64).eps * max(1.0, abs(increments))
        if not math.isclose(increments, rounded, rel_tol=0.0, abs_tol=tolerance):
            raise ValueError(
                f"(T-t0)/dt must be an integer, got {(T - t0) / dt:.17g}"
            )
        if not isinstance(self.include_t0, bool):
            raise TypeError("include_t0 must be bool")
        object.__setattr__(self, "t0", t0)
        object.__setattr__(self, "T", T)
        object.__setattr__(self, "dt", dt)

    @property
    def num_increments(self) -> int:
        return int(round((self.T - self.t0) / self.dt))

    @property
    def num_snapshots(self) -> int:
        return self.num_increments + (1 if self.include_t0 else 0)

    @property
    def times(self) -> npt.NDArray[np.float64]:
        start = 0 if self.include_t0 else 1
        indices = np.arange(start, self.num_increments + 1, dtype=np.float64)
        values = self.t0 + indices * self.dt
        if values.size:
            values[-1] = self.T
        values = np.ascontiguousarray(values, dtype=np.float64)
        values.setflags(write=False)
        return values

    def validate(self) -> None:
        self.__post_init__()

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "t0": self.t0,
            "T": self.T,
            "dt": self.dt,
            "include_t0": self.include_t0,
        }

    def config_hash(self) -> str:
        return stable_json_hash(self.to_canonical_dict())


@dataclass(frozen=True)
class BoundaryConfig:
    """Outer-boundary configuration shared by ``u`` and ``v``.

    The legacy uniform form ``BoundaryConfig("periodic")`` remains valid.  A
    mixed boundary is specified by providing all four face fields and omitting
    ``type``.  Periodic faces must be supplied as opposite pairs.
    """

    type: BoundaryType | None = None
    west: BoundaryType | None = None
    east: BoundaryType | None = None
    south: BoundaryType | None = None
    north: BoundaryType | None = None

    def __post_init__(self) -> None:
        face_values = {side: getattr(self, side) for side in _BOUNDARY_SIDES}
        supplied_faces = [side for side, value in face_values.items() if value is not None]

        if self.type is not None:
            _expect_literal("boundary.type", self.type, _BOUNDARY_TYPES)
            if supplied_faces:
                if supplied_faces != list(_BOUNDARY_SIDES) or any(
                    face_values[side] != self.type for side in _BOUNDARY_SIDES
                ):
                    raise ValueError(
                        "boundary must use either legacy 'type' or all four matching face "
                        "entries, not conflicting forms"
                    )
                resolved = {side: self.type for side in _BOUNDARY_SIDES}
            else:
                resolved = {side: self.type for side in _BOUNDARY_SIDES}
        else:
            missing = [side for side, value in face_values.items() if value is None]
            if missing:
                raise ValueError(
                    "mixed boundary configuration requires west/east/south/north; "
                    f"missing {missing}"
                )
            resolved = {}
            for side in _BOUNDARY_SIDES:
                value = face_values[side]
                assert value is not None
                resolved[side] = _expect_literal(
                    f"boundary.{side}", value, _BOUNDARY_TYPES
                )

        if (resolved["west"] == "periodic") != (resolved["east"] == "periodic"):
            raise ValueError("west/east periodic boundary conditions must be specified as a pair")
        if (resolved["south"] == "periodic") != (resolved["north"] == "periodic"):
            raise ValueError("south/north periodic boundary conditions must be specified as a pair")

        values = tuple(resolved[side] for side in _BOUNDARY_SIDES)
        uniform_type = values[0] if all(value == values[0] for value in values[1:]) else None
        object.__setattr__(self, "type", uniform_type)
        for side in _BOUNDARY_SIDES:
            object.__setattr__(self, side, resolved[side])

    @property
    def is_uniform(self) -> bool:
        return self.type is not None

    def is_uniform_type(self, boundary_type: BoundaryType) -> bool:
        _expect_literal("boundary_type", boundary_type, _BOUNDARY_TYPES)
        return self.type == boundary_type

    def for_side(self, side: BoundarySide) -> BoundaryType:
        if side not in _BOUNDARY_SIDES:
            raise ValueError(f"unsupported boundary side {side!r}")
        value = getattr(self, side)
        assert value is not None
        return value

    @property
    def faces(self) -> dict[BoundarySide, BoundaryType]:
        return {side: self.for_side(side) for side in _BOUNDARY_SIDES}

    def validate(self) -> None:
        self.__post_init__()

    def to_canonical_dict(self) -> dict[str, object]:
        if self.type is not None:
            return {"type": self.type}
        return {side: self.for_side(side) for side in _BOUNDARY_SIDES}

    def config_hash(self) -> str:
        return stable_json_hash(self.to_canonical_dict())


@dataclass(frozen=True)
class DecompositionConfig:
    nsub_x: int
    nsub_y: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "nsub_x", _positive_int("nsub_x", self.nsub_x))
        object.__setattr__(self, "nsub_y", _positive_int("nsub_y", self.nsub_y))

    @property
    def nsub(self) -> int:
        return self.nsub_x * self.nsub_y

    def validate(self) -> None:
        self.__post_init__()

    def to_canonical_dict(self) -> dict[str, object]:
        return {"nsub_x": self.nsub_x, "nsub_y": self.nsub_y}

    def config_hash(self) -> str:
        return stable_json_hash(self.to_canonical_dict())


@dataclass(frozen=True)
class NewtonConfig:
    absolute_residual_tolerance: float = 1.0e-10
    relative_residual_tolerance: float = 1.0e-8
    max_iterations: int = 20
    initial_guess: Literal["previous_time_step_state"] = "previous_time_step_state"
    line_search: Literal[False] = False
    damping: Literal[False] = False

    def __post_init__(self) -> None:
        for name in (
            "absolute_residual_tolerance",
            "relative_residual_tolerance",
        ):
            object.__setattr__(self, name, _nonnegative(name, getattr(self, name)))
        object.__setattr__(self, "max_iterations", _positive_int("max_iterations", self.max_iterations))
        _expect_literal("initial_guess", self.initial_guess, ("previous_time_step_state",))
        if self.line_search is not False or self.damping is not False:
            raise ValueError("line_search and damping are disabled in the approved baseline")

    def validate(self) -> None:
        self.__post_init__()

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "absolute_residual_tolerance": self.absolute_residual_tolerance,
            "relative_residual_tolerance": self.relative_residual_tolerance,
            "max_iterations": self.max_iterations,
            "initial_guess": self.initial_guess,
            "line_search": self.line_search,
            "damping": self.damping,
        }

    def config_hash(self) -> str:
        return stable_json_hash(self.to_canonical_dict())


@dataclass(frozen=True)
class GMRESConfig:
    rtol: float = 1.0e-10
    atol: float = 0.0
    maxiter: int = 1000
    restart: int = 100
    preconditioner: Literal["none", "ilu"] = "ilu"
    ilu_drop_tolerance: float = 1.0e-4
    ilu_fill_factor: float = 10.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "rtol", _nonnegative("gmres.rtol", self.rtol))
        object.__setattr__(self, "atol", _nonnegative("gmres.atol", self.atol))
        object.__setattr__(self, "maxiter", _positive_int("gmres.maxiter", self.maxiter))
        object.__setattr__(self, "restart", _positive_int("gmres.restart", self.restart))
        _expect_literal("gmres.preconditioner", self.preconditioner, ("none", "ilu"))
        object.__setattr__(
            self,
            "ilu_drop_tolerance",
            _nonnegative("gmres.ilu_drop_tolerance", self.ilu_drop_tolerance),
        )
        object.__setattr__(
            self,
            "ilu_fill_factor",
            _positive("gmres.ilu_fill_factor", self.ilu_fill_factor),
        )

    def validate(self) -> None:
        self.__post_init__()

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "rtol": self.rtol,
            "atol": self.atol,
            "maxiter": self.maxiter,
            "restart": self.restart,
            "preconditioner": self.preconditioner,
            "ilu_drop_tolerance": self.ilu_drop_tolerance,
            "ilu_fill_factor": self.ilu_fill_factor,
        }

    def config_hash(self) -> str:
        return stable_json_hash(self.to_canonical_dict())


@dataclass(frozen=True)
class LinearSolverConfig:
    name: Literal["sparse_direct", "gmres"] = "sparse_direct"
    gmres: GMRESConfig = field(default_factory=GMRESConfig)

    def __post_init__(self) -> None:
        _expect_literal("linear_solver.name", self.name, ("sparse_direct", "gmres"))
        if not isinstance(self.gmres, GMRESConfig):
            raise TypeError("gmres must be GMRESConfig")
        self.gmres.validate()

    def validate(self) -> None:
        self.__post_init__()

    def to_canonical_dict(self) -> dict[str, object]:
        return {"name": self.name, "gmres": self.gmres.to_canonical_dict()}

    def config_hash(self) -> str:
        return stable_json_hash(self.to_canonical_dict())

__all__ = [
    "BoundaryConfig",
    "BoundarySide",
    "BoundaryType",
    "DecompositionConfig",
    "GMRESConfig",
    "LinearSolverConfig",
    "NewtonConfig",
    "NumericsConfig",
    "PhysicsConfig",
    "TimeConfig",
]
