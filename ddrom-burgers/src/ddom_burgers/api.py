"""Common model protocols and solver-result containers.

Phase 1 defines interfaces only.  FOM, DD-FOM, and DD-ROM implementations are
intentionally absent until their approved phases.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Mapping, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from .grid import CellCenteredGrid
from .indexing import ReducedLayout
from .metadata import freeze_mapping

Float64Vector = npt.NDArray[np.float64]
Float64Matrix = npt.NDArray[np.float64]
Int64Vector = npt.NDArray[np.int64]
JSONValue = Any
NormalMatrixFormat = Literal[
    "dense",
    "csc",
    "csr",
    "csc_lower",
    "symmetric_blocks",
]


@dataclass(frozen=True)
class SymmetricBlockMatrix:
    """Upper-block storage for one assembled symmetric normal matrix.

    Numeric block values are transferred by reference. Construction validates
    shape, dtype, layout, and the compact structural metadata, but deliberately
    does not copy or scan the potentially large numeric buffer.
    """

    values: npt.NDArray[np.float64]
    block_pairs: npt.NDArray[np.int64]
    diagonal_slots: Int64Vector
    block_size: int
    block_count: int
    total_size: int

    def __post_init__(self) -> None:
        for name in ("block_size", "block_count", "total_size"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value,
                (int, np.integer),
            ):
                raise TypeError(f"{name} must be an integer")
            normalized = int(value)
            if normalized <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, normalized)

        values = self.values
        if not isinstance(values, np.ndarray):
            raise TypeError("values must be a NumPy array")
        if values.dtype != np.dtype(np.float64):
            raise TypeError("values must have dtype float64")
        if values.ndim != 3:
            raise ValueError("values must have three dimensions")
        if not values.flags.c_contiguous:
            raise ValueError("values must be C-contiguous")

        block_pairs = self.block_pairs
        if not isinstance(block_pairs, np.ndarray):
            raise TypeError("block_pairs must be a NumPy array")
        if block_pairs.dtype != np.dtype(np.int64):
            raise TypeError("block_pairs must have dtype int64")
        if not block_pairs.flags.c_contiguous:
            raise ValueError("block_pairs must be C-contiguous")

        diagonal_slots = self.diagonal_slots
        if not isinstance(diagonal_slots, np.ndarray):
            raise TypeError("diagonal_slots must be a NumPy array")
        if diagonal_slots.dtype != np.dtype(np.int64):
            raise TypeError("diagonal_slots must have dtype int64")
        if not diagonal_slots.flags.c_contiguous:
            raise ValueError("diagonal_slots must be C-contiguous")

        stored_block_count = values.shape[0]
        expected_values_shape = (
            stored_block_count,
            self.block_size,
            self.block_size,
        )
        if values.shape != expected_values_shape:
            raise ValueError(
                f"values must have shape {expected_values_shape}, "
                f"got {values.shape}"
            )
        if stored_block_count == 0:
            raise ValueError("values must contain at least one block")
        if block_pairs.shape != (stored_block_count, 2):
            raise ValueError(
                "block_pairs must have shape (stored_block_count, 2)"
            )
        if diagonal_slots.shape != (self.block_count,):
            raise ValueError(
                f"diagonal_slots must have shape ({self.block_count},)"
            )
        if self.block_count * self.block_size != self.total_size:
            raise ValueError(
                "total_size must equal block_count * block_size"
            )

        previous_pair = (-1, -1)
        for slot in range(stored_block_count):
            block_row = int(block_pairs[slot, 0])
            block_column = int(block_pairs[slot, 1])
            if not 0 <= block_row <= block_column < self.block_count:
                raise ValueError(
                    "block_pairs must contain in-range upper block indices"
                )
            pair = (block_row, block_column)
            if pair <= previous_pair:
                raise ValueError(
                    "block_pairs must be unique and lexicographically sorted"
                )
            previous_pair = pair

        for block_id in range(self.block_count):
            slot = int(diagonal_slots[block_id])
            if not 0 <= slot < stored_block_count:
                raise ValueError("diagonal_slots contains an invalid slot")
            if (
                int(block_pairs[slot, 0]) != block_id
                or int(block_pairs[slot, 1]) != block_id
            ):
                raise ValueError(
                    "diagonal_slots must map each block to its diagonal pair"
                )

    @property
    def shape(self) -> tuple[int, int]:
        return self.total_size, self.total_size


def _vector(name: str, value: npt.ArrayLike, *, size: int | None = None) -> Float64Vector:
    array = np.ascontiguousarray(value, dtype=np.float64)
    if array.ndim != 1 or (size is not None and array.size != size):
        expected = "one-dimensional" if size is None else f"shape ({size},)"
        raise ValueError(f"{name} must be {expected}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values")
    array.setflags(write=False)
    return array


def _seconds(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


@dataclass(frozen=True)
class ResidualPhaseEvaluation:
    residual: Float64Vector
    phase_seconds: float
    metadata: Mapping[str, JSONValue]

    def __post_init__(self) -> None:
        residual = _vector("residual", self.residual)
        object.__setattr__(self, "residual", residual)
        object.__setattr__(
            self,
            "phase_seconds",
            _seconds("phase_seconds", self.phase_seconds),
        )
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))


@dataclass(frozen=True)
class JacobianPhaseEvaluation:
    jacobian: sp.csr_matrix
    phase_seconds: float
    metadata: Mapping[str, JSONValue]

    def __post_init__(self) -> None:
        jacobian = sp.csr_matrix(self.jacobian, dtype=np.float64, copy=True)
        if jacobian.shape[0] != jacobian.shape[1]:
            raise ValueError("jacobian must be square")
        if not np.all(np.isfinite(jacobian.data)):
            raise ValueError("jacobian contains nonfinite entries")
        object.__setattr__(self, "jacobian", jacobian)
        object.__setattr__(
            self,
            "phase_seconds",
            _seconds("phase_seconds", self.phase_seconds),
        )
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))


@runtime_checkable
class LinearizationCache(Protocol):
    """Opaque one-state cache consumed by a staged matrix phase."""

    model_token: object
    generation: int
    consumed: bool


@runtime_checkable
class StateVectorLayout(Protocol):
    """Structural contract shared by canonical and DD full-state layouts."""

    @property
    def state_size(self) -> int:
        raise NotImplementedError

    def to_canonical_dict(self) -> Mapping[str, JSONValue]:
        raise NotImplementedError


@runtime_checkable
class DiscreteModel(Protocol):
    grid: CellCenteredGrid
    state_layout: StateVectorLayout

    def assemble_residual_phase(
        self,
        x_new: Float64Vector,
        x_old: Float64Vector,
        *,
        t_new: float,
        dt: float,
    ) -> tuple[ResidualPhaseEvaluation, LinearizationCache]:
        raise NotImplementedError

    def assemble_jacobian_phase(
        self,
        cache: LinearizationCache,
    ) -> JacobianPhaseEvaluation:
        raise NotImplementedError


@runtime_checkable
class LocalManifold(Protocol):
    input_size: int
    latent_size: int

    def encode(self, x: Float64Vector) -> Float64Vector:
        raise NotImplementedError

    def decode(self, z: Float64Vector) -> Float64Vector:
        raise NotImplementedError


@runtime_checkable
class AllocatingJacobianManifold(Protocol):
    """Manifold with the allocating full-decoder-Jacobian contract."""

    def decode_and_jacobian(
        self,
        z: Float64Vector,
    ) -> tuple[Float64Vector, Float64Matrix | sp.csr_matrix]:
        raise NotImplementedError


@dataclass(frozen=True)
class ReducedResidualGradientEvaluation:
    """Reduced Phase-A result with numeric buffers transferred by reference.

    The producing model owns each numeric buffer until construction and must
    not mutate or reuse it afterward.  Consumers likewise treat the buffers as
    read-only even though NumPy/SciPy writeability flags are not changed here.
    """

    decoded_state: Float64Vector
    residual: Float64Vector
    gradient: Float64Vector
    phase_seconds: float
    metadata: Mapping[str, JSONValue]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "phase_seconds",
            _seconds("phase_seconds", self.phase_seconds),
        )
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))


@dataclass(frozen=True)
class NormalMatrixPhaseEvaluation:
    """Reduced Phase-B normal matrix with its concrete storage format."""

    normal_matrix: Float64Matrix | sp.spmatrix | SymmetricBlockMatrix
    matrix_format: NormalMatrixFormat
    phase_seconds: float
    metadata: Mapping[str, JSONValue]

    def __post_init__(self) -> None:
        if self.matrix_format not in (
            "dense",
            "csc",
            "csr",
            "csc_lower",
            "symmetric_blocks",
        ):
            raise ValueError(f"unsupported matrix_format {self.matrix_format!r}")
        object.__setattr__(
            self,
            "phase_seconds",
            _seconds("phase_seconds", self.phase_seconds),
        )
        object.__setattr__(self, "metadata", freeze_mapping(self.metadata))


@runtime_checkable
class ReducedDiscreteModel(Protocol):
    """Reduced model that directly assembles local contributions to H and g.

    Implementations assemble the Gauss-Newton matrix H and gradient g directly
    from subdomain-local contributions.  A globally materialized reduced
    residual Jacobian is neither required nor exposed.
    """

    grid: CellCenteredGrid
    state_layout: StateVectorLayout
    reduced_layout: ReducedLayout

    def encode_global(self, x: Float64Vector) -> Float64Vector:
        raise NotImplementedError

    def decode_global(self, z: Float64Vector) -> Float64Vector:
        raise NotImplementedError

    def assemble_residual_gradient_phase(
        self,
        z_new: Float64Vector,
        x_old: Float64Vector,
        *,
        t_new: float,
        dt: float,
    ) -> tuple[ReducedResidualGradientEvaluation, LinearizationCache]:
        raise NotImplementedError

    def assemble_normal_matrix_phase(
        self,
        cache: LinearizationCache,
        *,
        matrix_format: NormalMatrixFormat,
    ) -> NormalMatrixPhaseEvaluation:
        raise NotImplementedError


@dataclass(frozen=True)
class NonlinearIterationRecord:
    iteration: int
    residual_abs: float
    residual_rel: float
    increment_abs: float
    increment_rel: float
    linear_solver: str
    linear_info: int
    linear_iterations: int
    residual_phase_seconds: float
    jacobian_phase_seconds: float
    terminal_matrix_materialized: bool
    linear_solve_seconds: float
    assemble_seconds: float = field(init=False)

    def __post_init__(self) -> None:
        if self.iteration < 0:
            raise ValueError("iteration must be nonnegative")
        for name in ("residual_abs", "residual_rel", "increment_abs", "increment_rel"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not self.linear_solver:
            raise ValueError("linear_solver must be nonempty")
        if self.linear_iterations < 0:
            raise ValueError("linear_iterations must be nonnegative")
        residual_phase_seconds = _seconds(
            "residual_phase_seconds", self.residual_phase_seconds
        )
        jacobian_phase_seconds = _seconds(
            "jacobian_phase_seconds", self.jacobian_phase_seconds
        )
        if type(self.terminal_matrix_materialized) is not bool:
            raise TypeError("terminal_matrix_materialized must be a bool")
        object.__setattr__(
            self,
            "residual_phase_seconds",
            residual_phase_seconds,
        )
        object.__setattr__(
            self,
            "jacobian_phase_seconds",
            jacobian_phase_seconds,
        )
        object.__setattr__(
            self,
            "assemble_seconds",
            residual_phase_seconds + jacobian_phase_seconds,
        )
        object.__setattr__(self, "linear_solve_seconds", _seconds("linear_solve_seconds", self.linear_solve_seconds))


@dataclass(frozen=True)
class ReducedNonlinearIterationRecord:
    iteration: int
    residual_abs: float
    residual_rel: float
    residual_change_rel: float
    gradient_abs: float
    gradient_rel: float
    increment_abs: float
    increment_rel: float
    linear_solver: str
    linear_info: int
    linear_iterations: int
    linear_residual_abs: float
    linear_residual_rel: float
    hessian_symmetry_error: float
    finite_entries: bool
    positive_curvature: bool | None
    convergence_reason: str | None
    breakdown_reason: str | None
    preconditioner: str | None
    preconditioner_setup_seconds: float
    preconditioner_shifted_blocks: int
    preconditioner_max_shift: float | None
    residual_gradient_phase_seconds: float
    normal_matrix_phase_seconds: float
    terminal_matrix_materialized: bool
    linear_solve_seconds: float
    linear_analysis_seconds: float = 0.0
    linear_factorization_seconds: float = 0.0
    linear_substitution_seconds: float = 0.0
    linear_validation_seconds: float = 0.0
    linear_symbolic_reused: bool = False
    hessian_symmetry_check_seconds: float = 0.0
    assemble_seconds: float = field(init=False)

    def __post_init__(self) -> None:
        if self.iteration < 0:
            raise ValueError("iteration must be nonnegative")
        for name in (
            "residual_abs",
            "residual_rel",
            "residual_change_rel",
            "gradient_abs",
            "gradient_rel",
            "increment_abs",
            "increment_rel",
            "linear_residual_abs",
            "linear_residual_rel",
            "hessian_symmetry_error",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.convergence_reason not in (None, "gradient", "residual_change"):
            raise ValueError(
                "convergence_reason must be None, 'gradient', or "
                "'residual_change'"
            )
        if (
            self.convergence_reason is not None
            and self.breakdown_reason is not None
        ):
            raise ValueError(
                "convergence_reason and breakdown_reason cannot both be set"
            )
        if not isinstance(self.linear_solver, str) or not self.linear_solver:
            raise ValueError("linear_solver must be a nonempty string")
        if self.linear_iterations < 0:
            raise ValueError("linear_iterations must be nonnegative")
        if self.preconditioner is not None and (
            not isinstance(self.preconditioner, str) or not self.preconditioner
        ):
            raise ValueError("preconditioner must be None or a nonempty string")
        if self.preconditioner_shifted_blocks < 0:
            raise ValueError("preconditioner_shifted_blocks must be nonnegative")
        object.__setattr__(
            self,
            "preconditioner_setup_seconds",
            _seconds(
                "preconditioner_setup_seconds", self.preconditioner_setup_seconds
            ),
        )
        if self.preconditioner_max_shift is not None:
            object.__setattr__(
                self,
                "preconditioner_max_shift",
                _seconds("preconditioner_max_shift", self.preconditioner_max_shift),
            )
        residual_gradient_phase_seconds = _seconds(
            "residual_gradient_phase_seconds",
            self.residual_gradient_phase_seconds,
        )
        normal_matrix_phase_seconds = _seconds(
            "normal_matrix_phase_seconds",
            self.normal_matrix_phase_seconds,
        )
        if type(self.terminal_matrix_materialized) is not bool:
            raise TypeError("terminal_matrix_materialized must be a bool")
        object.__setattr__(
            self,
            "residual_gradient_phase_seconds",
            residual_gradient_phase_seconds,
        )
        object.__setattr__(
            self,
            "normal_matrix_phase_seconds",
            normal_matrix_phase_seconds,
        )
        object.__setattr__(
            self,
            "assemble_seconds",
            residual_gradient_phase_seconds + normal_matrix_phase_seconds,
        )
        object.__setattr__(self, "linear_solve_seconds", _seconds("linear_solve_seconds", self.linear_solve_seconds))
        for name in (
            "linear_analysis_seconds",
            "linear_factorization_seconds",
            "linear_substitution_seconds",
            "linear_validation_seconds",
            "hessian_symmetry_check_seconds",
        ):
            object.__setattr__(self, name, _seconds(name, getattr(self, name)))
        if type(self.linear_symbolic_reused) is not bool:
            raise TypeError("linear_symbolic_reused must be a bool")


@dataclass(frozen=True)
class NonlinearSolveResult:
    status: Literal["converged", "failed"]
    state: Float64Vector
    records: tuple[NonlinearIterationRecord | ReducedNonlinearIterationRecord, ...]
    failure_reason: str | None

    def __post_init__(self) -> None:
        if self.status not in ("converged", "failed"):
            raise ValueError("status must be 'converged' or 'failed'")
        state = _vector("state", self.state)
        if self.status == "converged" and self.failure_reason is not None:
            raise ValueError("a converged solve cannot have failure_reason")
        if self.status == "failed" and not self.failure_reason:
            raise ValueError("a failed solve must record failure_reason")
        object.__setattr__(self, "state", state)
