"""Checked direct and canonical CG reduced linear solvers."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
import math
import numbers
from time import perf_counter
from typing import Any, Literal
import warnings

from numba import njit
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..api import (
    Float64Vector,
    NormalMatrixPhaseEvaluation,
    SymmetricBlockMatrix,
)
from ..indexing import ReducedLayout
from ..metadata import stable_json_hash
from .config import BlockJacobiConfig, CGConfig, ReducedLinearSolverConfig


@dataclass(frozen=True)
class ReducedLinearSolveResult:
    """Immutable outcome and diagnostics for one reduced linear solve."""

    solver: str
    status: Literal["converged", "failed"]
    solution: Float64Vector | None
    info: int
    iterations: int
    residual_abs: float
    residual_rel: float
    solve_seconds: float
    failure_reason: str | None
    preconditioner: str | None = None
    preconditioner_setup_seconds: float = 0.0
    preconditioner_shifted_blocks: int = 0
    preconditioner_max_shift: float | None = None
    hessian_symmetry_error: float | None = None
    analysis_seconds: float = 0.0
    factorization_seconds: float = 0.0
    substitution_seconds: float = 0.0
    validation_seconds: float = 0.0
    symbolic_reused: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.solver, str) or not self.solver:
            raise ValueError("solver must be a nonempty string")
        if self.status not in ("converged", "failed"):
            raise ValueError("status must be 'converged' or 'failed'")

        solution = self.solution
        if solution is not None:
            solution_array = np.array(
                solution,
                dtype=np.float64,
                order="C",
                copy=True,
            )
            if solution_array.ndim != 1:
                raise ValueError("solution must be one-dimensional")
            if not np.all(np.isfinite(solution_array)):
                raise ValueError("solution contains nonfinite values")
            solution_array.setflags(write=False)
            solution = solution_array

        info = _integer("info", self.info)
        iterations = _integer("iterations", self.iterations)
        if iterations < 0:
            raise ValueError("iterations must be nonnegative")
        residual_abs = _nonnegative_finite("residual_abs", self.residual_abs)
        residual_rel = _nonnegative_finite("residual_rel", self.residual_rel)
        solve_seconds = _nonnegative_finite("solve_seconds", self.solve_seconds)

        preconditioner = self.preconditioner
        if preconditioner is not None and (
            not isinstance(preconditioner, str) or not preconditioner
        ):
            raise ValueError("preconditioner must be None or a nonempty string")
        setup_seconds = _nonnegative_finite(
            "preconditioner_setup_seconds",
            self.preconditioner_setup_seconds,
        )
        shifted_blocks = _integer(
            "preconditioner_shifted_blocks",
            self.preconditioner_shifted_blocks,
        )
        if shifted_blocks < 0:
            raise ValueError("preconditioner_shifted_blocks must be nonnegative")
        max_shift = self.preconditioner_max_shift
        if max_shift is not None:
            max_shift = _nonnegative_finite(
                "preconditioner_max_shift",
                max_shift,
            )
        symmetry_error = self.hessian_symmetry_error
        if symmetry_error is not None:
            symmetry_error = _nonnegative_finite(
                "hessian_symmetry_error",
                symmetry_error,
            )
        analysis_seconds = _nonnegative_finite(
            "analysis_seconds",
            self.analysis_seconds,
        )
        factorization_seconds = _nonnegative_finite(
            "factorization_seconds",
            self.factorization_seconds,
        )
        substitution_seconds = _nonnegative_finite(
            "substitution_seconds",
            self.substitution_seconds,
        )
        validation_seconds = _nonnegative_finite(
            "validation_seconds",
            self.validation_seconds,
        )
        if type(self.symbolic_reused) is not bool:
            raise TypeError("symbolic_reused must be a bool")

        if self.status == "converged":
            if solution is None:
                raise ValueError("a converged solve requires a solution")
            if self.failure_reason is not None:
                raise ValueError("a converged solve cannot have failure_reason")
        elif (
            not isinstance(self.failure_reason, str)
            or not self.failure_reason
        ):
            raise ValueError("a failed solve requires a nonempty failure_reason")

        object.__setattr__(self, "solution", solution)
        object.__setattr__(self, "info", info)
        object.__setattr__(self, "iterations", iterations)
        object.__setattr__(self, "residual_abs", residual_abs)
        object.__setattr__(self, "residual_rel", residual_rel)
        object.__setattr__(self, "solve_seconds", solve_seconds)
        object.__setattr__(self, "preconditioner_setup_seconds", setup_seconds)
        object.__setattr__(self, "preconditioner_shifted_blocks", shifted_blocks)
        object.__setattr__(self, "preconditioner_max_shift", max_shift)
        object.__setattr__(self, "hessian_symmetry_error", symmetry_error)
        object.__setattr__(self, "analysis_seconds", analysis_seconds)
        object.__setattr__(self, "factorization_seconds", factorization_seconds)
        object.__setattr__(self, "substitution_seconds", substitution_seconds)
        object.__setattr__(self, "validation_seconds", validation_seconds)


@dataclass(frozen=True)
class BlockJacobiPlan:
    """Immutable contiguous reduced-state slices for block-Jacobi setup."""

    nblocks: int
    block_size: int
    total_size: int
    block_slices: tuple[slice, ...]

    def __post_init__(self) -> None:
        nblocks = _positive_integer("nblocks", self.nblocks)
        block_size = _positive_integer("block_size", self.block_size)
        total_size = _positive_integer("total_size", self.total_size)
        if nblocks * block_size != total_size:
            raise ValueError("total_size must equal nblocks * block_size")
        try:
            raw_slices = tuple(self.block_slices)
        except TypeError as error:
            raise TypeError("block_slices must be a sequence of slices") from error
        if len(raw_slices) != nblocks:
            raise ValueError("block_slices must contain one slice per block")

        normalized: list[slice] = []
        cursor = 0
        for block_id, block_slice in enumerate(raw_slices):
            if not isinstance(block_slice, slice):
                raise TypeError(f"block_slices[{block_id}] must be a slice")
            if block_slice.start is None or block_slice.stop is None:
                raise ValueError("block slice bounds must be explicit integers")
            start = _integer(
                f"block_slices[{block_id}].start",
                block_slice.start,
            )
            stop = _integer(
                f"block_slices[{block_id}].stop",
                block_slice.stop,
            )
            if block_slice.step is not None:
                step = _integer(
                    f"block_slices[{block_id}].step",
                    block_slice.step,
                )
                if step != 1:
                    raise ValueError("block slices must have unit step")
            if start != cursor:
                raise ValueError(
                    "block slices must be contiguous and nonoverlapping"
                )
            if stop <= start:
                raise ValueError("block slices must be nonempty")
            if stop - start != block_size:
                raise ValueError("every block slice must have block_size entries")
            normalized.append(slice(start, stop))
            cursor = stop
        if cursor != total_size:
            raise ValueError("block slices must exactly partition total_size")

        object.__setattr__(self, "nblocks", nblocks)
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "total_size", total_size)
        object.__setattr__(self, "block_slices", tuple(normalized))

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "nblocks": self.nblocks,
            "block_size": self.block_size,
            "total_size": self.total_size,
            "block_slices": [
                [block_slice.start, block_slice.stop]
                for block_slice in self.block_slices
            ],
            "ordering": "subdomain-major_contiguous_reduced_blocks",
        }

    def plan_hash(self) -> str:
        """Return a deterministic hash of the complete slice partition."""

        return stable_json_hash(self._canonical_payload())

    def to_canonical_dict(self) -> dict[str, object]:
        result = self._canonical_payload()
        result["plan_sha256"] = self.plan_hash()
        return result


@dataclass(frozen=True)
class _BlockJacobiSetup:
    operator: spla.LinearOperator | None
    setup_seconds: float
    effective_shifts: tuple[float, ...]
    extraction_count: int
    cholesky_attempt_count: int
    accepted_factor_count: int
    failure_reason: str | None

    @property
    def shifted_blocks(self) -> int:
        return sum(shift > 0.0 for shift in self.effective_shifts)

    @property
    def max_shift(self) -> float:
        return max(self.effective_shifts, default=0.0)


def _integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def _positive_integer(name: str, value: int) -> int:
    result = _integer(name, value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _nonnegative_finite(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return result


def build_block_jacobi_plan(reduced_layout: ReducedLayout) -> BlockJacobiPlan:
    """Build and validate one immutable subdomain block partition."""

    if not isinstance(reduced_layout, ReducedLayout):
        raise TypeError("reduced_layout must be ReducedLayout")
    return BlockJacobiPlan(
        nblocks=reduced_layout.nsub,
        block_size=reduced_layout.local_size,
        total_size=reduced_layout.size,
        block_slices=tuple(
            reduced_layout.state_slice(sid)
            for sid in range(reduced_layout.nsub)
        ),
    )


@njit(cache=False, fastmath=False, parallel=False)
def _symmetric_block_matvec(
    block_values: np.ndarray,
    block_pairs: np.ndarray,
    vector: np.ndarray,
    block_size: int,
    total_size: int,
) -> np.ndarray:
    """Apply assembled upper symmetric blocks in one sequential kernel."""

    result = np.zeros(total_size, dtype=np.float64)
    for block_slot in range(block_values.shape[0]):
        block_row = block_pairs[block_slot, 0]
        block_column = block_pairs[block_slot, 1]
        row_start = block_row * block_size
        column_start = block_column * block_size
        block = block_values[block_slot]

        if block_row == block_column:
            for local_row in range(block_size):
                row_sum = 0.0
                for local_column in range(block_size):
                    row_sum += (
                        block[local_row, local_column]
                        * vector[row_start + local_column]
                    )
                result[row_start + local_row] += row_sum
        else:
            for local_row in range(block_size):
                row_value = vector[row_start + local_row]
                row_sum = 0.0
                for local_column in range(block_size):
                    block_value = block[local_row, local_column]
                    row_sum += (
                        block_value * vector[column_start + local_column]
                    )
                    result[column_start + local_column] += (
                        block_value * row_value
                    )
                result[row_start + local_row] += row_sum
    return result


def apply_normal_matrix(
    normal_evaluation: NormalMatrixPhaseEvaluation,
    vector: Float64Vector,
) -> Float64Vector:
    """Apply the full normal matrix represented by an evaluation.

    ``csc_lower`` stores one triangle only. Its full symmetric action is
    ``L @ x + L.T @ x - diag(L) * x``. All other formats use their ordinary
    matrix-vector product.
    """

    if not isinstance(normal_evaluation, NormalMatrixPhaseEvaluation):
        raise TypeError(
            "normal_evaluation must be NormalMatrixPhaseEvaluation"
        )
    try:
        input_vector = np.asarray(vector, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError("vector must be float64-convertible") from error
    matrix = normal_evaluation.normal_matrix
    if len(matrix.shape) != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("normal matrix must be square")
    expected_size = int(matrix.shape[0])
    if input_vector.shape != (expected_size,):
        raise ValueError(f"vector must have shape ({expected_size},)")
    if not np.all(np.isfinite(input_vector)):
        raise ValueError("vector contains nonfinite values")

    if normal_evaluation.matrix_format == "dense":
        if not isinstance(matrix, np.ndarray) or sp.issparse(matrix):
            raise ValueError("dense format requires a NumPy matrix")
        raw_result = matrix @ input_vector
    elif normal_evaluation.matrix_format == "csc":
        if not isinstance(matrix, sp.csc_matrix):
            raise ValueError("csc format requires a CSC matrix")
        raw_result = matrix @ input_vector
    elif normal_evaluation.matrix_format == "csr":
        if not isinstance(matrix, sp.csr_matrix):
            raise ValueError("csr format requires a CSR matrix")
        raw_result = matrix @ input_vector
    elif normal_evaluation.matrix_format == "symmetric_blocks":
        if not isinstance(matrix, SymmetricBlockMatrix):
            raise ValueError(
                "symmetric_blocks format requires SymmetricBlockMatrix"
            )
        contiguous_vector = np.ascontiguousarray(
            input_vector,
            dtype=np.float64,
        )
        raw_result = _symmetric_block_matvec(
            matrix.values,
            matrix.block_pairs,
            contiguous_vector,
            matrix.block_size,
            matrix.total_size,
        )
    elif normal_evaluation.matrix_format == "csc_lower":
        if not isinstance(matrix, sp.csc_matrix):
            raise ValueError("csc_lower format requires a CSC matrix")
        lower_product = np.asarray(matrix @ input_vector, dtype=np.float64)
        upper_product = np.asarray(matrix.T @ input_vector, dtype=np.float64)
        diagonal_product = matrix.diagonal() * input_vector
        raw_result = lower_product + upper_product - diagonal_product
    else:
        raise ValueError(
            "unsupported normal matrix format "
            f"{normal_evaluation.matrix_format!r}"
        )

    result = np.ascontiguousarray(raw_result, dtype=np.float64)
    if result.shape != (expected_size,):
        raise ValueError("normal matrix application returned an invalid shape")
    if not np.all(np.isfinite(result)):
        raise FloatingPointError("normal matrix application is nonfinite")
    return result


def _residual_metrics(
    matrix: np.ndarray | sp.spmatrix | SymmetricBlockMatrix,
    solution: Float64Vector,
    gradient: Float64Vector,
    gradient_abs: float,
) -> tuple[float, float] | None:
    if isinstance(matrix, SymmetricBlockMatrix):
        product = _symmetric_block_matvec(
            matrix.values,
            matrix.block_pairs,
            solution,
            matrix.block_size,
            matrix.total_size,
        )
    else:
        product = np.asarray(matrix @ solution, dtype=np.float64)
    residual = np.asarray(product, dtype=np.float64) + gradient
    if residual.shape != gradient.shape or not np.all(np.isfinite(residual)):
        return None
    residual_abs = float(np.linalg.norm(residual))
    residual_rel = residual_abs / max(
        gradient_abs,
        np.finfo(np.float64).tiny,
    )
    if not math.isfinite(residual_abs) or not math.isfinite(residual_rel):
        return None
    return residual_abs, residual_rel


def _initial_residual_metrics(gradient: Float64Vector) -> tuple[float, float]:
    residual_abs = float(np.linalg.norm(gradient))
    residual_rel = residual_abs / max(
        residual_abs,
        np.finfo(np.float64).tiny,
    )
    if not math.isfinite(residual_abs) or not math.isfinite(residual_rel):
        raise FloatingPointError("linear residual norm is nonfinite")
    return residual_abs, residual_rel


def _candidate_vector(value: object, *, size: int) -> Float64Vector | None:
    try:
        candidate = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if candidate.shape != (size,):
        return None
    return candidate


def _accepted(
    residual_abs: float,
    gradient_abs: float,
    *,
    rtol: float,
    atol: float,
) -> bool:
    return residual_abs <= max(atol, rtol * gradient_abs)


def _failed_result(
    *,
    solver: str,
    solution: Float64Vector | None,
    info: int,
    iterations: int,
    residual_abs: float,
    residual_rel: float,
    solve_seconds: float,
    failure_reason: str,
    preconditioner: str | None = None,
    preconditioner_setup_seconds: float = 0.0,
    preconditioner_shifted_blocks: int = 0,
    preconditioner_max_shift: float | None = None,
    hessian_symmetry_error: float | None = None,
    analysis_seconds: float = 0.0,
    factorization_seconds: float = 0.0,
    substitution_seconds: float = 0.0,
    validation_seconds: float = 0.0,
    symbolic_reused: bool = False,
) -> ReducedLinearSolveResult:
    return ReducedLinearSolveResult(
        solver=solver,
        status="failed",
        solution=solution,
        info=info,
        iterations=iterations,
        residual_abs=residual_abs,
        residual_rel=residual_rel,
        solve_seconds=solve_seconds,
        failure_reason=failure_reason,
        preconditioner=preconditioner,
        preconditioner_setup_seconds=preconditioner_setup_seconds,
        preconditioner_shifted_blocks=preconditioner_shifted_blocks,
        preconditioner_max_shift=preconditioner_max_shift,
        hessian_symmetry_error=hessian_symmetry_error,
        analysis_seconds=analysis_seconds,
        factorization_seconds=factorization_seconds,
        substitution_seconds=substitution_seconds,
        validation_seconds=validation_seconds,
        symbolic_reused=symbolic_reused,
    )


class SparseCholeskySolver:
    """Stateful CHOLMOD solver for one fixed symmetric sparsity pattern."""

    def __init__(self, size: int, normal_pattern_sha256: str) -> None:
        self._size = _positive_integer("size", size)
        if (
            not isinstance(normal_pattern_sha256, str)
            or not normal_pattern_sha256
        ):
            raise ValueError("normal_pattern_sha256 must be a nonempty string")
        try:
            cholmod = import_module("sksparse.cholmod")
        except (ImportError, OSError) as error:
            raise ImportError(
                "sparse_cholesky requires the optional scikit-sparse "
                "CHOLMOD dependency"
            ) from error
        if not callable(getattr(cholmod, "analyze", None)):
            raise ImportError(
                "sksparse.cholmod does not provide the required analyze API"
            )

        self._normal_pattern_sha256 = normal_pattern_sha256
        self._cholmod: Any = cholmod
        self._factor: Any | None = None
        self._analysis_count = 0
        self._factorization_count = 0
        self._solve_count = 0

    @property
    def size(self) -> int:
        return self._size

    @property
    def normal_pattern_sha256(self) -> str:
        return self._normal_pattern_sha256

    @property
    def analysis_count(self) -> int:
        return self._analysis_count

    @property
    def factorization_count(self) -> int:
        return self._factorization_count

    @property
    def solve_count(self) -> int:
        return self._solve_count

    def solve(
        self,
        normal_evaluation: NormalMatrixPhaseEvaluation,
        gradient: Float64Vector,
        matrix: sp.csc_matrix,
        rhs: Float64Vector,
    ) -> ReducedLinearSolveResult:
        """Analyze once, then refactor and solve one lower-triangle system."""

        if not isinstance(normal_evaluation, NormalMatrixPhaseEvaluation):
            raise TypeError(
                "normal_evaluation must be NormalMatrixPhaseEvaluation"
            )
        initial_abs, initial_rel = _initial_residual_metrics(gradient)
        validation_start = perf_counter()
        failure_reason: str | None = None
        if normal_evaluation.matrix_format != "csc_lower":
            failure_reason = (
                "sparse_cholesky requires csc_lower evaluation metadata"
            )
        elif not isinstance(matrix, sp.csc_matrix):
            failure_reason = "sparse_cholesky requires a CSC matrix"
        elif matrix.shape != (self._size, self._size):
            failure_reason = (
                "sparse_cholesky matrix shape does not match the configured "
                "size"
            )
        elif gradient.shape != (self._size,):
            failure_reason = (
                "sparse_cholesky gradient shape does not match the configured "
                "size"
            )
        elif rhs.shape != (self._size,):
            failure_reason = (
                "sparse_cholesky right-hand-side shape does not match the "
                "configured size"
            )
        else:
            evaluation_pattern = normal_evaluation.metadata.get(
                "normal_equation_pattern_sha256"
            )
            if not isinstance(evaluation_pattern, str) or not evaluation_pattern:
                failure_reason = (
                    "sparse_cholesky requires nonempty evaluation metadata "
                    "normal_equation_pattern_sha256"
                )
            elif evaluation_pattern != self._normal_pattern_sha256:
                failure_reason = (
                    "sparse_cholesky normal-equation pattern metadata does "
                    "not match the configured symbolic pattern"
                )
        validation_seconds = perf_counter() - validation_start
        if failure_reason is not None:
            return _failed_result(
                solver="sparse_cholesky",
                solution=None,
                info=-1,
                iterations=0,
                residual_abs=initial_abs,
                residual_rel=initial_rel,
                solve_seconds=0.0,
                failure_reason=failure_reason,
                validation_seconds=validation_seconds,
            )

        symbolic_reused = self._factor is not None
        analysis_seconds = 0.0
        if self._factor is None:
            analysis_start = perf_counter()
            self._analysis_count += 1
            try:
                factor = self._cholmod.analyze(
                    matrix,
                    mode="supernodal",
                    ordering_method="amd",
                )
            except Exception as error:
                analysis_seconds = perf_counter() - analysis_start
                return _failed_result(
                    solver="sparse_cholesky",
                    solution=None,
                    info=-1,
                    iterations=0,
                    residual_abs=initial_abs,
                    residual_rel=initial_rel,
                    solve_seconds=analysis_seconds,
                    failure_reason=(
                        "sparse_cholesky symbolic analysis failed: "
                        f"{type(error).__name__}: {error}"
                    ),
                    analysis_seconds=analysis_seconds,
                    validation_seconds=validation_seconds,
                )
            analysis_seconds = perf_counter() - analysis_start
            self._factor = factor

        assert self._factor is not None
        factorization_start = perf_counter()
        self._factorization_count += 1
        try:
            self._factor.cholesky_inplace(matrix, beta=0.0)
        except Exception as error:
            factorization_seconds = perf_counter() - factorization_start
            error_name = type(error).__name__
            if "NotPositiveDefinite" in error_name:
                failure_reason = (
                    "sparse_cholesky numeric factorization failed: matrix is "
                    "not positive definite"
                )
            else:
                failure_reason = (
                    "sparse_cholesky numeric factorization failed: "
                    f"{error_name}: {error}"
                )
            solve_seconds = analysis_seconds + factorization_seconds
            return _failed_result(
                solver="sparse_cholesky",
                solution=None,
                info=-1,
                iterations=0,
                residual_abs=initial_abs,
                residual_rel=initial_rel,
                solve_seconds=solve_seconds,
                failure_reason=failure_reason,
                analysis_seconds=analysis_seconds,
                factorization_seconds=factorization_seconds,
                validation_seconds=validation_seconds,
                symbolic_reused=symbolic_reused,
            )
        factorization_seconds = perf_counter() - factorization_start

        substitution_start = perf_counter()
        self._solve_count += 1
        try:
            raw_solution = self._factor(rhs)
        except Exception as error:
            substitution_seconds = perf_counter() - substitution_start
            solve_seconds = (
                analysis_seconds
                + factorization_seconds
                + substitution_seconds
            )
            return _failed_result(
                solver="sparse_cholesky",
                solution=None,
                info=-1,
                iterations=0,
                residual_abs=initial_abs,
                residual_rel=initial_rel,
                solve_seconds=solve_seconds,
                failure_reason=(
                    "sparse_cholesky substitution failed: "
                    f"{type(error).__name__}: {error}"
                ),
                analysis_seconds=analysis_seconds,
                factorization_seconds=factorization_seconds,
                substitution_seconds=substitution_seconds,
                validation_seconds=validation_seconds,
                symbolic_reused=symbolic_reused,
            )
        substitution_seconds = perf_counter() - substitution_start
        solve_seconds = (
            analysis_seconds + factorization_seconds + substitution_seconds
        )

        final_validation_start = perf_counter()
        solution = _candidate_vector(raw_solution, size=self._size)
        if solution is None:
            validation_seconds += perf_counter() - final_validation_start
            return _failed_result(
                solver="sparse_cholesky",
                solution=None,
                info=-1,
                iterations=0,
                residual_abs=initial_abs,
                residual_rel=initial_rel,
                solve_seconds=solve_seconds,
                failure_reason=(
                    "sparse_cholesky returned a malformed solution"
                ),
                analysis_seconds=analysis_seconds,
                factorization_seconds=factorization_seconds,
                substitution_seconds=substitution_seconds,
                validation_seconds=validation_seconds,
                symbolic_reused=symbolic_reused,
            )
        try:
            residual = (
                apply_normal_matrix(normal_evaluation, solution)
                + gradient
            )
            residual_abs = float(np.linalg.norm(residual))
            residual_rel = residual_abs / max(
                initial_abs,
                np.finfo(np.float64).tiny,
            )
        except Exception as error:
            validation_seconds += perf_counter() - final_validation_start
            return _failed_result(
                solver="sparse_cholesky",
                solution=None,
                info=-1,
                iterations=0,
                residual_abs=initial_abs,
                residual_rel=initial_rel,
                solve_seconds=solve_seconds,
                failure_reason=(
                    "sparse_cholesky residual validation failed: "
                    f"{type(error).__name__}: {error}"
                ),
                analysis_seconds=analysis_seconds,
                factorization_seconds=factorization_seconds,
                substitution_seconds=substitution_seconds,
                validation_seconds=validation_seconds,
                symbolic_reused=symbolic_reused,
            )
        validation_seconds += perf_counter() - final_validation_start
        if not math.isfinite(residual_abs) or not math.isfinite(residual_rel):
            return _failed_result(
                solver="sparse_cholesky",
                solution=None,
                info=-1,
                iterations=0,
                residual_abs=initial_abs,
                residual_rel=initial_rel,
                solve_seconds=solve_seconds,
                failure_reason=(
                    "sparse_cholesky produced a nonfinite true residual"
                ),
                analysis_seconds=analysis_seconds,
                factorization_seconds=factorization_seconds,
                substitution_seconds=substitution_seconds,
                validation_seconds=validation_seconds,
                symbolic_reused=symbolic_reused,
            )
        return ReducedLinearSolveResult(
            solver="sparse_cholesky",
            status="converged",
            solution=solution,
            info=0,
            iterations=1,
            residual_abs=residual_abs,
            residual_rel=residual_rel,
            solve_seconds=solve_seconds,
            failure_reason=None,
            analysis_seconds=analysis_seconds,
            factorization_seconds=factorization_seconds,
            substitution_seconds=substitution_seconds,
            validation_seconds=validation_seconds,
            symbolic_reused=symbolic_reused,
        )


def _solve_dense_direct(
    gradient: Float64Vector,
    matrix: np.ndarray,
    rhs: Float64Vector,
) -> ReducedLinearSolveResult:
    initial_abs, initial_rel = _initial_residual_metrics(gradient)
    start = perf_counter()
    try:
        raw_solution = np.linalg.solve(matrix, rhs)
    except Exception as error:
        return _failed_result(
            solver="dense_direct",
            solution=None,
            info=-1,
            iterations=0,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=perf_counter() - start,
            failure_reason=(
                "dense_direct failed: "
                f"{type(error).__name__}: {error}"
            ),
        )

    solution = _candidate_vector(raw_solution, size=gradient.size)
    elapsed = perf_counter() - start
    if solution is None:
        return _failed_result(
            solver="dense_direct",
            solution=None,
            info=-1,
            iterations=0,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=elapsed,
            failure_reason="dense_direct returned a malformed solution",
        )
    residuals = _residual_metrics(
        matrix,
        solution,
        gradient,
        initial_abs,
    )
    if residuals is None:
        return _failed_result(
            solver="dense_direct",
            solution=None,
            info=-1,
            iterations=0,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=elapsed,
            failure_reason="dense_direct produced a nonfinite true residual",
        )
    residual_abs, residual_rel = residuals
    return ReducedLinearSolveResult(
        solver="dense_direct",
        status="converged",
        solution=solution,
        info=0,
        iterations=1,
        residual_abs=residual_abs,
        residual_rel=residual_rel,
        solve_seconds=elapsed,
        failure_reason=None,
    )


def _solve_sparse_direct(
    gradient: Float64Vector,
    matrix: sp.csc_matrix,
    rhs: Float64Vector,
) -> ReducedLinearSolveResult:
    initial_abs, initial_rel = _initial_residual_metrics(gradient)
    start = perf_counter()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", spla.MatrixRankWarning)
            raw_solution = spla.spsolve(matrix, rhs)
    except Exception as error:
        return _failed_result(
            solver="sparse_direct",
            solution=None,
            info=-1,
            iterations=0,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=perf_counter() - start,
            failure_reason=(
                "sparse_direct failed: "
                f"{type(error).__name__}: {error}"
            ),
        )

    solution = _candidate_vector(raw_solution, size=gradient.size)
    elapsed = perf_counter() - start
    if solution is None:
        return _failed_result(
            solver="sparse_direct",
            solution=None,
            info=-1,
            iterations=0,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=elapsed,
            failure_reason="sparse_direct returned a malformed solution",
        )
    residuals = _residual_metrics(
        matrix,
        solution,
        gradient,
        initial_abs,
    )
    if residuals is None:
        return _failed_result(
            solver="sparse_direct",
            solution=None,
            info=-1,
            iterations=0,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=elapsed,
            failure_reason="sparse_direct produced a nonfinite true residual",
        )
    residual_abs, residual_rel = residuals
    return ReducedLinearSolveResult(
        solver="sparse_direct",
        status="converged",
        solution=solution,
        info=0,
        iterations=1,
        residual_abs=residual_abs,
        residual_rel=residual_rel,
        solve_seconds=elapsed,
        failure_reason=None,
    )


def _build_block_jacobi_operator(
    matrix: SymmetricBlockMatrix,
    plan: BlockJacobiPlan,
    config: BlockJacobiConfig,
) -> _BlockJacobiSetup:
    """Copy and factor every assembled diagonal block exactly once."""

    if not isinstance(matrix, SymmetricBlockMatrix):
        raise TypeError("block-Jacobi matrix must use symmetric blocks")
    if not isinstance(plan, BlockJacobiPlan):
        raise TypeError("plan must be BlockJacobiPlan")
    if not isinstance(config, BlockJacobiConfig):
        raise TypeError("config must be BlockJacobiConfig")
    if matrix.shape != (plan.total_size, plan.total_size):
        raise ValueError("matrix shape must match block-Jacobi plan total_size")
    if matrix.block_count != plan.nblocks:
        raise ValueError("matrix block_count must match block-Jacobi plan")
    if matrix.block_size != plan.block_size:
        raise ValueError("matrix block_size must match block-Jacobi plan")

    start = perf_counter()
    factors: list[np.ndarray] = []
    effective_shifts: list[float] = []
    extraction_count = 0
    cholesky_attempt_count = 0
    diagonal_indices = np.diag_indices(plan.block_size)

    for block_id in range(plan.nblocks):
        block_slot = int(matrix.diagonal_slots[block_id])
        dense_block = matrix.values[block_slot].copy(order="C")
        extraction_count += 1
        if dense_block.shape != (plan.block_size, plan.block_size):
            return _BlockJacobiSetup(
                operator=None,
                setup_seconds=perf_counter() - start,
                effective_shifts=tuple(effective_shifts),
                extraction_count=extraction_count,
                cholesky_attempt_count=cholesky_attempt_count,
                accepted_factor_count=len(factors),
                failure_reason=(
                    f"block-Jacobi block {block_id} has an invalid shape"
                ),
            )

        effective_shift = config.block_shift
        if effective_shift > 0.0:
            dense_block[diagonal_indices] += effective_shift

        factor: np.ndarray | None = None
        attempt_limit = 1 + (
            config.adaptive_shift_max_attempts
            if config.adaptive_shift
            else 0
        )
        for attempt in range(attempt_limit):
            if attempt > 0:
                retry = attempt - 1
                try:
                    retry_shift = (
                        config.block_shift
                        + config.adaptive_initial_shift
                        * config.adaptive_shift_growth**retry
                    )
                except OverflowError:
                    retry_shift = math.inf
                if not math.isfinite(retry_shift):
                    break
                dense_block[diagonal_indices] += (
                    retry_shift - effective_shift
                )
                effective_shift = retry_shift
            cholesky_attempt_count += 1
            try:
                factor = la.cholesky(
                    dense_block,
                    lower=True,
                    overwrite_a=False,
                    check_finite=False,
                )
            except np.linalg.LinAlgError:
                continue
            break

        if factor is None:
            return _BlockJacobiSetup(
                operator=None,
                setup_seconds=perf_counter() - start,
                effective_shifts=tuple((*effective_shifts, effective_shift)),
                extraction_count=extraction_count,
                cholesky_attempt_count=cholesky_attempt_count,
                accepted_factor_count=len(factors),
                failure_reason=(
                    "block-Jacobi Cholesky failed for block "
                    f"{block_id} after configured attempts"
                ),
            )
        factors.append(factor)
        effective_shifts.append(effective_shift)

    factor_tuple = tuple(factors)

    def apply_preconditioner(value: np.ndarray) -> np.ndarray:
        input_vector = np.asarray(value, dtype=np.float64)
        output_vector = np.empty(plan.total_size, dtype=np.float64)
        for block_slice, factor in zip(
            plan.block_slices,
            factor_tuple,
            strict=True,
        ):
            intermediate = la.solve_triangular(
                factor,
                input_vector[block_slice],
                lower=True,
                check_finite=False,
            )
            output_vector[block_slice] = la.solve_triangular(
                factor.T,
                intermediate,
                lower=False,
                check_finite=False,
            )
        return output_vector

    operator = spla.LinearOperator(
        shape=(plan.total_size, plan.total_size),
        matvec=apply_preconditioner,
        dtype=np.float64,
    )
    return _BlockJacobiSetup(
        operator=operator,
        setup_seconds=perf_counter() - start,
        effective_shifts=tuple(effective_shifts),
        extraction_count=extraction_count,
        cholesky_attempt_count=cholesky_attempt_count,
        accepted_factor_count=len(factor_tuple),
        failure_reason=None,
    )


def _normalized_hessian_symmetry_error(
    matrix: (
        np.ndarray
        | sp.csc_matrix
        | sp.csr_matrix
        | SymmetricBlockMatrix
    ),
) -> float:
    if isinstance(matrix, SymmetricBlockMatrix):
        numerator = 0.0
        denominator = 0.0
        off_diagonal_weight = math.sqrt(2.0)
        for block_slot in range(matrix.values.shape[0]):
            block = matrix.values[block_slot]
            block_norm = float(np.linalg.norm(block))
            block_row = int(matrix.block_pairs[block_slot, 0])
            block_column = int(matrix.block_pairs[block_slot, 1])
            if block_row == block_column:
                difference_norm = float(np.linalg.norm(block - block.T))
                numerator = math.hypot(numerator, difference_norm)
                denominator = math.hypot(denominator, block_norm)
            else:
                denominator = math.hypot(
                    denominator,
                    off_diagonal_weight * block_norm,
                )
        return numerator / max(denominator, np.finfo(np.float64).tiny)

    difference = matrix - matrix.T
    norm = spla.norm if sp.issparse(matrix) else np.linalg.norm
    numerator = float(norm(difference))
    denominator = max(
        float(norm(matrix)),
        np.finfo(np.float64).tiny,
    )
    return numerator / denominator


def _solve_cg(
    gradient: Float64Vector,
    config: ReducedLinearSolverConfig,
    cg_config: CGConfig,
    matrix: SymmetricBlockMatrix,
    rhs: Float64Vector,
    block_jacobi_plan: BlockJacobiPlan | None,
    hessian_symmetry_tolerance: float,
) -> ReducedLinearSolveResult:
    initial_abs, initial_rel = _initial_residual_metrics(gradient)
    preconditioner_name = (
        "block_jacobi" if config.preconditioner is not None else None
    )
    try:
        symmetry_error = _normalized_hessian_symmetry_error(matrix)
    except Exception as error:
        return _failed_result(
            solver="cg",
            solution=None,
            info=-1,
            iterations=0,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=0.0,
            failure_reason=(
                "CG Hessian symmetry check failed: "
                f"{type(error).__name__}: {error}"
            ),
            preconditioner=preconditioner_name,
            preconditioner_max_shift=(
                0.0 if preconditioner_name is not None else None
            ),
            hessian_symmetry_error=float(np.finfo(np.float64).max),
        )
    if not math.isfinite(symmetry_error):
        return _failed_result(
            solver="cg",
            solution=None,
            info=-1,
            iterations=0,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=0.0,
            failure_reason="CG Hessian symmetry error is nonfinite",
            preconditioner=preconditioner_name,
            preconditioner_max_shift=(
                0.0 if preconditioner_name is not None else None
            ),
            hessian_symmetry_error=float(np.finfo(np.float64).max),
        )
    if symmetry_error > hessian_symmetry_tolerance:
        return _failed_result(
            solver="cg",
            solution=None,
            info=-1,
            iterations=0,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=0.0,
            failure_reason=(
                "CG Hessian symmetry error exceeds the configured tolerance"
            ),
            preconditioner=preconditioner_name,
            preconditioner_max_shift=(
                0.0 if preconditioner_name is not None else None
            ),
            hessian_symmetry_error=symmetry_error,
        )

    preconditioner_operator: spla.LinearOperator | None = None
    setup_seconds = 0.0
    shifted_blocks = 0
    max_shift: float | None = None
    if config.preconditioner is not None:
        assert block_jacobi_plan is not None
        setup_start = perf_counter()
        try:
            setup = _build_block_jacobi_operator(
                matrix,
                block_jacobi_plan,
                config.preconditioner,
            )
        except Exception as error:
            return _failed_result(
                solver="cg",
                solution=None,
                info=-1,
                iterations=0,
                residual_abs=initial_abs,
                residual_rel=initial_rel,
                solve_seconds=0.0,
                failure_reason=(
                    "block-Jacobi setup failed: "
                    f"{type(error).__name__}: {error}"
                ),
                preconditioner="block_jacobi",
                preconditioner_setup_seconds=perf_counter() - setup_start,
                preconditioner_max_shift=0.0,
                hessian_symmetry_error=symmetry_error,
            )
        setup_seconds = setup.setup_seconds
        shifted_blocks = setup.shifted_blocks
        max_shift = setup.max_shift
        if setup.operator is None:
            assert setup.failure_reason is not None
            return _failed_result(
                solver="cg",
                solution=None,
                info=-1,
                iterations=0,
                residual_abs=initial_abs,
                residual_rel=initial_rel,
                solve_seconds=0.0,
                failure_reason=setup.failure_reason,
                preconditioner="block_jacobi",
                preconditioner_setup_seconds=setup_seconds,
                preconditioner_shifted_blocks=shifted_blocks,
                preconditioner_max_shift=max_shift,
                hessian_symmetry_error=symmetry_error,
            )
        preconditioner_operator = setup.operator

    iterations = 0

    def apply_matrix(value: np.ndarray) -> np.ndarray:
        input_vector = np.asarray(value, dtype=np.float64)
        return _symmetric_block_matvec(
            matrix.values,
            matrix.block_pairs,
            input_vector,
            matrix.block_size,
            matrix.total_size,
        )

    normal_operator = spla.LinearOperator(
        shape=matrix.shape,
        matvec=apply_matrix,
        dtype=np.float64,
    )

    def count_iteration(_: object) -> None:
        nonlocal iterations
        iterations += 1

    start = perf_counter()
    try:
        raw_solution, raw_info = spla.cg(
            normal_operator,
            rhs,
            rtol=cg_config.rtol,
            atol=cg_config.atol,
            maxiter=cg_config.maxiter,
            M=preconditioner_operator,
            callback=count_iteration,
        )
    except Exception as error:
        return _failed_result(
            solver="cg",
            solution=None,
            info=-1,
            iterations=iterations,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=perf_counter() - start,
            failure_reason=f"cg failed: {type(error).__name__}: {error}",
            preconditioner=preconditioner_name,
            preconditioner_setup_seconds=setup_seconds,
            preconditioner_shifted_blocks=shifted_blocks,
            preconditioner_max_shift=max_shift,
            hessian_symmetry_error=symmetry_error,
        )

    elapsed = perf_counter() - start
    try:
        info = int(raw_info)
    except (TypeError, ValueError, OverflowError):
        info = -1
    solution = _candidate_vector(raw_solution, size=gradient.size)
    if solution is None:
        return _failed_result(
            solver="cg",
            solution=None,
            info=info if info != 0 else -1,
            iterations=iterations,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=elapsed,
            failure_reason="cg returned a malformed solution",
            preconditioner=preconditioner_name,
            preconditioner_setup_seconds=setup_seconds,
            preconditioner_shifted_blocks=shifted_blocks,
            preconditioner_max_shift=max_shift,
            hessian_symmetry_error=symmetry_error,
        )
    residuals = _residual_metrics(
        matrix,
        solution,
        gradient,
        initial_abs,
    )
    if residuals is None:
        return _failed_result(
            solver="cg",
            solution=None,
            info=info if info != 0 else -1,
            iterations=iterations,
            residual_abs=initial_abs,
            residual_rel=initial_rel,
            solve_seconds=elapsed,
            failure_reason="cg produced a nonfinite true residual",
            preconditioner=preconditioner_name,
            preconditioner_setup_seconds=setup_seconds,
            preconditioner_shifted_blocks=shifted_blocks,
            preconditioner_max_shift=max_shift,
            hessian_symmetry_error=symmetry_error,
        )
    residual_abs, residual_rel = residuals
    if info != 0:
        reason = (
            f"cg did not converge: info={info}"
            if info > 0
            else f"cg reported illegal input or breakdown: info={info}"
        )
        return _failed_result(
            solver="cg",
            solution=None,
            info=info,
            iterations=iterations,
            residual_abs=residual_abs,
            residual_rel=residual_rel,
            solve_seconds=elapsed,
            failure_reason=reason,
            preconditioner=preconditioner_name,
            preconditioner_setup_seconds=setup_seconds,
            preconditioner_shifted_blocks=shifted_blocks,
            preconditioner_max_shift=max_shift,
            hessian_symmetry_error=symmetry_error,
        )

    if not _accepted(
        residual_abs,
        initial_abs,
        rtol=cg_config.rtol,
        atol=cg_config.atol,
    ):
        return _failed_result(
            solver="cg",
            solution=None,
            info=0,
            iterations=iterations,
            residual_abs=residual_abs,
            residual_rel=residual_rel,
            solve_seconds=elapsed,
            failure_reason="cg failed its recomputed-residual criterion",
            preconditioner=preconditioner_name,
            preconditioner_setup_seconds=setup_seconds,
            preconditioner_shifted_blocks=shifted_blocks,
            preconditioner_max_shift=max_shift,
            hessian_symmetry_error=symmetry_error,
        )
    return ReducedLinearSolveResult(
        solver="cg",
        status="converged",
        solution=solution,
        info=0,
        iterations=iterations,
        residual_abs=residual_abs,
        residual_rel=residual_rel,
        solve_seconds=elapsed,
        failure_reason=None,
        preconditioner=preconditioner_name,
        preconditioner_setup_seconds=setup_seconds,
        preconditioner_shifted_blocks=shifted_blocks,
        preconditioner_max_shift=max_shift,
        hessian_symmetry_error=symmetry_error,
    )


def solve_reduced_linear_system(
    normal_evaluation: NormalMatrixPhaseEvaluation,
    gradient: Float64Vector,
    config: ReducedLinearSolverConfig,
    *,
    block_jacobi_plan: BlockJacobiPlan | None = None,
    sparse_cholesky_solver: SparseCholeskySolver | None = None,
    hessian_symmetry_tolerance: float = 1.0e-12,
) -> ReducedLinearSolveResult:
    """Solve ``H delta = -g`` using the configured canonical storage type."""

    if not isinstance(normal_evaluation, NormalMatrixPhaseEvaluation):
        raise TypeError(
            "normal_evaluation must be NormalMatrixPhaseEvaluation"
        )
    if not isinstance(gradient, np.ndarray):
        raise TypeError("gradient must be a NumPy array")
    if gradient.dtype != np.dtype(np.float64) or gradient.ndim != 1:
        raise ValueError("gradient must be a one-dimensional float64 array")
    if not gradient.flags.c_contiguous:
        raise ValueError("gradient must be C-contiguous")
    if not np.all(np.isfinite(gradient)):
        raise ValueError("gradient contains nonfinite values")
    if not isinstance(config, ReducedLinearSolverConfig):
        raise TypeError("config must be ReducedLinearSolverConfig")
    if sparse_cholesky_solver is not None and not isinstance(
        sparse_cholesky_solver,
        SparseCholeskySolver,
    ):
        raise TypeError(
            "sparse_cholesky_solver must be SparseCholeskySolver or None"
        )
    if config.name != "sparse_cholesky" and sparse_cholesky_solver is not None:
        raise ValueError(
            "only sparse_cholesky accepts sparse_cholesky_solver"
        )
    symmetry_tolerance = _nonnegative_finite(
        "hessian_symmetry_tolerance",
        hessian_symmetry_tolerance,
    )

    matrix = normal_evaluation.normal_matrix
    if matrix.shape != (gradient.size, gradient.size):
        raise ValueError("normal matrix shape must match the gradient size")
    rhs = -gradient
    if config.name == "dense_direct":
        if block_jacobi_plan is not None:
            raise ValueError("direct solvers do not accept block_jacobi_plan")
        if (
            normal_evaluation.matrix_format != "dense"
            or not isinstance(matrix, np.ndarray)
            or sp.issparse(matrix)
        ):
            raise ValueError("dense_direct requires a dense evaluation matrix")
        return _solve_dense_direct(gradient, matrix, rhs)

    if config.name == "sparse_direct":
        if block_jacobi_plan is not None:
            raise ValueError("direct solvers do not accept block_jacobi_plan")
        if (
            normal_evaluation.matrix_format != "csc"
            or not isinstance(matrix, sp.csc_matrix)
        ):
            raise ValueError("sparse_direct requires a CSC evaluation matrix")
        return _solve_sparse_direct(gradient, matrix, rhs)

    if config.name == "sparse_cholesky":
        if block_jacobi_plan is not None:
            raise ValueError(
                "sparse_cholesky does not accept block_jacobi_plan"
            )
        if sparse_cholesky_solver is None:
            raise ValueError(
                "sparse_cholesky requires sparse_cholesky_solver"
            )
        if (
            normal_evaluation.matrix_format != "csc_lower"
            or not isinstance(matrix, sp.csc_matrix)
        ):
            raise ValueError(
                "sparse_cholesky requires a csc_lower evaluation matrix"
            )
        return sparse_cholesky_solver.solve(
            normal_evaluation,
            gradient,
            matrix,
            rhs,
        )

    if (
        normal_evaluation.matrix_format != "symmetric_blocks"
        or not isinstance(matrix, SymmetricBlockMatrix)
    ):
        raise ValueError(
            "cg requires a symmetric_blocks evaluation matrix"
        )
    if config.preconditioner is None:
        if block_jacobi_plan is not None:
            raise ValueError(
                "unpreconditioned CG does not accept block_jacobi_plan"
            )
    else:
        if block_jacobi_plan is None:
            raise ValueError(
                "block-Jacobi CG requires block_jacobi_plan"
            )
        if not isinstance(block_jacobi_plan, BlockJacobiPlan):
            raise TypeError("block_jacobi_plan must be BlockJacobiPlan")
        if block_jacobi_plan.total_size != gradient.size:
            raise ValueError(
                "block_jacobi_plan total_size must match the reduced system"
            )
    assert config.cg is not None
    return _solve_cg(
        gradient,
        config,
        config.cg,
        matrix,
        rhs,
        block_jacobi_plan,
        symmetry_tolerance,
    )


__all__ = [
    "BlockJacobiPlan",
    "ReducedLinearSolveResult",
    "SparseCholeskySolver",
    "SymmetricBlockMatrix",
    "apply_normal_matrix",
    "build_block_jacobi_plan",
    "solve_reduced_linear_system",
]
