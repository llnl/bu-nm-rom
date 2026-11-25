"""One-step reduced Gauss-Newton solve for a Backward-Euler state."""

from __future__ import annotations

import math
from time import perf_counter
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from ..api import (
    Float64Vector,
    LinearizationCache,
    NonlinearSolveResult,
    NormalMatrixFormat,
    ReducedDiscreteModel,
    ReducedNonlinearIterationRecord,
    ReducedResidualGradientEvaluation,
)
from .config import (
    BlockJacobiConfig,
    GaussNewtonConfig,
    ReducedLinearSolverConfig,
)
from .linear_solvers import (
    BlockJacobiPlan,
    ReducedLinearSolveResult,
    SparseCholeskySolver,
    _normalized_hessian_symmetry_error,
    apply_normal_matrix,
    solve_reduced_linear_system,
)


_MATRIX_FORMAT_BY_SOLVER: dict[str, NormalMatrixFormat] = {
    "dense_direct": "dense",
    "sparse_direct": "csc",
    "sparse_cholesky": "csc_lower",
    "cg": "symmetric_blocks",
}


def _owned_finite_vector(
    name: str,
    value: npt.ArrayLike,
    *,
    size: int,
) -> Float64Vector:
    try:
        array = np.array(value, dtype=np.float64, order="C", copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError(f"{name} must be float64-convertible") from error
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {array.shape}")
    if array.size != size:
        raise ValueError(f"{name} must have size {size}, got {array.size}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values")
    return array


def _euclidean_norm(value: npt.NDArray[np.float64]) -> float:
    scale = float(np.max(np.abs(value), initial=0.0))
    if scale == 0.0:
        return 0.0
    scaled_norm = float(np.linalg.norm(value / scale))
    largest = np.finfo(np.float64).max
    if scale > largest / scaled_norm:
        return float(largest)
    return scale * scaled_norm


def _finite_ratio(numerator: float, denominator: float) -> float:
    if numerator == 0.0:
        return 0.0
    largest = float(np.finfo(np.float64).max)
    if denominator == 0.0:
        return largest
    if denominator < numerator / largest:
        return largest
    return numerator / denominator


def _state_metrics(
    evaluation: ReducedResidualGradientEvaluation,
    *,
    residual_denominator: float,
    gradient_denominator: float,
) -> tuple[float, float, float, float]:
    residual_abs = _euclidean_norm(evaluation.residual)
    gradient_abs = _euclidean_norm(evaluation.gradient)
    return (
        residual_abs,
        _finite_ratio(residual_abs, residual_denominator),
        gradient_abs,
        _finite_ratio(gradient_abs, gradient_denominator),
    )


def _stationary(
    gradient_abs: float,
    gradient_rel: float,
    config: GaussNewtonConfig,
) -> bool:
    return (
        gradient_abs <= config.absolute_gradient_tolerance
        or gradient_rel <= config.relative_gradient_tolerance
    )


def _relative_residual_change(
    residual_abs: float,
    previous_residual_abs: float,
) -> float:
    return _finite_ratio(
        abs(residual_abs - previous_residual_abs),
        previous_residual_abs,
    )


def _increment_metrics(
    delta: Float64Vector,
    reference: Float64Vector,
) -> tuple[float, float]:
    increment_abs = _euclidean_norm(delta)
    denominator = max(
        _euclidean_norm(reference),
        math.sqrt(reference.size) * np.finfo(np.float64).eps,
    )
    return increment_abs, _finite_ratio(increment_abs, denominator)


def _iteration_record(
    *,
    iteration: int,
    metrics: tuple[float, float, float, float],
    residual_change_rel: float | None = None,
    increment_abs: float,
    increment_rel: float,
    solver_config: ReducedLinearSolverConfig,
    linear_result: ReducedLinearSolveResult | None,
    symmetry_error: float | None,
    finite_entries: bool,
    positive_curvature: bool | None,
    convergence_reason: str | None = None,
    breakdown_reason: str | None,
    residual_gradient_phase_seconds: float,
    normal_matrix_phase_seconds: float,
    terminal_matrix_materialized: bool,
    linear_solve_seconds: float,
    hessian_symmetry_check_seconds: float = 0.0,
) -> ReducedNonlinearIterationRecord:
    residual_abs, residual_rel, gradient_abs, gradient_rel = metrics
    recorded_residual_change = (
        float(np.finfo(np.float64).max)
        if residual_change_rel is None
        else residual_change_rel
    )
    if linear_result is None:
        linear_info = -1
        linear_iterations = 0
        linear_residual_abs = gradient_abs
        linear_residual_rel = _finite_ratio(
            gradient_abs,
            max(gradient_abs, np.finfo(np.float64).tiny),
        )
        preconditioner = (
            "block_jacobi"
            if (
                solver_config.name == "cg"
                and isinstance(
                    solver_config.preconditioner,
                    BlockJacobiConfig,
                )
            )
            else None
        )
        setup_seconds = 0.0
        shifted_blocks = 0
        max_shift = 0.0 if preconditioner is not None else None
        analysis_seconds = 0.0
        factorization_seconds = 0.0
        substitution_seconds = 0.0
        validation_seconds = 0.0
        symbolic_reused = False
    else:
        linear_info = linear_result.info
        linear_iterations = linear_result.iterations
        linear_residual_abs = linear_result.residual_abs
        linear_residual_rel = linear_result.residual_rel
        preconditioner = linear_result.preconditioner
        setup_seconds = linear_result.preconditioner_setup_seconds
        shifted_blocks = linear_result.preconditioner_shifted_blocks
        max_shift = linear_result.preconditioner_max_shift
        analysis_seconds = linear_result.analysis_seconds
        factorization_seconds = linear_result.factorization_seconds
        substitution_seconds = linear_result.substitution_seconds
        validation_seconds = linear_result.validation_seconds
        symbolic_reused = linear_result.symbolic_reused
        if symmetry_error is None:
            symmetry_error = linear_result.hessian_symmetry_error

    recorded_symmetry = (
        float(np.finfo(np.float64).max)
        if symmetry_error is None
        else symmetry_error
    )
    if not math.isfinite(recorded_symmetry) or recorded_symmetry < 0.0:
        recorded_symmetry = float(np.finfo(np.float64).max)

    return ReducedNonlinearIterationRecord(
        iteration=iteration,
        residual_abs=residual_abs,
        residual_rel=residual_rel,
        residual_change_rel=recorded_residual_change,
        gradient_abs=gradient_abs,
        gradient_rel=gradient_rel,
        increment_abs=increment_abs,
        increment_rel=increment_rel,
        linear_solver=solver_config.name,
        linear_info=linear_info,
        linear_iterations=linear_iterations,
        linear_residual_abs=linear_residual_abs,
        linear_residual_rel=linear_residual_rel,
        hessian_symmetry_error=recorded_symmetry,
        finite_entries=finite_entries,
        positive_curvature=positive_curvature,
        convergence_reason=convergence_reason,
        breakdown_reason=breakdown_reason,
        preconditioner=preconditioner,
        preconditioner_setup_seconds=setup_seconds,
        preconditioner_shifted_blocks=shifted_blocks,
        preconditioner_max_shift=max_shift,
        residual_gradient_phase_seconds=residual_gradient_phase_seconds,
        normal_matrix_phase_seconds=normal_matrix_phase_seconds,
        terminal_matrix_materialized=terminal_matrix_materialized,
        linear_solve_seconds=linear_solve_seconds,
        linear_analysis_seconds=analysis_seconds,
        linear_factorization_seconds=factorization_seconds,
        linear_substitution_seconds=substitution_seconds,
        linear_validation_seconds=validation_seconds,
        linear_symbolic_reused=symbolic_reused,
        hessian_symmetry_check_seconds=hessian_symmetry_check_seconds,
    )


def solve_gauss_newton_time_step(
    model: ReducedDiscreteModel,
    z_initial: npt.ArrayLike,
    x_old: npt.ArrayLike,
    *,
    t_new: float,
    dt: float,
    gauss_newton_config: GaussNewtonConfig,
    linear_solver_config: ReducedLinearSolverConfig,
    block_jacobi_plan: BlockJacobiPlan | None = None,
    sparse_cholesky_solver: SparseCholeskySolver | None = None,
    initial_decoded_state: Float64Vector | None = None,
    initial_u_full_jacobians: tuple[object, ...] | None = None,
    initial_v_full_jacobians: tuple[object, ...] | None = None,
) -> tuple[
    NonlinearSolveResult,
    Float64Vector | None,
    LinearizationCache | None,
]:
    """Solve one reduced Backward-Euler step by full Gauss-Newton updates.

    A successful solve also returns the decoded terminal state and its
    unconsumed terminal Phase-A cache.  These objects are transferred by
    reference so a caller can hand their decoder data to the next time step.
    Failed solves return ``None`` for both terminal payloads.

    The optional initial payload is a concrete DD-ROM extension to the common
    ``ReducedDiscreteModel`` protocol.  It must come from the immediately
    preceding terminal Phase A for the same model and reduced state.  Candidate
    Phase-A evaluations always assemble their decoder data afresh.
    """

    if not isinstance(model, ReducedDiscreteModel):
        raise TypeError("model must satisfy ReducedDiscreteModel")
    if not isinstance(gauss_newton_config, GaussNewtonConfig):
        raise TypeError("gauss_newton_config must be GaussNewtonConfig")
    if not isinstance(linear_solver_config, ReducedLinearSolverConfig):
        raise TypeError(
            "linear_solver_config must be ReducedLinearSolverConfig"
        )

    reduced_size = model.reduced_layout.size
    state_size = model.state_layout.state_size
    current = _owned_finite_vector(
        "z_initial",
        z_initial,
        size=reduced_size,
    )
    previous_state = _owned_finite_vector(
        "x_old",
        x_old,
        size=state_size,
    )
    previous_state.setflags(write=False)

    try:
        resolved_time = float(t_new)
        resolved_dt = float(dt)
    except (TypeError, ValueError, OverflowError) as error:
        raise TypeError("t_new and dt must be float-convertible") from error
    if not math.isfinite(resolved_time):
        raise ValueError("t_new must be finite")
    if not math.isfinite(resolved_dt) or resolved_dt <= 0.0:
        raise ValueError("dt must be finite and positive")

    if linear_solver_config.name != "cg":
        if block_jacobi_plan is not None:
            raise ValueError("direct solvers do not accept block_jacobi_plan")
    elif linear_solver_config.preconditioner is None:
        if block_jacobi_plan is not None:
            raise ValueError(
                "unpreconditioned CG does not accept block_jacobi_plan"
            )
    else:
        if block_jacobi_plan is None:
            raise ValueError("block-Jacobi CG requires block_jacobi_plan")
        if not isinstance(block_jacobi_plan, BlockJacobiPlan):
            raise TypeError("block_jacobi_plan must be BlockJacobiPlan")
        if block_jacobi_plan.total_size != reduced_size:
            raise ValueError(
                "block_jacobi_plan total_size must match the reduced state"
            )

    if linear_solver_config.name == "sparse_cholesky":
        if not isinstance(sparse_cholesky_solver, SparseCholeskySolver):
            raise TypeError(
                "sparse_cholesky requires a caller-supplied "
                "SparseCholeskySolver"
            )
    elif sparse_cholesky_solver is not None:
        raise ValueError(
            "sparse_cholesky_solver is only accepted by sparse_cholesky"
        )

    matrix_format = _MATRIX_FORMAT_BY_SOLVER[linear_solver_config.name]
    try:
        if initial_decoded_state is None:
            rg_evaluation, linearization_cache = (
                model.assemble_residual_gradient_phase(
                    current,
                    previous_state,
                    t_new=resolved_time,
                    dt=resolved_dt,
                )
            )
        else:
            concrete_model = cast(Any, model)
            rg_evaluation, linearization_cache = (
                concrete_model.assemble_residual_gradient_phase(
                    current,
                    previous_state,
                    t_new=resolved_time,
                    dt=resolved_dt,
                    reused_decoded_state=initial_decoded_state,
                    reused_u_full_jacobians=initial_u_full_jacobians,
                    reused_v_full_jacobians=initial_v_full_jacobians,
                )
            )
        residual_initial = _euclidean_norm(rg_evaluation.residual)
        gradient_initial = _euclidean_norm(rg_evaluation.gradient)
    except Exception as error:
        return (
            NonlinearSolveResult(
                status="failed",
                state=current,
                records=(),
                failure_reason=(
                    "initial residual-gradient phase failed: "
                    f"{type(error).__name__}: {error}"
                ),
            ),
            None,
            None,
        )

    tiny = np.finfo(np.float64).tiny
    residual_denominator = max(residual_initial, tiny)
    gradient_denominator = max(gradient_initial, tiny)
    current_metrics = (
        residual_initial,
        _finite_ratio(residual_initial, residual_denominator),
        gradient_initial,
        _finite_ratio(gradient_initial, gradient_denominator),
    )
    if _stationary(
        current_metrics[2],
        current_metrics[3],
        gauss_newton_config,
    ):
        return (
            NonlinearSolveResult(
                status="converged",
                state=current,
                records=(),
                failure_reason=None,
            ),
            rg_evaluation.decoded_state,
            linearization_cache,
        )

    try:
        normal_evaluation = model.assemble_normal_matrix_phase(
            linearization_cache,
            matrix_format=matrix_format,
        )
    except Exception as error:
        return (
            NonlinearSolveResult(
                status="failed",
                state=current,
                records=(),
                failure_reason=(
                    "initial normal-matrix phase failed: "
                    f"{type(error).__name__}: {error}"
                ),
            ),
            None,
            None,
        )
    del linearization_cache

    records: list[ReducedNonlinearIterationRecord] = []
    for iteration in range(1, gauss_newton_config.max_iterations + 1):
        symmetry_error: float | None = None
        linear_result: ReducedLinearSolveResult | None = None
        linear_start = perf_counter()
        symmetry_check_seconds = 0.0

        if linear_solver_config.name == "sparse_cholesky":
            symmetry_error = 0.0
        elif linear_solver_config.name != "cg":
            symmetry_start = perf_counter()
            try:
                symmetry_error = _normalized_hessian_symmetry_error(
                    normal_evaluation.normal_matrix
                )
            except Exception as error:
                symmetry_check_seconds = perf_counter() - symmetry_start
                linear_seconds = perf_counter() - linear_start
                reason = (
                    "Hessian symmetry check failed: "
                    f"{type(error).__name__}: {error}"
                )
                records.append(
                    _iteration_record(
                        iteration=iteration,
                        metrics=current_metrics,
                        increment_abs=0.0,
                        increment_rel=0.0,
                        solver_config=linear_solver_config,
                        linear_result=None,
                        symmetry_error=None,
                        finite_entries=True,
                        positive_curvature=None,
                        breakdown_reason=reason,
                        residual_gradient_phase_seconds=(
                            rg_evaluation.phase_seconds
                        ),
                        normal_matrix_phase_seconds=(
                            normal_evaluation.phase_seconds
                        ),
                        terminal_matrix_materialized=True,
                        linear_solve_seconds=linear_seconds,
                        hessian_symmetry_check_seconds=(
                            symmetry_check_seconds
                        ),
                    )
                )
                return (
                    NonlinearSolveResult(
                        status="failed",
                        state=current,
                        records=tuple(records),
                        failure_reason=reason,
                    ),
                    None,
                    None,
                )
            symmetry_check_seconds = perf_counter() - symmetry_start
            if (
                not math.isfinite(symmetry_error)
                or symmetry_error
                > gauss_newton_config.hessian_symmetry_tolerance
            ):
                linear_seconds = perf_counter() - linear_start
                reason = (
                    "Hessian symmetry error is nonfinite"
                    if not math.isfinite(symmetry_error)
                    else "Hessian symmetry error exceeds the configured tolerance"
                )
                records.append(
                    _iteration_record(
                        iteration=iteration,
                        metrics=current_metrics,
                        increment_abs=0.0,
                        increment_rel=0.0,
                        solver_config=linear_solver_config,
                        linear_result=None,
                        symmetry_error=symmetry_error,
                        finite_entries=True,
                        positive_curvature=None,
                        breakdown_reason=reason,
                        residual_gradient_phase_seconds=(
                            rg_evaluation.phase_seconds
                        ),
                        normal_matrix_phase_seconds=(
                            normal_evaluation.phase_seconds
                        ),
                        terminal_matrix_materialized=True,
                        linear_solve_seconds=linear_seconds,
                        hessian_symmetry_check_seconds=(
                            symmetry_check_seconds
                        ),
                    )
                )
                return (
                    NonlinearSolveResult(
                        status="failed",
                        state=current,
                        records=tuple(records),
                        failure_reason=reason,
                    ),
                    None,
                    None,
                )

        try:
            linear_result = solve_reduced_linear_system(
                normal_evaluation,
                rg_evaluation.gradient,
                linear_solver_config,
                block_jacobi_plan=block_jacobi_plan,
                hessian_symmetry_tolerance=(
                    gauss_newton_config.hessian_symmetry_tolerance
                ),
                sparse_cholesky_solver=sparse_cholesky_solver,
            )
        except Exception as error:
            linear_seconds = perf_counter() - linear_start
            reason = (
                "reduced linear solve failed: "
                f"{type(error).__name__}: {error}"
            )
            records.append(
                _iteration_record(
                    iteration=iteration,
                    metrics=current_metrics,
                    increment_abs=0.0,
                    increment_rel=0.0,
                    solver_config=linear_solver_config,
                    linear_result=None,
                    symmetry_error=symmetry_error,
                    finite_entries=True,
                    positive_curvature=None,
                    breakdown_reason=reason,
                    residual_gradient_phase_seconds=(
                        rg_evaluation.phase_seconds
                    ),
                    normal_matrix_phase_seconds=(
                        normal_evaluation.phase_seconds
                    ),
                    terminal_matrix_materialized=True,
                    linear_solve_seconds=linear_seconds,
                    hessian_symmetry_check_seconds=symmetry_check_seconds,
                )
            )
            return (
                NonlinearSolveResult(
                    status="failed",
                    state=current,
                    records=tuple(records),
                    failure_reason=reason,
                ),
                None,
                None,
            )
        linear_seconds = perf_counter() - linear_start

        if not isinstance(linear_result, ReducedLinearSolveResult):
            reason = "reduced linear solve returned an invalid result"
            records.append(
                _iteration_record(
                    iteration=iteration,
                    metrics=current_metrics,
                    increment_abs=0.0,
                    increment_rel=0.0,
                    solver_config=linear_solver_config,
                    linear_result=None,
                    symmetry_error=symmetry_error,
                    finite_entries=True,
                    positive_curvature=None,
                    breakdown_reason=reason,
                    residual_gradient_phase_seconds=(
                        rg_evaluation.phase_seconds
                    ),
                    normal_matrix_phase_seconds=(
                        normal_evaluation.phase_seconds
                    ),
                    terminal_matrix_materialized=True,
                    linear_solve_seconds=linear_seconds,
                    hessian_symmetry_check_seconds=symmetry_check_seconds,
                )
            )
            return (
                NonlinearSolveResult(
                    status="failed",
                    state=current,
                    records=tuple(records),
                    failure_reason=reason,
                ),
                None,
                None,
            )

        if linear_result.status == "failed" or linear_result.solution is None:
            reason = linear_result.failure_reason or (
                "reduced linear solve did not provide a solution"
            )
            records.append(
                _iteration_record(
                    iteration=iteration,
                    metrics=current_metrics,
                    increment_abs=0.0,
                    increment_rel=0.0,
                    solver_config=linear_solver_config,
                    linear_result=linear_result,
                    symmetry_error=symmetry_error,
                    finite_entries=True,
                    positive_curvature=None,
                    breakdown_reason=reason,
                    residual_gradient_phase_seconds=(
                        rg_evaluation.phase_seconds
                    ),
                    normal_matrix_phase_seconds=(
                        normal_evaluation.phase_seconds
                    ),
                    terminal_matrix_materialized=True,
                    linear_solve_seconds=linear_seconds,
                    hessian_symmetry_check_seconds=symmetry_check_seconds,
                )
            )
            return (
                NonlinearSolveResult(
                    status="failed",
                    state=current,
                    records=tuple(records),
                    failure_reason=reason,
                ),
                None,
                None,
            )

        delta = linear_result.solution
        with np.errstate(over="ignore", invalid="ignore"):
            matrix_delta = apply_normal_matrix(normal_evaluation, delta)
            curvature = float(delta.T @ matrix_delta)
        if not math.isfinite(curvature) or curvature <= 0.0:
            increment_abs, increment_rel = _increment_metrics(delta, current)
            reason = (
                "Gauss-Newton curvature is nonfinite"
                if not math.isfinite(curvature)
                else "Gauss-Newton curvature is not strictly positive"
            )
            records.append(
                _iteration_record(
                    iteration=iteration,
                    metrics=current_metrics,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    solver_config=linear_solver_config,
                    linear_result=linear_result,
                    symmetry_error=symmetry_error,
                    finite_entries=math.isfinite(curvature),
                    positive_curvature=False,
                    breakdown_reason=reason,
                    residual_gradient_phase_seconds=(
                        rg_evaluation.phase_seconds
                    ),
                    normal_matrix_phase_seconds=(
                        normal_evaluation.phase_seconds
                    ),
                    terminal_matrix_materialized=True,
                    linear_solve_seconds=linear_seconds,
                    hessian_symmetry_check_seconds=symmetry_check_seconds,
                )
            )
            return (
                NonlinearSolveResult(
                    status="failed",
                    state=current,
                    records=tuple(records),
                    failure_reason=reason,
                ),
                None,
                None,
            )

        current_rg_phase_seconds = rg_evaluation.phase_seconds
        current_normal_phase_seconds = normal_evaluation.phase_seconds
        del rg_evaluation, normal_evaluation
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = current + delta
        candidate_start = perf_counter()
        try:
            candidate_rg, candidate_cache = (
                model.assemble_residual_gradient_phase(
                    candidate,
                    previous_state,
                    t_new=resolved_time,
                    dt=resolved_dt,
                )
            )
        except Exception as error:
            failed_phase_seconds = perf_counter() - candidate_start
            candidate_is_finite = bool(np.all(np.isfinite(candidate)))
            reference = candidate if candidate_is_finite else current
            increment_abs, increment_rel = _increment_metrics(delta, reference)
            reason = (
                "candidate residual-gradient phase failed: "
                f"{type(error).__name__}: {error}"
            )
            records.append(
                _iteration_record(
                    iteration=iteration,
                    metrics=current_metrics,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    solver_config=linear_solver_config,
                    linear_result=linear_result,
                    symmetry_error=symmetry_error,
                    finite_entries=candidate_is_finite,
                    positive_curvature=True,
                    breakdown_reason=reason,
                    residual_gradient_phase_seconds=(
                        current_rg_phase_seconds + failed_phase_seconds
                    ),
                    normal_matrix_phase_seconds=(
                        current_normal_phase_seconds
                    ),
                    terminal_matrix_materialized=False,
                    linear_solve_seconds=linear_seconds,
                    hessian_symmetry_check_seconds=symmetry_check_seconds,
                )
            )
            return (
                NonlinearSolveResult(
                    status="failed",
                    state=candidate if candidate_is_finite else current,
                    records=tuple(records),
                    failure_reason=reason,
                ),
                None,
                None,
            )

        candidate_metrics = _state_metrics(
            candidate_rg,
            residual_denominator=residual_denominator,
            gradient_denominator=gradient_denominator,
        )
        residual_change_rel = _relative_residual_change(
            candidate_metrics[0],
            current_metrics[0],
        )
        increment_abs, increment_rel = _increment_metrics(delta, candidate)
        terminal_rg_seconds = (
            current_rg_phase_seconds + candidate_rg.phase_seconds
        )

        gradient_converged = _stationary(
            candidate_metrics[2],
            candidate_metrics[3],
            gauss_newton_config,
        )
        residual_change_converged = (
            residual_change_rel
            <= gauss_newton_config.relative_residual_change_tolerance
        )
        if gradient_converged or residual_change_converged:
            convergence_reason = (
                "gradient" if gradient_converged else "residual_change"
            )
            records.append(
                _iteration_record(
                    iteration=iteration,
                    metrics=candidate_metrics,
                    residual_change_rel=residual_change_rel,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    solver_config=linear_solver_config,
                    linear_result=linear_result,
                    symmetry_error=symmetry_error,
                    finite_entries=True,
                    positive_curvature=True,
                    convergence_reason=convergence_reason,
                    breakdown_reason=None,
                    residual_gradient_phase_seconds=terminal_rg_seconds,
                    normal_matrix_phase_seconds=(
                        current_normal_phase_seconds
                    ),
                    terminal_matrix_materialized=False,
                    linear_solve_seconds=linear_seconds,
                    hessian_symmetry_check_seconds=symmetry_check_seconds,
                )
            )
            return (
                NonlinearSolveResult(
                    status="converged",
                    state=candidate,
                    records=tuple(records),
                    failure_reason=None,
                ),
                candidate_rg.decoded_state,
                candidate_cache,
            )

        state_scale = max(_euclidean_norm(candidate), 1.0)
        stagnation_floor = (
            math.sqrt(candidate.size)
            * np.finfo(np.float64).eps
            * state_scale
        )
        if increment_abs <= stagnation_floor:
            reason = (
                "nonconverged Gauss-Newton iteration stagnated at machine "
                f"scale: gradient_abs={candidate_metrics[2]:.17e}, "
                f"gradient_rel={candidate_metrics[3]:.17e}, "
                f"residual_change_rel={residual_change_rel:.17e}"
            )
            records.append(
                _iteration_record(
                    iteration=iteration,
                    metrics=candidate_metrics,
                    residual_change_rel=residual_change_rel,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    solver_config=linear_solver_config,
                    linear_result=linear_result,
                    symmetry_error=symmetry_error,
                    finite_entries=True,
                    positive_curvature=True,
                    breakdown_reason=reason,
                    residual_gradient_phase_seconds=terminal_rg_seconds,
                    normal_matrix_phase_seconds=(
                        current_normal_phase_seconds
                    ),
                    terminal_matrix_materialized=False,
                    linear_solve_seconds=linear_seconds,
                    hessian_symmetry_check_seconds=symmetry_check_seconds,
                )
            )
            return (
                NonlinearSolveResult(
                    status="failed",
                    state=candidate,
                    records=tuple(records),
                    failure_reason=reason,
                ),
                None,
                None,
            )

        if iteration == gauss_newton_config.max_iterations:
            reason = (
                "maximum Gauss-Newton iterations reached: "
                f"gradient_abs={candidate_metrics[2]:.17e}, "
                f"gradient_rel={candidate_metrics[3]:.17e}, "
                f"residual_abs={candidate_metrics[0]:.17e}, "
                f"residual_rel={candidate_metrics[1]:.17e}, "
                f"residual_change_rel={residual_change_rel:.17e}, "
                f"increment_abs={increment_abs:.17e}, "
                f"increment_rel={increment_rel:.17e}"
            )
            records.append(
                _iteration_record(
                    iteration=iteration,
                    metrics=candidate_metrics,
                    residual_change_rel=residual_change_rel,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    solver_config=linear_solver_config,
                    linear_result=linear_result,
                    symmetry_error=symmetry_error,
                    finite_entries=True,
                    positive_curvature=True,
                    breakdown_reason=reason,
                    residual_gradient_phase_seconds=terminal_rg_seconds,
                    normal_matrix_phase_seconds=(
                        current_normal_phase_seconds
                    ),
                    terminal_matrix_materialized=False,
                    linear_solve_seconds=linear_seconds,
                    hessian_symmetry_check_seconds=symmetry_check_seconds,
                )
            )
            return (
                NonlinearSolveResult(
                    status="failed",
                    state=candidate,
                    records=tuple(records),
                    failure_reason=reason,
                ),
                None,
                None,
            )

        candidate_normal_start = perf_counter()
        try:
            candidate_normal = model.assemble_normal_matrix_phase(
                candidate_cache,
                matrix_format=matrix_format,
            )
        except Exception as error:
            failed_phase_seconds = perf_counter() - candidate_normal_start
            reason = (
                "candidate normal-matrix phase failed: "
                f"{type(error).__name__}: {error}"
            )
            records.append(
                _iteration_record(
                    iteration=iteration,
                    metrics=candidate_metrics,
                    residual_change_rel=residual_change_rel,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    solver_config=linear_solver_config,
                    linear_result=linear_result,
                    symmetry_error=symmetry_error,
                    finite_entries=True,
                    positive_curvature=True,
                    breakdown_reason=reason,
                    residual_gradient_phase_seconds=terminal_rg_seconds,
                    normal_matrix_phase_seconds=(
                        current_normal_phase_seconds + failed_phase_seconds
                    ),
                    terminal_matrix_materialized=False,
                    linear_solve_seconds=linear_seconds,
                    hessian_symmetry_check_seconds=symmetry_check_seconds,
                )
            )
            return (
                NonlinearSolveResult(
                    status="failed",
                    state=candidate,
                    records=tuple(records),
                    failure_reason=reason,
                ),
                None,
                None,
            )
        del candidate_cache

        records.append(
            _iteration_record(
                iteration=iteration,
                metrics=candidate_metrics,
                residual_change_rel=residual_change_rel,
                increment_abs=increment_abs,
                increment_rel=increment_rel,
                solver_config=linear_solver_config,
                linear_result=linear_result,
                symmetry_error=symmetry_error,
                finite_entries=True,
                positive_curvature=True,
                breakdown_reason=None,
                residual_gradient_phase_seconds=current_rg_phase_seconds,
                normal_matrix_phase_seconds=current_normal_phase_seconds,
                terminal_matrix_materialized=True,
                linear_solve_seconds=linear_seconds,
                hessian_symmetry_check_seconds=symmetry_check_seconds,
            )
        )
        current = candidate
        rg_evaluation = candidate_rg
        normal_evaluation = candidate_normal
        current_metrics = candidate_metrics

    raise RuntimeError("unreachable Gauss-Newton iteration state")


__all__ = ["solve_gauss_newton_time_step"]
