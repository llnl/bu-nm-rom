"""Demand-driven two-phase analytic-Jacobian Newton solver for the FOM."""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
import numpy.typing as npt

from ..api import DiscreteModel, NonlinearIterationRecord, NonlinearSolveResult
from ..config import LinearSolverConfig, NewtonConfig
from .linear_solvers import LINEAR_INFO_NONFINITE_SOLUTION, solve_linear_system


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
    if denominator < numerator / largest:
        return largest
    return numerator / denominator


def _residual_converged(
    residual_abs: float, residual_rel: float, config: NewtonConfig
) -> bool:
    return (
        residual_abs <= config.absolute_residual_tolerance
        or residual_rel <= config.relative_residual_tolerance
    )


def _increment_metrics(
    delta: npt.NDArray[np.float64],
    reference: npt.NDArray[np.float64],
) -> tuple[float, float]:
    increment_abs = _euclidean_norm(delta)
    denominator = max(
        _euclidean_norm(reference),
        math.sqrt(reference.size) * np.finfo(np.float64).eps,
    )
    return increment_abs, _finite_ratio(increment_abs, denominator)


def solve_newton_time_step(
    model: DiscreteModel,
    x_old: npt.ArrayLike,
    *,
    t_new: float,
    dt: float,
    newton_config: NewtonConfig,
    linear_solver_config: LinearSolverConfig,
) -> NonlinearSolveResult:
    """Advance one Backward-Euler step with full Newton.

    The fixed convention is ``J delta = -R`` followed by ``x = x + delta``.
    The previous time-step state is the only supported initial guess.  No line
    search, damping, frozen Jacobian, fallback, or failed-update continuation is
    performed.
    """

    if not isinstance(newton_config, NewtonConfig):
        raise TypeError("newton_config must be NewtonConfig")
    if not isinstance(linear_solver_config, LinearSolverConfig):
        raise TypeError("linear_solver_config must be LinearSolverConfig")
    old = np.ascontiguousarray(x_old, dtype=np.float64)
    if old.ndim != 1 or not np.all(np.isfinite(old)):
        raise ValueError("x_old must be a finite one-dimensional array")
    current = old.copy()

    try:
        residual_evaluation, linearization_cache = (
            model.assemble_residual_phase(
                current,
                old,
                t_new=t_new,
                dt=dt,
            )
        )
    except Exception as exc:
        return NonlinearSolveResult(
            status="failed",
            state=current,
            records=(),
            failure_reason=(
                "initial residual phase failure: "
                f"{type(exc).__name__}: {exc}"
            ),
        )

    initial_abs = _euclidean_norm(residual_evaluation.residual)
    denominator = max(initial_abs, np.finfo(np.float64).tiny)
    initial_rel = _finite_ratio(initial_abs, denominator)
    if _residual_converged(initial_abs, initial_rel, newton_config):
        return NonlinearSolveResult(
            status="converged", state=current, records=(), failure_reason=None
        )

    try:
        jacobian_evaluation = model.assemble_jacobian_phase(
            linearization_cache
        )
    except Exception as exc:
        return NonlinearSolveResult(
            status="failed",
            state=current,
            records=(),
            failure_reason=(
                "initial Jacobian phase failure: "
                f"{type(exc).__name__}: {exc}"
            ),
        )
    del linearization_cache

    records: list[NonlinearIterationRecord] = []
    for iteration in range(1, newton_config.max_iterations + 1):
        pre_abs = _euclidean_norm(residual_evaluation.residual)
        pre_rel = _finite_ratio(pre_abs, denominator)
        linear = solve_linear_system(
            jacobian_evaluation.jacobian,
            -residual_evaluation.residual,
            linear_solver_config,
        )
        if linear.status != "converged" or linear.solution is None:
            records.append(
                NonlinearIterationRecord(
                    iteration=iteration,
                    residual_abs=pre_abs,
                    residual_rel=pre_rel,
                    increment_abs=0.0,
                    increment_rel=0.0,
                    linear_solver=linear_solver_config.name,
                    linear_info=linear.info,
                    linear_iterations=linear.iterations,
                    residual_phase_seconds=(
                        residual_evaluation.phase_seconds
                    ),
                    jacobian_phase_seconds=(
                        jacobian_evaluation.phase_seconds
                    ),
                    terminal_matrix_materialized=True,
                    linear_solve_seconds=linear.solve_seconds,
                )
            )
            return NonlinearSolveResult(
                status="failed",
                state=current,
                records=tuple(records),
                failure_reason=(
                    "linear solve failure: "
                    f"{linear.failure_reason or 'unknown linear failure'}"
                ),
            )

        current_residual_phase_seconds = residual_evaluation.phase_seconds
        current_jacobian_phase_seconds = jacobian_evaluation.phase_seconds
        del residual_evaluation, jacobian_evaluation
        delta = np.asarray(linear.solution, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            candidate = current + delta
        if not np.all(np.isfinite(candidate)):
            increment_abs, increment_rel = _increment_metrics(delta, current)
            records.append(
                NonlinearIterationRecord(
                    iteration=iteration,
                    residual_abs=pre_abs,
                    residual_rel=pre_rel,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    linear_solver=linear_solver_config.name,
                    linear_info=LINEAR_INFO_NONFINITE_SOLUTION,
                    linear_iterations=linear.iterations,
                    residual_phase_seconds=current_residual_phase_seconds,
                    jacobian_phase_seconds=current_jacobian_phase_seconds,
                    terminal_matrix_materialized=True,
                    linear_solve_seconds=linear.solve_seconds,
                )
            )
            return NonlinearSolveResult(
                status="failed",
                state=current,
                records=tuple(records),
                failure_reason="Newton update produced nonfinite state entries",
            )

        increment_abs, increment_rel = _increment_metrics(delta, candidate)
        candidate_residual_start = perf_counter()
        try:
            candidate_residual, candidate_cache = (
                model.assemble_residual_phase(
                    candidate,
                    old,
                    t_new=t_new,
                    dt=dt,
                )
            )
        except Exception as exc:
            failed_phase_seconds = perf_counter() - candidate_residual_start
            records.append(
                NonlinearIterationRecord(
                    iteration=iteration,
                    residual_abs=pre_abs,
                    residual_rel=pre_rel,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    linear_solver=linear_solver_config.name,
                    linear_info=0,
                    linear_iterations=linear.iterations,
                    residual_phase_seconds=(
                        current_residual_phase_seconds + failed_phase_seconds
                    ),
                    jacobian_phase_seconds=current_jacobian_phase_seconds,
                    terminal_matrix_materialized=False,
                    linear_solve_seconds=linear.solve_seconds,
                )
            )
            return NonlinearSolveResult(
                status="failed",
                state=candidate,
                records=tuple(records),
                failure_reason=(
                    "candidate residual phase failure: "
                    f"{type(exc).__name__}: {exc}"
                ),
            )

        residual_abs = _euclidean_norm(candidate_residual.residual)
        residual_rel = _finite_ratio(residual_abs, denominator)
        terminal = _residual_converged(
            residual_abs,
            residual_rel,
            newton_config,
        )
        stagnation_floor = (
            math.sqrt(candidate.size)
            * np.finfo(np.float64).eps
            * max(_euclidean_norm(candidate), 1.0)
        )
        stagnated = not terminal and increment_abs <= stagnation_floor
        at_limit = iteration == newton_config.max_iterations
        if terminal or stagnated or at_limit:
            records.append(
                NonlinearIterationRecord(
                    iteration=iteration,
                    residual_abs=residual_abs,
                    residual_rel=residual_rel,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    linear_solver=linear_solver_config.name,
                    linear_info=linear.info,
                    linear_iterations=linear.iterations,
                    residual_phase_seconds=(
                        current_residual_phase_seconds
                        + candidate_residual.phase_seconds
                    ),
                    jacobian_phase_seconds=current_jacobian_phase_seconds,
                    terminal_matrix_materialized=False,
                    linear_solve_seconds=linear.solve_seconds,
                )
            )
            current = candidate
            if terminal:
                return NonlinearSolveResult(
                    status="converged",
                    state=current,
                    records=tuple(records),
                    failure_reason=None,
                )
            if stagnated:
                return NonlinearSolveResult(
                    status="failed",
                    state=current,
                    records=tuple(records),
                    failure_reason=(
                        "nonconverged Newton iteration stagnated at machine "
                        f"scale: residual_abs={residual_abs:.16e}, "
                        f"residual_rel={residual_rel:.16e}, "
                        f"increment_abs={increment_abs:.16e}, "
                        f"increment_rel={increment_rel:.16e}"
                    ),
                )
            return NonlinearSolveResult(
                status="failed",
                state=current,
                records=tuple(records),
                failure_reason=(
                    "Newton maximum iterations reached without satisfying "
                    "the residual criterion; "
                    f"residual_abs={residual_abs:.16e}, "
                    f"residual_rel={residual_rel:.16e}, "
                    f"increment_abs={increment_abs:.16e}, "
                    f"increment_rel={increment_rel:.16e}"
                ),
            )

        candidate_jacobian_start = perf_counter()
        try:
            candidate_jacobian = model.assemble_jacobian_phase(
                candidate_cache
            )
        except Exception as exc:
            failed_phase_seconds = perf_counter() - candidate_jacobian_start
            records.append(
                NonlinearIterationRecord(
                    iteration=iteration,
                    residual_abs=residual_abs,
                    residual_rel=residual_rel,
                    increment_abs=increment_abs,
                    increment_rel=increment_rel,
                    linear_solver=linear_solver_config.name,
                    linear_info=linear.info,
                    linear_iterations=linear.iterations,
                    residual_phase_seconds=(
                        current_residual_phase_seconds
                        + candidate_residual.phase_seconds
                    ),
                    jacobian_phase_seconds=(
                        current_jacobian_phase_seconds + failed_phase_seconds
                    ),
                    terminal_matrix_materialized=False,
                    linear_solve_seconds=linear.solve_seconds,
                )
            )
            return NonlinearSolveResult(
                status="failed",
                state=candidate,
                records=tuple(records),
                failure_reason=(
                    "candidate Jacobian phase failure: "
                    f"{type(exc).__name__}: {exc}"
                ),
            )
        del candidate_cache

        records.append(
            NonlinearIterationRecord(
                iteration=iteration,
                residual_abs=residual_abs,
                residual_rel=residual_rel,
                increment_abs=increment_abs,
                increment_rel=increment_rel,
                linear_solver=linear_solver_config.name,
                linear_info=linear.info,
                linear_iterations=linear.iterations,
                residual_phase_seconds=current_residual_phase_seconds,
                jacobian_phase_seconds=current_jacobian_phase_seconds,
                terminal_matrix_materialized=True,
                linear_solve_seconds=linear.solve_seconds,
            )
        )
        current = candidate
        residual_evaluation = candidate_residual
        jacobian_evaluation = candidate_jacobian

    # The at-limit branch above returns on the final configured iteration.
    final = records[-1]
    return NonlinearSolveResult(
        status="failed",
        state=current,
        records=tuple(records),
        failure_reason=(
            "Newton maximum iterations reached without satisfying the residual "
            "criterion; "
            f"residual_abs={final.residual_abs:.16e}, "
            f"residual_rel={final.residual_rel:.16e}, "
            f"increment_abs={final.increment_abs:.16e}, "
            f"increment_rel={final.increment_rel:.16e}"
        ),
    )


__all__ = ["solve_newton_time_step"]
