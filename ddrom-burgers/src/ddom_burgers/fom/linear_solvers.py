"""Checked sparse-direct and GMRES backends for full Newton."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
import warnings

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..config import LinearSolverConfig

Float64Vector = npt.NDArray[np.float64]

LINEAR_INFO_PRECONDITIONER_FAILURE = -10
LINEAR_INFO_DIRECT_FAILURE = -20
LINEAR_INFO_NONFINITE_SOLUTION = -30
LINEAR_INFO_EXCEPTION = -40


@dataclass(frozen=True)
class LinearSolveResult:
    status: str
    solution: Float64Vector | None
    info: int
    iterations: int
    residual_norm: float
    relative_residual_norm: float
    solve_seconds: float
    preconditioner: str
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in ("converged", "failed"):
            raise ValueError("status must be converged or failed")
        if self.status == "converged" and self.solution is None:
            raise ValueError("converged linear solve requires a solution")
        if self.status == "failed" and not self.failure_reason:
            raise ValueError("failed linear solve requires failure_reason")
        if self.iterations < 0:
            raise ValueError("iterations must be nonnegative")
        for name in ("residual_norm", "relative_residual_norm", "solve_seconds"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.solution is not None:
            solution = np.ascontiguousarray(self.solution, dtype=np.float64)
            if solution.ndim != 1 or not np.all(np.isfinite(solution)):
                raise ValueError("solution must be a finite one-dimensional array")
            solution.setflags(write=False)
            object.__setattr__(self, "solution", solution)


def _inputs(matrix: sp.spmatrix, rhs: npt.ArrayLike) -> tuple[sp.csr_matrix, Float64Vector]:
    A = sp.csr_matrix(matrix, dtype=np.float64, copy=True)
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    b = np.ascontiguousarray(rhs, dtype=np.float64)
    if A.shape[0] != A.shape[1] or b.shape != (A.shape[0],):
        raise ValueError("linear-system dimensions are inconsistent")
    if not np.all(np.isfinite(A.data)) or not np.all(np.isfinite(b)):
        raise ValueError("linear system contains nonfinite entries")
    return A, b


def _residuals(A: sp.csr_matrix, x: Float64Vector, b: Float64Vector) -> tuple[float, float]:
    absolute = float(np.linalg.norm(A @ x - b))
    relative = absolute / max(float(np.linalg.norm(b)), np.finfo(np.float64).tiny)
    return absolute, relative


def _failure(
    *, info: int, iterations: int, seconds: float, preconditioner: str,
    reason: str, residual_norm: float, relative_residual_norm: float,
) -> LinearSolveResult:
    return LinearSolveResult(
        status="failed", solution=None, info=info, iterations=iterations,
        residual_norm=residual_norm, relative_residual_norm=relative_residual_norm,
        solve_seconds=seconds, preconditioner=preconditioner, failure_reason=reason,
    )


def solve_linear_system(
    matrix: sp.spmatrix, rhs: npt.ArrayLike, config: LinearSolverConfig
) -> LinearSolveResult:
    """Solve ``matrix @ x = rhs`` and never silently fall back."""

    if not isinstance(config, LinearSolverConfig):
        raise TypeError("config must be LinearSolverConfig")
    A, b = _inputs(matrix, rhs)
    bnorm = float(np.linalg.norm(b))
    initial_rel = 0.0 if bnorm == 0.0 else 1.0
    start = perf_counter()

    if config.name == "sparse_direct":
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", spla.MatrixRankWarning)
                solution = np.asarray(spla.spsolve(A, b), dtype=np.float64)
        except Exception as exc:
            return _failure(
                info=LINEAR_INFO_DIRECT_FAILURE, iterations=0,
                seconds=perf_counter() - start, preconditioner="none",
                reason=f"sparse_direct failed: {type(exc).__name__}: {exc}",
                residual_norm=bnorm, relative_residual_norm=initial_rel,
            )
        if solution.shape != b.shape or not np.all(np.isfinite(solution)):
            return _failure(
                info=LINEAR_INFO_NONFINITE_SOLUTION, iterations=0,
                seconds=perf_counter() - start, preconditioner="none",
                reason="sparse_direct returned a nonfinite or malformed solution",
                residual_norm=bnorm, relative_residual_norm=initial_rel,
            )
        absolute, relative = _residuals(A, solution, b)
        return LinearSolveResult(
            status="converged", solution=solution, info=0, iterations=0,
            residual_norm=absolute, relative_residual_norm=relative,
            solve_seconds=perf_counter() - start, preconditioner="none",
        )

    elif config.name == "gmres":
        gmres = config.gmres
        preconditioner: spla.LinearOperator | None = None
        if gmres.preconditioner == "ilu":
            try:
                ilu = spla.spilu(
                    A.tocsc(), drop_tol=gmres.ilu_drop_tolerance,
                    fill_factor=gmres.ilu_fill_factor,
                )
                preconditioner = spla.LinearOperator(A.shape, matvec=ilu.solve, dtype=np.float64)
            except Exception as exc:
                return _failure(
                    info=LINEAR_INFO_PRECONDITIONER_FAILURE, iterations=0,
                    seconds=perf_counter() - start, preconditioner="ilu",
                    reason=f"GMRES ILU setup failed: {type(exc).__name__}: {exc}",
                    residual_norm=bnorm, relative_residual_norm=initial_rel,
                )

    iterations = 0
    def callback(_: object) -> None:
        nonlocal iterations
        iterations += 1

    try:
        solution, info = spla.gmres(
            A, b, M=preconditioner, rtol=gmres.rtol, atol=gmres.atol,
            restart=gmres.restart, maxiter=gmres.maxiter,
            callback=callback, callback_type="pr_norm",
        )
    except Exception as exc:
        return _failure(
            info=LINEAR_INFO_EXCEPTION, iterations=iterations,
            seconds=perf_counter() - start, preconditioner=gmres.preconditioner,
            reason=f"GMRES raised {type(exc).__name__}: {exc}",
            residual_norm=bnorm, relative_residual_norm=initial_rel,
        )

    solution = np.asarray(solution, dtype=np.float64)
    valid = solution.shape == b.shape and np.all(np.isfinite(solution))
    absolute, relative = _residuals(A, solution, b) if valid else (bnorm, initial_rel)
    if int(info) != 0:
        reason = (
            f"GMRES did not converge: info={int(info)}, iterations={iterations}, "
            f"residual_abs={absolute:.16e}"
            if int(info) > 0 else f"GMRES illegal input or breakdown: info={int(info)}"
        )
        return _failure(
            info=int(info), iterations=iterations, seconds=perf_counter() - start,
            preconditioner=gmres.preconditioner, reason=reason,
            residual_norm=absolute, relative_residual_norm=relative,
        )
    if not valid:
        return _failure(
            info=LINEAR_INFO_NONFINITE_SOLUTION, iterations=iterations,
            seconds=perf_counter() - start, preconditioner=gmres.preconditioner,
            reason="GMRES returned a nonfinite or malformed solution",
            residual_norm=absolute, relative_residual_norm=relative,
        )
    return LinearSolveResult(
        status="converged", solution=solution, info=0, iterations=iterations,
        residual_norm=absolute, relative_residual_norm=relative,
        solve_seconds=perf_counter() - start, preconditioner=gmres.preconditioner,
    )


__all__ = [
    "LINEAR_INFO_DIRECT_FAILURE", "LINEAR_INFO_EXCEPTION",
    "LINEAR_INFO_NONFINITE_SOLUTION", "LINEAR_INFO_PRECONDITIONER_FAILURE",
    "LinearSolveResult", "solve_linear_system",
]
