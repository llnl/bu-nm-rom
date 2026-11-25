"""Local-manifold, reduced-coupling, model, and linear-solver APIs."""

from .config import (
    BlockJacobiConfig,
    CGConfig,
    GaussNewtonConfig,
    ReducedLinearSolverConfig,
    ReducedLinearSolverName,
)
from .coupling import (
    ReducedSourceCrossPlan,
    ReducedTargetCrossPlan,
    build_reduced_cross_plans,
    evaluate_reduced_subdomain_scalar_cross,
)
from .linear_solvers import (
    BlockJacobiPlan,
    ReducedLinearSolveResult,
    SparseCholeskySolver,
    build_block_jacobi_plan,
    solve_reduced_linear_system,
)
from .gauss_newton import solve_gauss_newton_time_step
from .manifolds import IdentityManifold
from .model import BurgersDDROMModel, DDROMLinearizationCache

__all__ = [
    "BlockJacobiConfig",
    "BlockJacobiPlan",
    "BurgersDDROMModel",
    "CGConfig",
    "DDROMLinearizationCache",
    "GaussNewtonConfig",
    "IdentityManifold",
    "ReducedLinearSolveResult",
    "ReducedLinearSolverConfig",
    "ReducedLinearSolverName",
    "ReducedSourceCrossPlan",
    "ReducedTargetCrossPlan",
    "SparseCholeskySolver",
    "build_block_jacobi_plan",
    "build_reduced_cross_plans",
    "evaluate_reduced_subdomain_scalar_cross",
    "solve_reduced_linear_system",
    "solve_gauss_newton_time_step",
]
