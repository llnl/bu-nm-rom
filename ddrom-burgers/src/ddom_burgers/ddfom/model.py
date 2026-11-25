"""Subdomain-assembled full-order Burgers model.

The solver state is subdomain-major ``[u_s; v_s]``.  Each subdomain is
evaluated sequentially with one shared boundary-independent local cross
operator, while one setup-time static CSR plan assembles the global Jacobian.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
import numpy.typing as npt

from ..api import JacobianPhaseEvaluation, ResidualPhaseEvaluation
from ..boundary import BoundarySpec
from ..config import BoundaryConfig
from ..grid import CellCenteredGrid
from ..indexing import DDStateLayout, StateLayout, SubdomainLayout
from ..metadata import stable_json_hash
from ..operators import (
    BurgersCrossLinearizationCache,
    BurgersCrossOperator,
    FixedCrossJacobianWorkspace,
)
from .assembly import (
    StaticCSRAssemblyPlan,
    build_static_csr_assembly_plan,
)
from .coupling import (
    SubdomainCrossPlan,
    build_subdomain_cross_plans,
    fill_subdomain_scalar_cross,
)

Float64Vector = npt.NDArray[np.float64]


@dataclass
class _SequentialWorkspace:
    """Private buffers reused by the explicitly sequential sid traversal."""

    u_cross: Float64Vector
    v_cross: Float64Vector
    candidate_values: Float64Vector
    candidate_block_values: tuple[Float64Vector, ...]
    candidate_block_multipliers: tuple[Float64Vector, ...]
    jacobian_data: Float64Vector

    @classmethod
    def create(
        cls,
        *,
        cross_size: int,
        assembly_plan: StaticCSRAssemblyPlan,
    ) -> "_SequentialWorkspace":
        candidate_values = np.empty(
            assembly_plan.candidate_count,
            dtype=np.float64,
        )
        candidate_block_values = tuple(
            candidate_values[block_plan.candidate_slice]
            for block_plan in assembly_plan.block_plans
        )
        candidate_block_multipliers = tuple(
            assembly_plan.candidate_multipliers[
                block_plan.candidate_slice
            ]
            for block_plan in assembly_plan.block_plans
        )
        return cls(
            u_cross=np.empty(cross_size, dtype=np.float64),
            v_cross=np.empty(cross_size, dtype=np.float64),
            candidate_values=candidate_values,
            candidate_block_values=candidate_block_values,
            candidate_block_multipliers=candidate_block_multipliers,
            jacobian_data=np.empty(assembly_plan.nnz, dtype=np.float64),
        )


@dataclass
class DDFOMLinearizationCache:
    """One-state collection of owning local Burgers linearization caches."""

    target_caches: tuple[BurgersCrossLinearizationCache, ...]
    t_new: float
    dt: float
    model_token: object = field(repr=False)
    generation: int
    assembly_plan: StaticCSRAssemblyPlan = field(repr=False)
    consumed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.target_caches, tuple):
            raise TypeError("target_caches must be a tuple")
        for target_cache in self.target_caches:
            if not isinstance(target_cache, BurgersCrossLinearizationCache):
                raise TypeError(
                    "target_caches must contain "
                    "BurgersCrossLinearizationCache values"
                )
        resolved_time = float(self.t_new)
        resolved_dt = float(self.dt)
        if not math.isfinite(resolved_time):
            raise ValueError("t_new must be finite")
        if not math.isfinite(resolved_dt) or resolved_dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        if isinstance(self.generation, (bool, np.bool_)) or not isinstance(
            self.generation,
            (int, np.integer),
        ):
            raise TypeError("generation must be an integer")
        resolved_generation = int(self.generation)
        if resolved_generation <= 0:
            raise ValueError("generation must be positive")
        if not isinstance(self.assembly_plan, StaticCSRAssemblyPlan):
            raise TypeError("assembly_plan must be StaticCSRAssemblyPlan")
        if type(self.consumed) is not bool:
            raise TypeError("consumed must be a bool")
        self.t_new = resolved_time
        self.dt = resolved_dt
        self.generation = resolved_generation


@dataclass(frozen=True)
class BurgersDDFOMModel:
    """Static-CSR DD-FOM for the nonconservative two-dimensional Burgers PDE."""

    grid: CellCenteredGrid
    decomposition: SubdomainLayout
    boundary: BoundaryConfig | BoundarySpec
    nu: float = 5.0e-3
    epsilon_up: float = 1.5e-6
    state_layout: DDStateLayout = field(init=False)
    canonical_state_layout: StateLayout = field(init=False)
    boundary_spec: BoundarySpec = field(init=False)
    cross_plans: tuple[SubdomainCrossPlan, ...] = field(init=False)
    local_grid: CellCenteredGrid = field(init=False)
    local_operator: BurgersCrossOperator = field(init=False)
    assembly_plan: StaticCSRAssemblyPlan = field(init=False)
    _fixed_jacobian_workspace: FixedCrossJacobianWorkspace = field(
        init=False,
        repr=False,
        compare=False,
    )
    _workspace: _SequentialWorkspace = field(
        init=False,
        repr=False,
        compare=False,
    )
    _coupling_plan_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _local_operator_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _global_csr_pattern_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _model_token: object = field(
        init=False,
        repr=False,
        compare=False,
    )
    _cache_generation: int = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.grid, CellCenteredGrid):
            raise TypeError("grid must be CellCenteredGrid")
        if not isinstance(self.decomposition, SubdomainLayout):
            raise TypeError("decomposition must be SubdomainLayout")
        if self.decomposition.grid != self.grid:
            raise ValueError("decomposition.grid must equal the supplied grid")
        if isinstance(self.boundary, BoundaryConfig):
            boundary_spec = BoundarySpec.from_config(self.boundary)
        elif isinstance(self.boundary, BoundarySpec):
            boundary_spec = self.boundary
        else:
            raise TypeError("boundary must be BoundaryConfig or BoundarySpec")

        nu = float(self.nu)
        epsilon = float(self.epsilon_up)
        if not math.isfinite(nu) or nu <= 0.0:
            raise ValueError("nu must be finite and positive")
        if not math.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon_up must be finite and positive")

        state_layout = DDStateLayout(self.decomposition)
        canonical_layout = StateLayout(Nx=self.grid.Nx, Ny=self.grid.Ny)
        local_grid = CellCenteredGrid(
            x_min=self.grid.x_min,
            x_max=(
                self.grid.x_min
                + self.decomposition.Nx_local * self.grid.dx
            ),
            y_min=self.grid.y_min,
            y_max=(
                self.grid.y_min
                + self.decomposition.Ny_local * self.grid.dy
            ),
            Nx=self.decomposition.Nx_local,
            Ny=self.decomposition.Ny_local,
        )
        spacing_tolerance = 64.0 * np.finfo(np.float64).eps
        if not math.isclose(
            local_grid.dx,
            self.grid.dx,
            rel_tol=0.0,
            abs_tol=spacing_tolerance * max(1.0, abs(self.grid.dx)),
        ):
            raise RuntimeError("local and global dx values disagree")
        if not math.isclose(
            local_grid.dy,
            self.grid.dy,
            rel_tol=0.0,
            abs_tol=spacing_tolerance * max(1.0, abs(self.grid.dy)),
        ):
            raise RuntimeError("local and global dy values disagree")

        local_operator = BurgersCrossOperator(
            grid=local_grid,
            nu=nu,
            epsilon_up=epsilon,
        )
        cross_plans = build_subdomain_cross_plans(
            state_layout,
            boundary_spec,
        )
        if len(cross_plans) != self.decomposition.nsub:
            raise RuntimeError("cross-plan count does not equal decomposition.nsub")
        for plan in cross_plans:
            if plan.target_size != local_operator.cross_size:
                raise RuntimeError("cross plan and local operator cross sizes disagree")
            if plan.N_local != local_operator.owned_size:
                raise RuntimeError("cross plan and local operator owned sizes disagree")

        assembly_plan = build_static_csr_assembly_plan(
            state_layout,
            cross_plans,
            local_operator.jacobian_structure,
        )
        workspace = _SequentialWorkspace.create(
            cross_size=local_operator.cross_size,
            assembly_plan=assembly_plan,
        )
        fixed_jacobian_workspace = (
            local_operator.create_fixed_jacobian_workspace()
        )
        coupling_hash = stable_json_hash(
            {
                "ordered_subdomain_cross_plan_sha256": [
                    plan.map_hash() for plan in cross_plans
                ]
            }
        )
        local_operator_hash = local_operator.metadata_hash()
        global_csr_pattern_hash = assembly_plan.pattern_hash()

        object.__setattr__(self, "boundary", boundary_spec)
        object.__setattr__(self, "boundary_spec", boundary_spec)
        object.__setattr__(self, "nu", nu)
        object.__setattr__(self, "epsilon_up", epsilon)
        object.__setattr__(self, "state_layout", state_layout)
        object.__setattr__(self, "canonical_state_layout", canonical_layout)
        object.__setattr__(self, "cross_plans", cross_plans)
        object.__setattr__(self, "local_grid", local_grid)
        object.__setattr__(self, "local_operator", local_operator)
        object.__setattr__(self, "assembly_plan", assembly_plan)
        object.__setattr__(
            self,
            "_fixed_jacobian_workspace",
            fixed_jacobian_workspace,
        )
        object.__setattr__(self, "_workspace", workspace)
        object.__setattr__(self, "_coupling_plan_sha256", coupling_hash)
        object.__setattr__(
            self,
            "_local_operator_sha256",
            local_operator_hash,
        )
        object.__setattr__(
            self,
            "_global_csr_pattern_sha256",
            global_csr_pattern_hash,
        )
        object.__setattr__(self, "_model_token", object())
        object.__setattr__(self, "_cache_generation", 0)

    def _state_vector(
        self,
        name: str,
        value: npt.ArrayLike,
    ) -> Float64Vector:
        result = np.asarray(value, dtype=np.float64)
        expected = (self.state_layout.state_size,)
        if result.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {result.shape}")
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} contains nonfinite values")
        return np.ascontiguousarray(result, dtype=np.float64)

    @staticmethod
    def _time_arguments(*, t_new: float, dt: float) -> tuple[float, float]:
        resolved_time = float(t_new)
        resolved_dt = float(dt)
        if not math.isfinite(resolved_time):
            raise ValueError("t_new must be finite")
        if not math.isfinite(resolved_dt) or resolved_dt <= 0.0:
            raise ValueError("dt must be finite and positive")
        return resolved_time, resolved_dt

    def from_fom_state(self, state_canonical: npt.ArrayLike) -> Float64Vector:
        """Convert component-major canonical state to DD solver ordering."""

        return self.state_layout.from_canonical(state_canonical)

    def to_fom_state(self, state_dd: npt.ArrayLike) -> Float64Vector:
        """Convert DD solver state to component-major canonical ordering."""

        return self.state_layout.to_canonical(state_dd)

    def _fill_local_crosses(
        self,
        plan: SubdomainCrossPlan,
        state_dd: Float64Vector,
    ) -> None:
        workspace = self._workspace
        fill_subdomain_scalar_cross(
            plan,
            state_dd,
            field="u",
            out=workspace.u_cross,
        )
        fill_subdomain_scalar_cross(
            plan,
            state_dd,
            field="v",
            out=workspace.v_cross,
        )

    def assemble_residual_phase(
        self,
        x_new: npt.ArrayLike,
        x_old: npt.ArrayLike,
        *,
        t_new: float,
        dt: float,
    ) -> tuple[ResidualPhaseEvaluation, DDFOMLinearizationCache]:
        start = time.perf_counter()
        generation = self._cache_generation + 1
        object.__setattr__(self, "_cache_generation", generation)
        new = self._state_vector("x_new", x_new)
        old = self._state_vector("x_old", x_old)
        resolved_time, resolved_dt = self._time_arguments(
            t_new=t_new,
            dt=dt,
        )

        residual = np.empty(self.state_layout.state_size, dtype=np.float64)
        target_caches: list[BurgersCrossLinearizationCache] = []

        for plan in self.cross_plans:
            self._fill_local_crosses(plan, new)
            evaluation, target_cache = (
                self.local_operator.assemble_residual_phase(
                    self._workspace.u_cross,
                    self._workspace.v_cross,
                    old[plan.owned_u_dd_slice],
                    old[plan.owned_v_dd_slice],
                    dt=resolved_dt,
                )
            )
            residual[plan.owned_u_dd_slice] = evaluation.residual_u
            residual[plan.owned_v_dd_slice] = evaluation.residual_v
            target_caches.append(target_cache)

        try:
            phase_evaluation = ResidualPhaseEvaluation(
                residual=residual,
                phase_seconds=time.perf_counter() - start,
                metadata={
                    "model": (
                        "subdomain_assembled_cell_centered_fv_burgers_ddfom"
                    ),
                    "pde_form": "nonconservative",
                    "residual_scaling": "(x_new-x_old)/dt+C-nu*L",
                    "newton_convention": (
                        "J_delta_equals_minus_R; x_new_equals_x_plus_delta"
                    ),
                    "state_ordering": "subdomain-major_[u_s;v_s]",
                    "canonical_state_ordering": (
                        "component-major_[u_global;v_global]"
                    ),
                    "nsub_x": self.decomposition.nsub_x,
                    "nsub_y": self.decomposition.nsub_y,
                    "N_local": self.decomposition.N_local,
                    "local_shape": list(self.decomposition.local_shape),
                    "t_new": resolved_time,
                    "dt": resolved_dt,
                    "nu": self.nu,
                    "epsilon_up": self.epsilon_up,
                    "coupling_plan_sha256": self._coupling_plan_sha256,
                    "local_operator_sha256": self._local_operator_sha256,
                    "global_csr_pattern_sha256": (
                        self._global_csr_pattern_sha256
                    ),
                    "assembly_policy": "demand_driven_two_phase",
                    "assembly_phase": "residual",
                    "cache_generation": generation,
                    "target_cache_count": len(target_caches),
                    "jacobian_materialized": False,
                    "cross_state_mapping": "direct_index",
                    "parallelism": "none",
                },
            )
        except ValueError as error:
            if "residual contains nonfinite values" in str(error):
                raise FloatingPointError(
                    "DD-FOM residual contains nonfinite values"
                ) from error
            raise
        cache = DDFOMLinearizationCache(
            target_caches=tuple(target_caches),
            t_new=resolved_time,
            dt=resolved_dt,
            model_token=self._model_token,
            generation=generation,
            assembly_plan=self.assembly_plan,
        )
        return phase_evaluation, cache

    def assemble_jacobian_phase(
        self,
        cache: DDFOMLinearizationCache,
    ) -> JacobianPhaseEvaluation:
        start = time.perf_counter()
        if not isinstance(cache, DDFOMLinearizationCache):
            raise TypeError("cache must be DDFOMLinearizationCache")
        if cache.model_token is not self._model_token:
            raise ValueError("cache belongs to a different DD-FOM model")
        if cache.generation != self._cache_generation:
            raise RuntimeError("cache generation is stale")
        if cache.consumed:
            raise RuntimeError("cache has already been consumed")
        if cache.assembly_plan is not self.assembly_plan:
            raise ValueError("cache assembly plan does not match the model")
        if len(cache.target_caches) != self.decomposition.nsub:
            raise ValueError(
                "cache must contain one target cache per subdomain"
            )
        if any(
            target_cache.dt != cache.dt
            for target_cache in cache.target_caches
        ):
            raise ValueError("target cache dt values do not match the cache")
        cache.consumed = True

        workspace = self._workspace
        for sid, target_cache in enumerate(cache.target_caches):
            block_start = 4 * sid
            uu_values = workspace.candidate_block_values[block_start]
            uv_values = workspace.candidate_block_values[block_start + 1]
            vu_values = workspace.candidate_block_values[block_start + 2]
            vv_values = workspace.candidate_block_values[block_start + 3]
            self.local_operator.fill_fixed_jacobian_from_cache_into(
                target_cache,
                uu_out=uu_values,
                uv_out=uv_values,
                vu_out=vu_values,
                vv_out=vv_values,
                workspace=self._fixed_jacobian_workspace.convection,
            )
            np.multiply(
                uu_values,
                workspace.candidate_block_multipliers[block_start],
                out=uu_values,
            )
            np.multiply(
                uv_values,
                workspace.candidate_block_multipliers[block_start + 1],
                out=uv_values,
            )
            np.multiply(
                vu_values,
                workspace.candidate_block_multipliers[block_start + 2],
                out=vu_values,
            )
            np.multiply(
                vv_values,
                workspace.candidate_block_multipliers[block_start + 3],
                out=vv_values,
            )

        self.assembly_plan.reduce_candidate_values(
            workspace.candidate_values,
            out=workspace.jacobian_data,
        )
        jacobian = self.assembly_plan.csr_from_data(
            workspace.jacobian_data
        )
        try:
            return JacobianPhaseEvaluation(
                jacobian=jacobian,
                phase_seconds=time.perf_counter() - start,
                metadata={
                    "model": (
                        "subdomain_assembled_cell_centered_fv_burgers_ddfom"
                    ),
                    "pde_form": "nonconservative",
                    "residual_scaling": "(x_new-x_old)/dt+C-nu*L",
                    "newton_convention": (
                        "J_delta_equals_minus_R; x_new_equals_x_plus_delta"
                    ),
                    "state_ordering": "subdomain-major_[u_s;v_s]",
                    "canonical_state_ordering": (
                        "component-major_[u_global;v_global]"
                    ),
                    "nsub_x": self.decomposition.nsub_x,
                    "nsub_y": self.decomposition.nsub_y,
                    "N_local": self.decomposition.N_local,
                    "local_shape": list(self.decomposition.local_shape),
                    "t_new": cache.t_new,
                    "dt": cache.dt,
                    "nu": self.nu,
                    "epsilon_up": self.epsilon_up,
                    "coupling_plan_sha256": self._coupling_plan_sha256,
                    "local_operator_sha256": self._local_operator_sha256,
                    "global_csr_pattern_sha256": (
                        self._global_csr_pattern_sha256
                    ),
                    "assembly_policy": "demand_driven_two_phase",
                    "assembly_phase": "jacobian",
                    "cache_generation": cache.generation,
                    "target_cache_count": len(cache.target_caches),
                    "jacobian_materialized": True,
                    "jacobian": "analytic",
                    "local_jacobian_data": "fixed_5_3_3_5",
                    "jacobian_assembly": "static_csr_data",
                    "duplicate_reduction": (
                        "candidate_order_rank_accumulation"
                    ),
                    "parallelism": "none",
                },
            )
        except ValueError as error:
            if "jacobian contains nonfinite entries" in str(error):
                raise FloatingPointError(
                    "DD-FOM Jacobian contains nonfinite values"
                ) from error
            raise

    def to_canonical_dict(self) -> dict[str, Any]:
        """Return deterministic setup metadata without mutable workspace data."""

        return {
            "model": "BurgersDDFOMModel",
            "grid": self.grid.to_canonical_dict(),
            "canonical_state_layout": (
                self.canonical_state_layout.to_canonical_dict()
            ),
            "dd_state_layout": self.state_layout.to_canonical_dict(),
            "decomposition": self.decomposition.to_canonical_dict(),
            "boundary": self.boundary_spec.to_canonical_dict(),
            "nu": self.nu,
            "epsilon_up": self.epsilon_up,
            "local_grid": self.local_grid.to_canonical_dict(),
            "local_shared_operator": self.local_operator.to_canonical_dict(),
            "coupling_plan_sha256": self._coupling_plan_sha256,
            "coupling_plan_hashes": [
                plan.map_hash() for plan in self.cross_plans
            ],
            "static_assembly": self.assembly_plan.to_canonical_dict(),
            "source": "absent",
            "pressure": "absent",
            "incompressibility_constraint": "absent",
            "cross_state_mapping": "direct_index",
            "local_jacobian_data": "fixed_5_3_3_5",
            "jacobian_assembly": "static_csr_data",
            "duplicate_reduction": (
                "candidate_order_rank_accumulation"
            ),
            "assembly_policy": "demand_driven_two_phase",
            "parallelism": "none",
        }


__all__ = ["BurgersDDFOMModel", "DDFOMLinearizationCache"]
