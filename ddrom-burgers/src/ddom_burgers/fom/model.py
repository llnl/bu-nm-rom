"""Backward-Euler finite-volume full-order Burgers model."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import numpy as np
import numpy.typing as npt

from ..api import JacobianPhaseEvaluation, ResidualPhaseEvaluation
from ..boundary import (
    BoundarySpec,
    DirectGlobalCrossPlan,
    build_direct_global_cross_plan,
)
from ..config import BoundaryConfig
from ..grid import CellCenteredGrid
from ..indexing import StateLayout
from ..operators import (
    BurgersCrossLinearizationCache,
    BurgersCrossOperator,
    ConvectionOperator,
    DiffusionOperator,
    FaceConnectivity,
    FixedCrossJacobianWorkspace,
    SpatialEvaluation,
)
from .assembly import (
    FOMStaticCSRAssemblyPlan,
    build_fom_static_csr_assembly_plan,
)

Float64Vector = npt.NDArray[np.float64]


@dataclass
class _SequentialWorkspace:
    """Private buffers reused by the sequential global FOM evaluation."""

    u_cross: Float64Vector
    v_cross: Float64Vector
    residual: Float64Vector
    candidate_values: Float64Vector
    jacobian_data: Float64Vector

    @classmethod
    def create(
        cls,
        *,
        cross_size: int,
        state_size: int,
        candidate_count: int,
        jacobian_nnz: int,
    ) -> "_SequentialWorkspace":
        return cls(
            u_cross=np.empty(cross_size, dtype=np.float64),
            v_cross=np.empty(cross_size, dtype=np.float64),
            residual=np.empty(state_size, dtype=np.float64),
            candidate_values=np.empty(candidate_count, dtype=np.float64),
            jacobian_data=np.empty(jacobian_nnz, dtype=np.float64),
        )


@dataclass
class FOMLinearizationCache:
    """One-state cache consumed by delayed global Jacobian assembly."""

    cross_cache: BurgersCrossLinearizationCache
    t_new: float
    dt: float
    model_token: object = field(repr=False)
    generation: int
    assembly_plan: FOMStaticCSRAssemblyPlan = field(repr=False)
    consumed: bool = False

    def __post_init__(self) -> None:
        if not isinstance(
            self.cross_cache,
            BurgersCrossLinearizationCache,
        ):
            raise TypeError(
                "cross_cache must be BurgersCrossLinearizationCache"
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
        if not isinstance(self.assembly_plan, FOMStaticCSRAssemblyPlan):
            raise TypeError("assembly_plan must be FOMStaticCSRAssemblyPlan")
        if type(self.consumed) is not bool:
            raise TypeError("consumed must be a bool")
        self.t_new = resolved_time
        self.dt = resolved_dt
        self.generation = resolved_generation


@dataclass(frozen=True)
class BurgersFOMModel:
    """Global cell-centered FOM for ``q_t + (q·grad)q = nu*laplacian(q)``.

    Residual and Jacobian use one immutable direct ghost plan, one shared
    cross operator, and one setup-time static global CSR assembly plan.
    """

    grid: CellCenteredGrid
    boundary: BoundaryConfig | BoundarySpec
    nu: float = 5.0e-3
    epsilon_up: float = 1.5e-6
    state_layout: StateLayout = field(init=False)
    boundary_spec: BoundarySpec = field(init=False)
    cross_map: DirectGlobalCrossPlan = field(init=False)
    cross_operator: BurgersCrossOperator = field(init=False)
    face_connectivity: FaceConnectivity = field(init=False)
    convection_operator: ConvectionOperator = field(init=False)
    diffusion_operator: DiffusionOperator = field(init=False)
    assembly_plan: FOMStaticCSRAssemblyPlan = field(init=False)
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
    _cross_map_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _global_csr_pattern_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )
    _face_map_sha256: str = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.grid, CellCenteredGrid):
            raise TypeError("grid must be CellCenteredGrid")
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

        state_layout = StateLayout(Nx=self.grid.Nx, Ny=self.grid.Ny)
        cross_map = build_direct_global_cross_plan(
            self.grid,
            boundary_spec,
        )
        cross_operator = BurgersCrossOperator(
            grid=self.grid,
            nu=nu,
            epsilon_up=epsilon,
        )
        connectivity = cross_operator.face_connectivity
        if connectivity.cross_size != cross_map.target_size:
            raise RuntimeError("face connectivity and direct cross plan disagree")
        convection = cross_operator.convection_operator
        diffusion = cross_operator.diffusion_operator
        assembly_plan = build_fom_static_csr_assembly_plan(
            state_layout,
            cross_map,
            cross_operator.jacobian_structure,
        )
        workspace = _SequentialWorkspace.create(
            cross_size=cross_map.target_size,
            state_size=state_layout.state_size,
            candidate_count=assembly_plan.candidate_count,
            jacobian_nnz=assembly_plan.nnz,
        )
        fixed_jacobian_workspace = (
            cross_operator.create_fixed_jacobian_workspace()
        )

        object.__setattr__(self, "boundary_spec", boundary_spec)
        object.__setattr__(self, "boundary", boundary_spec)
        object.__setattr__(self, "nu", nu)
        object.__setattr__(self, "epsilon_up", epsilon)
        object.__setattr__(self, "state_layout", state_layout)
        object.__setattr__(self, "cross_map", cross_map)
        object.__setattr__(self, "cross_operator", cross_operator)
        object.__setattr__(self, "face_connectivity", connectivity)
        object.__setattr__(self, "convection_operator", convection)
        object.__setattr__(self, "diffusion_operator", diffusion)
        object.__setattr__(self, "assembly_plan", assembly_plan)
        object.__setattr__(
            self,
            "_fixed_jacobian_workspace",
            fixed_jacobian_workspace,
        )
        object.__setattr__(self, "_workspace", workspace)
        object.__setattr__(self, "_model_token", object())
        object.__setattr__(self, "_cache_generation", 0)
        object.__setattr__(
            self,
            "_cross_map_sha256",
            cross_map.map_hash(),
        )
        object.__setattr__(
            self,
            "_global_csr_pattern_sha256",
            assembly_plan.pattern_hash(),
        )
        object.__setattr__(
            self,
            "_face_map_sha256",
            connectivity.metadata_hash(),
        )

    def _state_vector(self, name: str, value: npt.ArrayLike) -> Float64Vector:
        result = np.asarray(value, dtype=np.float64)
        if result.shape != (self.state_layout.state_size,):
            raise ValueError(
                f"{name} must have shape ({self.state_layout.state_size},), got {result.shape}"
            )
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

    def _fill_crosses(self, state: Float64Vector) -> None:
        workspace = self._workspace
        self.cross_map.apply(
            state[self.state_layout.u_slice],
            out=workspace.u_cross,
        )
        self.cross_map.apply(
            state[self.state_layout.v_slice],
            out=workspace.v_cross,
        )

    def expand_state(self, state: npt.ArrayLike) -> tuple[Float64Vector, Float64Vector]:
        vector = self._state_vector("state", state)
        self._fill_crosses(vector)
        return (
            self._workspace.u_cross.copy(),
            self._workspace.v_cross.copy(),
        )

    def spatial_evaluation(
        self,
        state: npt.ArrayLike,
    ) -> SpatialEvaluation:
        vector = self._state_vector("state", state)
        self._fill_crosses(vector)
        return self.cross_operator.spatial_evaluation(
            self._workspace.u_cross,
            self._workspace.v_cross,
        )

    def assemble_residual_phase(
        self,
        x_new: npt.ArrayLike,
        x_old: npt.ArrayLike,
        *,
        t_new: float,
        dt: float,
    ) -> tuple[ResidualPhaseEvaluation, FOMLinearizationCache]:
        """Assemble the residual and retain one delayed-Jacobian cache."""

        start = time.perf_counter()
        generation = self._cache_generation + 1
        object.__setattr__(self, "_cache_generation", generation)
        new = self._state_vector("x_new", x_new)
        old = self._state_vector("x_old", x_old)
        resolved_time, resolved_dt = self._time_arguments(
            t_new=t_new,
            dt=dt,
        )

        self._fill_crosses(new)
        workspace = self._workspace
        cross_evaluation, cross_cache = (
            self.cross_operator.assemble_residual_phase(
                workspace.u_cross,
                workspace.v_cross,
                old[self.state_layout.u_slice],
                old[self.state_layout.v_slice],
                dt=resolved_dt,
            )
        )
        workspace.residual[self.state_layout.u_slice] = (
            cross_evaluation.residual_u
        )
        workspace.residual[self.state_layout.v_slice] = (
            cross_evaluation.residual_v
        )
        if not np.all(np.isfinite(workspace.residual)):
            raise FloatingPointError("FOM residual contains nonfinite values")

        phase_evaluation = ResidualPhaseEvaluation(
            residual=workspace.residual.copy(),
            phase_seconds=time.perf_counter() - start,
            metadata={
                "model": "global_cell_centered_fv_burgers_fom",
                "pde_form": "nonconservative",
                "residual_scaling": "(x_new-x_old)/dt+C-nu*L",
                "newton_convention": (
                    "J_delta_equals_minus_R; x_new_equals_x_plus_delta"
                ),
                "t_new": resolved_time,
                "dt": resolved_dt,
                "nu": self.nu,
                "epsilon_up": self.epsilon_up,
                "cross_map_sha256": self._cross_map_sha256,
                "global_csr_pattern_sha256": (
                    self._global_csr_pattern_sha256
                ),
                "face_map_sha256": self._face_map_sha256,
                "assembly_policy": "demand_driven_two_phase",
                "assembly_phase": "residual",
                "cache_generation": generation,
                "jacobian_materialized": False,
                "cross_state_mapping": "direct_index",
                "parallelism": "none",
            },
        )
        cache = FOMLinearizationCache(
            cross_cache=cross_cache,
            t_new=resolved_time,
            dt=resolved_dt,
            model_token=self._model_token,
            generation=generation,
            assembly_plan=self.assembly_plan,
        )
        return phase_evaluation, cache

    def assemble_jacobian_phase(
        self,
        cache: FOMLinearizationCache,
    ) -> JacobianPhaseEvaluation:
        """Consume a valid Phase-A cache and assemble the global Jacobian."""

        start = time.perf_counter()
        if not isinstance(cache, FOMLinearizationCache):
            raise TypeError("cache must be FOMLinearizationCache")
        if cache.model_token is not self._model_token:
            raise ValueError("cache belongs to a different FOM model")
        if cache.generation != self._cache_generation:
            raise RuntimeError("cache generation is stale")
        if cache.consumed:
            raise RuntimeError("cache has already been consumed")
        if cache.assembly_plan is not self.assembly_plan:
            raise ValueError("cache assembly plan does not match the model")
        if cache.cross_cache.dt != cache.dt:
            raise ValueError("cross cache dt does not match the FOM cache")
        cache.consumed = True

        workspace = self._workspace
        fixed_jacobian_data = self._fixed_jacobian_workspace
        self.cross_operator.fill_fixed_jacobian_from_cache_into(
            cache.cross_cache,
            uu_out=fixed_jacobian_data.uu,
            uv_out=fixed_jacobian_data.uv,
            vu_out=fixed_jacobian_data.vu,
            vv_out=fixed_jacobian_data.vv,
            workspace=fixed_jacobian_data.convection,
        )
        block_data = (
            fixed_jacobian_data.uu,
            fixed_jacobian_data.uv,
            fixed_jacobian_data.vu,
            fixed_jacobian_data.vv,
        )
        for block_plan, values in zip(
            self.assembly_plan.block_plans,
            block_data,
            strict=True,
        ):
            candidate_slice = block_plan.candidate_slice
            np.multiply(
                values,
                self.assembly_plan.candidate_multipliers[
                    candidate_slice
                ],
                out=workspace.candidate_values[candidate_slice],
            )

        self.assembly_plan.reduce_candidate_values(
            workspace.candidate_values,
            out=workspace.jacobian_data,
        )
        jacobian = self.assembly_plan.csr_from_data(
            workspace.jacobian_data
        )
        if not np.all(np.isfinite(jacobian.data)):
            raise FloatingPointError("FOM Jacobian contains nonfinite values")

        return JacobianPhaseEvaluation(
            jacobian=jacobian,
            phase_seconds=time.perf_counter() - start,
            metadata={
                "model": "global_cell_centered_fv_burgers_fom",
                "pde_form": "nonconservative",
                "residual_scaling": "(x_new-x_old)/dt+C-nu*L",
                "newton_convention": (
                    "J_delta_equals_minus_R; x_new_equals_x_plus_delta"
                ),
                "t_new": cache.t_new,
                "dt": cache.dt,
                "nu": self.nu,
                "epsilon_up": self.epsilon_up,
                "cross_map_sha256": self._cross_map_sha256,
                "global_csr_pattern_sha256": (
                    self._global_csr_pattern_sha256
                ),
                "face_map_sha256": self._face_map_sha256,
                "assembly_policy": "demand_driven_two_phase",
                "assembly_phase": "jacobian",
                "cache_generation": cache.generation,
                "jacobian_materialized": True,
                "jacobian": "analytic",
                "cross_state_mapping": "direct_index",
                "local_jacobian_data": "fixed_5_3_3_5",
                "jacobian_assembly": "static_csr_data",
                "duplicate_reduction": (
                    "candidate_order_rank_accumulation"
                ),
                "parallelism": "none",
            },
        )

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "model": "BurgersFOMModel",
            "grid": self.grid.to_canonical_dict(),
            "state_layout": self.state_layout.to_canonical_dict(),
            "boundary": self.boundary_spec.to_canonical_dict(),
            "nu": self.nu,
            "epsilon_up": self.epsilon_up,
            "convection": self.convection_operator.to_canonical_dict(),
            "diffusion": {
                "face_gradient": "central",
                "cell_divergence": "finite_volume",
                "laplacian_shape": list(self.diffusion_operator.laplacian_cross.shape),
            },
            "cross_map": self.cross_map.to_canonical_dict(),
            "face_connectivity": self.face_connectivity.to_canonical_dict(),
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


__all__ = ["BurgersFOMModel", "FOMLinearizationCache", "SpatialEvaluation"]
