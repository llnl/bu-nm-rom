#!/usr/bin/env python3
"""Run one configured local-manifold DD-ROM trajectory from JSON."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence, cast

import numpy as np
import numpy.typing as npt
import scipy

REPOSITORY_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ddom_burgers.boundary import BoundarySpec
from ddom_burgers.config import (
    BoundaryConfig,
    NumericsConfig,
    PhysicsConfig,
    TimeConfig,
)
from ddom_burgers.ddfom.model import BurgersDDFOMModel
from ddom_burgers.ddrom import (
    BlockJacobiConfig,
    BurgersDDROMModel,
    CGConfig,
    DDROMLinearizationCache,
    GaussNewtonConfig,
    IdentityManifold,
    ReducedLinearSolverConfig,
    build_block_jacobi_plan,
    solve_gauss_newton_time_step,
)
from ddom_burgers.ddrom.artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    load_manifold_pair,
)
from ddom_burgers.ddrom.linear_solvers import SparseCholeskySolver
from ddom_burgers.execution_utils import (
    build_initial_state,
    parameter_arrays,
    reject_config_indirection,
    require_finite,
    require_integer,
    require_mapping,
    resolve_from_config,
    write_json_atomic,
    write_npz_atomic,
)
from ddom_burgers.grid import CellCenteredGrid
from ddom_burgers.indexing import StateLayout, SubdomainLayout
from ddom_burgers.metadata import stable_json_hash, to_jsonable

DDROM_REQUIRED_CONFIG_SECTIONS = (
    "case",
    "domain",
    "grid",
    "decomposition",
    "physics",
    "boundary",
    "time",
    "initial_condition",
    "manifold",
    "gauss_newton",
    "linear_solver",
    "output",
    "logging",
)

SOLVER_STATE_ORDERING = "subdomain-major_[u_s;v_s]"
REDUCED_STATE_ORDERING = "subdomain-major_[z_u_s;z_v_s]"
OUTPUT_STATE_ORDERING = "component-major_[u_global;v_global]"
ENCODER_POLICY = "initial_state_only"

_MATRIX_FORMAT_BY_SOLVER = {
    "dense_direct": "dense",
    "sparse_direct": "csc",
    "sparse_cholesky": "csc_lower",
    "cg": "symmetric_blocks",
}


def _require_fields(
    value: Mapping[str, Any],
    fields: Sequence[str],
    name: str,
) -> None:
    missing = [field for field in fields if field not in value]
    if missing:
        raise ValueError(f"{name} is missing required fields: {missing}")


def _reject_extra_fields(
    value: Mapping[str, Any],
    allowed: Sequence[str],
    name: str,
) -> None:
    allowed_names = set(allowed)
    extra = sorted(str(field) for field in value if field not in allowed_names)
    if extra:
        raise ValueError(f"{name} contains unsupported fields: {extra}")


def _validate_required_sections(document: Mapping[str, Any]) -> None:
    missing = [
        section
        for section in DDROM_REQUIRED_CONFIG_SECTIONS
        if section not in document
    ]
    if missing:
        raise ValueError(
            f"DD-ROM configuration is missing required sections: {missing}"
        )


def _parse_manifold_config(value: Mapping[str, Any]) -> dict[str, str]:
    manifold = require_mapping(value, "manifold")

    if "name" in manifold:
        raise ValueError("manifold does not support 'name'; use 'kind'")
    _require_fields(manifold, ("kind",), "manifold")
    kind = manifold["kind"]
    if not isinstance(kind, str):
        raise TypeError("manifold.kind must be a string")
    if kind == "identity":
        _reject_extra_fields(manifold, ("kind",), "manifold")
        return {"kind": "identity"}
    if kind not in ("pod", "ae"):
        raise ValueError(
            "manifold.kind must be 'identity', 'pod', or 'ae'"
        )

    artifact_fields = ("kind", "u_artifact", "v_artifact")
    _require_fields(manifold, artifact_fields, "manifold")
    _reject_extra_fields(manifold, artifact_fields, "manifold")
    u_artifact = manifold["u_artifact"]
    v_artifact = manifold["v_artifact"]
    if not isinstance(u_artifact, str):
        raise TypeError("manifold.u_artifact must be a string")
    if not isinstance(v_artifact, str):
        raise TypeError("manifold.v_artifact must be a string")
    if not u_artifact.strip():
        raise ValueError("manifold.u_artifact must be a nonempty path string")
    if not v_artifact.strip():
        raise ValueError("manifold.v_artifact must be a nonempty path string")
    return {
        "kind": kind,
        "u_artifact": u_artifact,
        "v_artifact": v_artifact,
    }


def _build_gauss_newton_config(
    value: Mapping[str, Any],
) -> GaussNewtonConfig:
    config = require_mapping(value, "gauss_newton")
    fields = (
        "absolute_gradient_tolerance",
        "relative_gradient_tolerance",
        "relative_residual_change_tolerance",
        "hessian_symmetry_tolerance",
        "max_iterations",
    )
    _require_fields(config, fields, "gauss_newton")
    _reject_extra_fields(config, fields, "gauss_newton")
    return GaussNewtonConfig(
        absolute_gradient_tolerance=require_finite(
            config["absolute_gradient_tolerance"],
            "gauss_newton.absolute_gradient_tolerance",
        ),
        relative_gradient_tolerance=require_finite(
            config["relative_gradient_tolerance"],
            "gauss_newton.relative_gradient_tolerance",
        ),
        relative_residual_change_tolerance=require_finite(
            config["relative_residual_change_tolerance"],
            "gauss_newton.relative_residual_change_tolerance",
        ),
        hessian_symmetry_tolerance=require_finite(
            config["hessian_symmetry_tolerance"],
            "gauss_newton.hessian_symmetry_tolerance",
        ),
        max_iterations=require_integer(
            config["max_iterations"],
            "gauss_newton.max_iterations",
        ),
    )


def _build_reduced_linear_solver_config(
    value: Mapping[str, Any],
) -> ReducedLinearSolverConfig:
    config = require_mapping(value, "linear_solver")
    allowed_fields = ("name", "cg", "preconditioner")
    _require_fields(config, ("name",), "linear_solver")
    _reject_extra_fields(config, allowed_fields, "linear_solver")
    name = str(config["name"])
    if name not in (
        "dense_direct",
        "sparse_direct",
        "sparse_cholesky",
        "cg",
    ):
        raise ValueError(
            "linear_solver.name must be 'dense_direct', 'sparse_direct', "
            "'sparse_cholesky', or 'cg'"
        )
    if name == "cg":
        _require_fields(config, ("cg",), "linear_solver")

    cg_config: CGConfig | None = None
    preconditioner_config: BlockJacobiConfig | None = None

    if "cg" in config:
        cg_value = require_mapping(config["cg"], "linear_solver.cg")
        cg_fields = ("rtol", "atol", "maxiter")
        _require_fields(cg_value, cg_fields, "linear_solver.cg")
        _reject_extra_fields(cg_value, cg_fields, "linear_solver.cg")
        cg_config = CGConfig(
            rtol=require_finite(
                cg_value["rtol"],
                "linear_solver.cg.rtol",
            ),
            atol=require_finite(
                cg_value["atol"],
                "linear_solver.cg.atol",
            ),
            maxiter=require_integer(
                cg_value["maxiter"],
                "linear_solver.cg.maxiter",
            ),
        )

    preconditioner_value = config.get("preconditioner")
    if preconditioner_value is not None:
        preconditioner = require_mapping(
            preconditioner_value,
            "linear_solver.preconditioner",
        )
        preconditioner_fields = (
            "name",
            "block_shift",
            "adaptive_shift",
            "adaptive_initial_shift",
            "adaptive_shift_growth",
            "adaptive_shift_max_attempts",
        )
        _require_fields(
            preconditioner,
            preconditioner_fields,
            "linear_solver.preconditioner",
        )
        _reject_extra_fields(
            preconditioner,
            preconditioner_fields,
            "linear_solver.preconditioner",
        )
        if str(preconditioner["name"]) != "block_jacobi":
            raise ValueError(
                "linear_solver.preconditioner.name must be 'block_jacobi'"
            )
        preconditioner_config = BlockJacobiConfig(
            block_shift=require_finite(
                preconditioner["block_shift"],
                "linear_solver.preconditioner.block_shift",
            ),
            adaptive_shift=preconditioner["adaptive_shift"],
            adaptive_initial_shift=require_finite(
                preconditioner["adaptive_initial_shift"],
                "linear_solver.preconditioner.adaptive_initial_shift",
            ),
            adaptive_shift_growth=require_finite(
                preconditioner["adaptive_shift_growth"],
                "linear_solver.preconditioner.adaptive_shift_growth",
            ),
            adaptive_shift_max_attempts=require_integer(
                preconditioner["adaptive_shift_max_attempts"],
                "linear_solver.preconditioner.adaptive_shift_max_attempts",
            ),
        )

    return ReducedLinearSolverConfig(
        name=name,
        cg=cg_config,
        preconditioner=preconditioner_config,
    )


def _resolve_output_paths(
    value: Mapping[str, Any],
    config_directory: Path,
) -> tuple[Path, Path, Path]:
    output = require_mapping(value, "output")
    _require_fields(output, ("directory",), "output")
    _reject_extra_fields(
        output,
        ("directory", "solution_file", "summary_file"),
        "output",
    )
    solution_name = str(output.get("solution_file", "solution.npz"))
    summary_name = str(output.get("summary_file", "summary.json"))
    if solution_name != "solution.npz" or summary_name != "summary.json":
        raise ValueError(
            "output.solution_file and output.summary_file must be "
            "solution.npz and summary.json"
        )
    output_directory = resolve_from_config(
        config_directory,
        output["directory"],
        "output.directory",
    )
    return (
        output_directory,
        output_directory / solution_name,
        output_directory / summary_name,
    )


def _config_metadata(value: object) -> dict[str, Any]:
    result = to_jsonable(value)
    if not isinstance(result, dict):
        raise TypeError("configuration metadata must serialize to an object")
    return result


def _step_convergence_reason(step: Any) -> str:
    if step.status != "converged":
        return ""
    if not step.records:
        return "gradient"
    return step.records[-1].convergence_reason or "unrecorded"


def _print_gauss_newton_records(
    *,
    step_index: int,
    t_new: float,
    records: Sequence[Any],
    flush: bool,
) -> None:
    """Print one step's Gauss-Newton records in the established text format."""

    print(f"[Step {step_index}] t_new = {t_new:.6f}", flush=flush)
    for record in records:
        sparse_cholesky_timing = ""
        if record.linear_solver == "sparse_cholesky":
            sparse_cholesky_timing = (
                f" [analysis={record.linear_analysis_seconds:6.4f}s, "
                f"factor={record.linear_factorization_seconds:6.4f}s, "
                f"substitute={record.linear_substitution_seconds:6.4f}s, "
                f"validate={record.linear_validation_seconds:6.4f}s, "
                f"symbolic_reused={record.linear_symbolic_reused}]"
            )
        residual_change_text = (
            f"{'N/A':>11}"
            if record.residual_change_rel == np.finfo(np.float64).max
            else f"{record.residual_change_rel:11.4e}"
        )
        print(
            f"  Gauss-Newton {record.iteration:2d} | "
            f"grad_abs = {record.gradient_abs:11.4e} | "
            f"grad_rel = {record.gradient_rel:11.4e} | "
            f"inc_abs = {record.increment_abs:11.4e} | "
            f"inc_rel = {record.increment_rel:11.4e} | "
            f"res_abs = {record.residual_abs:11.4e} | "
            f"res_change_rel = {residual_change_text} | "
            f"linear: {record.linear_solver} "
            f"(info={record.linear_info}, "
            f"iter={record.linear_iterations:2d}) | "
            f"rg_phase = "
            f"{record.residual_gradient_phase_seconds:6.4f}s | "
            f"normal_phase = {record.normal_matrix_phase_seconds:6.4f}s | "
            f"solve_time = {record.linear_solve_seconds:6.4f}s"
            f"{sparse_cholesky_timing}",
            flush=flush,
        )


def _flatten_gauss_newton_history(
    step_results: Sequence[Any],
) -> dict[str, np.ndarray]:
    step_status: list[int] = []
    step_convergence_reason: list[str] = []
    gauss_newton_iterations: list[int] = []
    iteration_offsets = [0]
    iteration_step: list[int] = []
    iteration: list[int] = []
    residual_abs: list[float] = []
    residual_rel: list[float] = []
    residual_change_rel: list[float] = []
    gradient_abs: list[float] = []
    gradient_rel: list[float] = []
    increment_abs: list[float] = []
    increment_rel: list[float] = []
    linear_solver: list[str] = []
    linear_info: list[int] = []
    linear_iterations: list[int] = []
    linear_residual_abs: list[float] = []
    linear_residual_rel: list[float] = []
    hessian_symmetry_error: list[float] = []
    finite_entries: list[bool] = []
    positive_curvature: list[int] = []
    convergence_reason: list[str] = []
    breakdown_reason: list[str] = []
    preconditioner: list[str] = []
    preconditioner_setup_seconds: list[float] = []
    preconditioner_shifted_blocks: list[int] = []
    preconditioner_max_shift: list[float] = []
    residual_gradient_phase_seconds: list[float] = []
    normal_matrix_phase_seconds: list[float] = []
    terminal_matrix_materialized: list[bool] = []
    assemble_seconds: list[float] = []
    linear_solve_seconds: list[float] = []
    linear_analysis_seconds: list[float] = []
    linear_factorization_seconds: list[float] = []
    linear_substitution_seconds: list[float] = []
    linear_validation_seconds: list[float] = []
    linear_symbolic_reused: list[bool] = []
    hessian_symmetry_check_seconds: list[float] = []

    for step_index, step in enumerate(step_results, start=1):
        step_status.append(1 if step.status == "converged" else 0)
        step_convergence_reason.append(_step_convergence_reason(step))
        gauss_newton_iterations.append(len(step.records))
        for record in step.records:
            iteration_step.append(step_index)
            iteration.append(record.iteration)
            residual_abs.append(record.residual_abs)
            residual_rel.append(record.residual_rel)
            residual_change_rel.append(record.residual_change_rel)
            gradient_abs.append(record.gradient_abs)
            gradient_rel.append(record.gradient_rel)
            increment_abs.append(record.increment_abs)
            increment_rel.append(record.increment_rel)
            linear_solver.append(record.linear_solver)
            linear_info.append(record.linear_info)
            linear_iterations.append(record.linear_iterations)
            linear_residual_abs.append(record.linear_residual_abs)
            linear_residual_rel.append(record.linear_residual_rel)
            hessian_symmetry_error.append(record.hessian_symmetry_error)
            finite_entries.append(record.finite_entries)
            positive_curvature.append(
                -1
                if record.positive_curvature is None
                else int(record.positive_curvature)
            )
            convergence_reason.append(
                ""
                if record.convergence_reason is None
                else record.convergence_reason
            )
            breakdown_reason.append(
                "" if record.breakdown_reason is None else record.breakdown_reason
            )
            preconditioner.append(
                "" if record.preconditioner is None else record.preconditioner
            )
            preconditioner_setup_seconds.append(
                record.preconditioner_setup_seconds
            )
            preconditioner_shifted_blocks.append(
                record.preconditioner_shifted_blocks
            )
            preconditioner_max_shift.append(
                0.0
                if record.preconditioner_max_shift is None
                else record.preconditioner_max_shift
            )
            residual_gradient_phase_seconds.append(
                record.residual_gradient_phase_seconds
            )
            normal_matrix_phase_seconds.append(
                record.normal_matrix_phase_seconds
            )
            terminal_matrix_materialized.append(
                record.terminal_matrix_materialized
            )
            assemble_seconds.append(record.assemble_seconds)
            linear_solve_seconds.append(record.linear_solve_seconds)
            linear_analysis_seconds.append(record.linear_analysis_seconds)
            linear_factorization_seconds.append(
                record.linear_factorization_seconds
            )
            linear_substitution_seconds.append(
                record.linear_substitution_seconds
            )
            linear_validation_seconds.append(
                record.linear_validation_seconds
            )
            linear_symbolic_reused.append(record.linear_symbolic_reused)
            hessian_symmetry_check_seconds.append(
                record.hessian_symmetry_check_seconds
            )
        iteration_offsets.append(len(iteration))

    return {
        "step_status": np.asarray(step_status, dtype=np.int8),
        "step_convergence_reason": np.asarray(
            step_convergence_reason,
            dtype="U32",
        ),
        "gauss_newton_iterations": np.asarray(
            gauss_newton_iterations,
            dtype=np.int32,
        ),
        "iteration_offsets": np.asarray(iteration_offsets, dtype=np.int64),
        "iteration_step": np.asarray(iteration_step, dtype=np.int32),
        "iteration": np.asarray(iteration, dtype=np.int32),
        "residual_abs": np.asarray(residual_abs, dtype=np.float64),
        "residual_rel": np.asarray(residual_rel, dtype=np.float64),
        "residual_change_rel": np.asarray(
            residual_change_rel,
            dtype=np.float64,
        ),
        "gradient_abs": np.asarray(gradient_abs, dtype=np.float64),
        "gradient_rel": np.asarray(gradient_rel, dtype=np.float64),
        "increment_abs": np.asarray(increment_abs, dtype=np.float64),
        "increment_rel": np.asarray(increment_rel, dtype=np.float64),
        "linear_solver": np.asarray(linear_solver, dtype="U32"),
        "linear_info": np.asarray(linear_info, dtype=np.int32),
        "linear_iterations": np.asarray(
            linear_iterations,
            dtype=np.int32,
        ),
        "linear_residual_abs": np.asarray(
            linear_residual_abs,
            dtype=np.float64,
        ),
        "linear_residual_rel": np.asarray(
            linear_residual_rel,
            dtype=np.float64,
        ),
        "hessian_symmetry_error": np.asarray(
            hessian_symmetry_error,
            dtype=np.float64,
        ),
        "finite_entries": np.asarray(finite_entries, dtype=np.bool_),
        "positive_curvature": np.asarray(
            positive_curvature,
            dtype=np.int8,
        ),
        "convergence_reason": np.asarray(convergence_reason, dtype="U32"),
        "breakdown_reason": np.asarray(breakdown_reason, dtype="U1024"),
        "preconditioner": np.asarray(preconditioner, dtype="U32"),
        "preconditioner_setup_seconds": np.asarray(
            preconditioner_setup_seconds,
            dtype=np.float64,
        ),
        "preconditioner_shifted_blocks": np.asarray(
            preconditioner_shifted_blocks,
            dtype=np.int32,
        ),
        "preconditioner_max_shift": np.asarray(
            preconditioner_max_shift,
            dtype=np.float64,
        ),
        "residual_gradient_phase_seconds": np.asarray(
            residual_gradient_phase_seconds,
            dtype=np.float64,
        ),
        "normal_matrix_phase_seconds": np.asarray(
            normal_matrix_phase_seconds,
            dtype=np.float64,
        ),
        "terminal_matrix_materialized": np.asarray(
            terminal_matrix_materialized,
            dtype=np.bool_,
        ),
        "assemble_seconds": np.asarray(
            assemble_seconds,
            dtype=np.float64,
        ),
        "linear_solve_seconds": np.asarray(
            linear_solve_seconds,
            dtype=np.float64,
        ),
        "linear_analysis_seconds": np.asarray(
            linear_analysis_seconds,
            dtype=np.float64,
        ),
        "linear_factorization_seconds": np.asarray(
            linear_factorization_seconds,
            dtype=np.float64,
        ),
        "linear_substitution_seconds": np.asarray(
            linear_substitution_seconds,
            dtype=np.float64,
        ),
        "linear_validation_seconds": np.asarray(
            linear_validation_seconds,
            dtype=np.float64,
        ),
        "linear_symbolic_reused": np.asarray(
            linear_symbolic_reused,
            dtype=np.bool_,
        ),
        "hessian_symmetry_check_seconds": np.asarray(
            hessian_symmetry_check_seconds,
            dtype=np.float64,
        ),
    }


def run_from_config(config_path: str | Path) -> int:
    # 1. Load and validate one self-contained configuration document.
    source = Path(config_path).expanduser().resolve()
    if source.suffix.lower() != ".json":
        raise ValueError(
            "the positional configuration path must name a .json file"
        )
    payload = source.read_bytes()
    document = require_mapping(
        json.loads(payload),
        "the top-level DD-ROM configuration",
    )
    reject_config_indirection(document, document_label="DD-ROM JSON")
    _validate_required_sections(document)
    config_directory = source.parent
    config_sha256 = hashlib.sha256(payload).hexdigest()

    case = require_mapping(document["case"], "case")
    case_id = str(case["id"])
    if not case_id:
        raise ValueError("case.id must be nonempty")

    # 2. Construct the shared grid, boundary, decomposition, and configs.
    domain = require_mapping(document["domain"], "domain")
    grid_value = require_mapping(document["grid"], "grid")
    grid = CellCenteredGrid(
        x_min=require_finite(domain["x_min"], "domain.x_min"),
        x_max=require_finite(domain["x_max"], "domain.x_max"),
        y_min=require_finite(domain["y_min"], "domain.y_min"),
        y_max=require_finite(domain["y_max"], "domain.y_max"),
        Nx=require_integer(grid_value["Nx"], "grid.Nx"),
        Ny=require_integer(grid_value["Ny"], "grid.Ny"),
    )
    boundary_value = require_mapping(document["boundary"], "boundary")
    boundary_config = BoundaryConfig(
        west=str(boundary_value["west"]),
        east=str(boundary_value["east"]),
        south=str(boundary_value["south"]),
        north=str(boundary_value["north"]),
    )
    boundary = BoundarySpec.from_config(boundary_config)
    decomposition = require_mapping(document["decomposition"], "decomposition")
    subdomain_layout = SubdomainLayout(
        grid=grid,
        nsub_x=require_integer(
            decomposition["nsub_x"],
            "decomposition.nsub_x",
        ),
        nsub_y=require_integer(
            decomposition["nsub_y"],
            "decomposition.nsub_y",
        ),
    )
    state_layout = StateLayout(Nx=grid.Nx, Ny=grid.Ny)

    physics_value = require_mapping(document["physics"], "physics")
    physics = PhysicsConfig(
        nu=require_finite(physics_value["nu"], "physics.nu")
    )
    numerics = NumericsConfig(
        epsilon_up=require_finite(
            physics_value["epsilon_up"],
            "physics.epsilon_up",
        )
    )
    time_value = require_mapping(document["time"], "time")
    _reject_extra_fields(
        time_value,
        ("t0", "T", "dt", "include_t0"),
        "time",
    )
    time_config = TimeConfig(
        t0=require_finite(time_value["t0"], "time.t0"),
        T=require_finite(time_value["T"], "time.T"),
        dt=require_finite(time_value["dt"], "time.dt"),
        include_t0=time_value.get("include_t0", True),
    )
    if not time_config.include_t0:
        raise ValueError("DD-ROM output must include the t=0 initial snapshot")

    manifold_config = _parse_manifold_config(
        require_mapping(document["manifold"], "manifold")
    )
    manifold_kind = manifold_config["kind"]
    configured_u_artifact: str | None = None
    configured_v_artifact: str | None = None
    resolved_u_artifact: Path | None = None
    resolved_v_artifact: Path | None = None
    resolved_manifold_config: dict[str, object] | None = None
    if manifold_kind != "identity":
        configured_u_artifact = manifold_config["u_artifact"]
        configured_v_artifact = manifold_config["v_artifact"]
        resolved_u_artifact = resolve_from_config(
            config_directory,
            configured_u_artifact,
            "manifold.u_artifact",
        )
        resolved_v_artifact = resolve_from_config(
            config_directory,
            configured_v_artifact,
            "manifold.v_artifact",
        )
        resolved_manifold_config = {
            "kind": manifold_kind,
            "u_artifact": resolved_u_artifact,
            "v_artifact": resolved_v_artifact,
        }
    gauss_newton_config = _build_gauss_newton_config(
        require_mapping(document["gauss_newton"], "gauss_newton")
    )
    linear_solver_config = _build_reduced_linear_solver_config(
        require_mapping(document["linear_solver"], "linear_solver")
    )
    output_directory, solution_path, summary_path = _resolve_output_paths(
        require_mapping(document["output"], "output"),
        config_directory,
    )

    logging_value = require_mapping(document["logging"], "logging")
    _reject_extra_fields(
        logging_value,
        ("gauss_newton_records", "flush"),
        "logging",
    )
    records_logging = logging_value.get("gauss_newton_records", True)
    flush_logging = logging_value.get("flush", True)
    if type(records_logging) is not bool or type(flush_logging) is not bool:
        raise TypeError("logging fields must be bool")

    # 3. Build the prescribed canonical initial state.
    (
        initial_state_canonical,
        parameters,
        initial_condition_record,
        parameter_seed,
    ) = build_initial_state(
        require_mapping(document["initial_condition"], "initial_condition"),
        case_id=case_id,
        config_directory=config_directory,
        grid=grid,
        state_layout=state_layout,
        subdomain_layout=subdomain_layout,
        t0=time_config.t0,
        nu=physics.nu,
    )

    # 4. Construct the approved DD-FOM baseline and prescribed DD state.
    baseline_model = BurgersDDFOMModel(
        grid=grid,
        decomposition=subdomain_layout,
        boundary=boundary,
        nu=physics.nu,
        epsilon_up=numerics.epsilon_up,
    )
    x_old_dd = baseline_model.from_fom_state(initial_state_canonical)

    # 5. Construct the configured manifolds and the DD-ROM model directly.
    if manifold_kind == "identity":
        u_manifold = IdentityManifold(subdomain_layout.N_local)
        v_manifold = IdentityManifold(subdomain_layout.N_local)
        loader_provenance: dict[str, object] = {
            "kind": "identity",
            "u": {
                "path": None,
                "sha256": None,
                "input_size": u_manifold.input_size,
                "latent_size": u_manifold.latent_size,
                "field": "u",
            },
            "v": {
                "path": None,
                "sha256": None,
                "input_size": v_manifold.input_size,
                "latent_size": v_manifold.latent_size,
                "field": "v",
            },
        }
    else:
        assert resolved_manifold_config is not None
        u_manifold, v_manifold, loader_provenance = load_manifold_pair(
            resolved_manifold_config,
            grid,
            subdomain_layout,
        )
    model = BurgersDDROMModel(
        baseline_model=baseline_model,
        u_manifold=u_manifold,
        v_manifold=v_manifold,
        prepare_lower_csc=(
            linear_solver_config.name == "sparse_cholesky"
        ),
    )

    sparse_cholesky_solver = None
    if linear_solver_config.name == "sparse_cholesky":
        sparse_cholesky_solver = SparseCholeskySolver(
            size=model.reduced_layout.size,
            normal_pattern_sha256=(
                model.normal_assembly_plan.pattern_hash()
            ),
        )

    # 6. Perform the simulation's sole global encoding.
    initial_reduced_state = np.asarray(
        model.encode_global(x_old_dd),
        dtype=np.float64,
    ).copy()
    current_reduced_state = initial_reduced_state.copy()
    encoder_invocations = 1

    # 7. Build at most one immutable block partition before time integration.
    block_jacobi_plan = None
    uses_block_jacobi = (
        linear_solver_config.name == "cg"
        and isinstance(
            linear_solver_config.preconditioner,
            BlockJacobiConfig,
        )
    )
    if uses_block_jacobi:
        block_jacobi_plan = build_block_jacobi_plan(model.reduced_layout)

    # 8. Construct requested times and run the explicit step lifecycle.
    times = time_config.times
    stored_times: list[float] = [float(times[0])]
    stored_reduced_states: list[np.ndarray] = [
        initial_reduced_state.copy()
    ]
    stored_states_canonical: list[np.ndarray] = [
        np.asarray(initial_state_canonical, dtype=np.float64).copy()
    ]
    step_results: list[Any] = []
    step_wall_seconds: list[float] = []
    failed_step: int | None = None
    failure_reason: str | None = None
    initial_decoded_state: npt.NDArray[np.float64] | None = None
    initial_u_full_jacobians: tuple[object, ...] | None = None
    initial_v_full_jacobians: tuple[object, ...] | None = None
    run_start = perf_counter()
    for step_index in range(1, times.size):
        step_start = perf_counter()
        dt = float(times[step_index] - times[step_index - 1])
        result, terminal_decoded_state, terminal_cache = (
            solve_gauss_newton_time_step(
                model=model,
                z_initial=current_reduced_state,
                x_old=x_old_dd,
                t_new=float(times[step_index]),
                dt=dt,
                gauss_newton_config=gauss_newton_config,
                linear_solver_config=linear_solver_config,
                block_jacobi_plan=block_jacobi_plan,
                sparse_cholesky_solver=sparse_cholesky_solver,
                initial_decoded_state=initial_decoded_state,
                initial_u_full_jacobians=initial_u_full_jacobians,
                initial_v_full_jacobians=initial_v_full_jacobians,
            )
        )
        current_reduced_state = np.asarray(
            result.state,
            dtype=np.float64,
        ).copy()
        if result.status == "failed":
            current_state_dd = model.decode_global(current_reduced_state)
        else:
            current_state_dd = cast(
                npt.NDArray[np.float64],
                terminal_decoded_state,
            )
            resolved_terminal_cache = cast(
                DDROMLinearizationCache,
                terminal_cache,
            )
        current_state_canonical = model.to_fom_state(current_state_dd)

        stored_times.append(float(times[step_index]))
        stored_reduced_states.append(current_reduced_state.copy())
        stored_states_canonical.append(
            np.asarray(current_state_canonical, dtype=np.float64).copy()
        )
        step_results.append(result)
        step_wall_seconds.append(perf_counter() - step_start)

        if records_logging:
            _print_gauss_newton_records(
                step_index=step_index,
                t_new=float(times[step_index]),
                records=result.records,
                flush=flush_logging,
            )
        if result.status == "failed":
            failed_step = step_index
            failure_reason = result.failure_reason
            break

        x_old_dd = current_state_dd
        initial_decoded_state = current_state_dd
        initial_u_full_jacobians = (
            resolved_terminal_cache.u_full_jacobians
        )
        initial_v_full_jacobians = (
            resolved_terminal_cache.v_full_jacobians
        )
    run_wall_seconds = perf_counter() - run_start
    status = "failed" if failed_step is not None else "completed"

    # 9. Flatten history and construct all persistent trajectory metadata.
    history = _flatten_gauss_newton_history(step_results)
    actual_times = np.asarray(stored_times, dtype=np.float64)
    states_canonical = np.vstack(stored_states_canonical)
    reduced_states = np.vstack(stored_reduced_states)
    initial_condition_arrays = parameter_arrays(parameters)

    baseline_canonical = baseline_model.to_canonical_dict()
    model_canonical = model.to_canonical_dict()
    u_model_metadata = require_mapping(
        model_canonical["u_manifold"],
        "model.u_manifold metadata",
    )
    v_model_metadata = require_mapping(
        model_canonical["v_manifold"],
        "model.v_manifold metadata",
    )
    if manifold_kind == "identity":
        u_manifold_metadata = dict(
            require_mapping(
                u_model_metadata["mapping"],
                "identity u manifold metadata",
            )
        )
        v_manifold_metadata = dict(
            require_mapping(
                v_model_metadata["mapping"],
                "identity v manifold metadata",
            )
        )
    else:
        u_manifold_metadata = {
            "kind": manifold_kind,
            "type": str(u_model_metadata["type"]),
            "input_size": int(u_model_metadata["input_size"]),
            "latent_size": int(u_model_metadata["latent_size"]),
        }
        v_manifold_metadata = {
            "kind": manifold_kind,
            "type": str(v_model_metadata["type"]),
            "input_size": int(v_model_metadata["input_size"]),
            "latent_size": int(v_model_metadata["latent_size"]),
        }

    u_loader_provenance = require_mapping(
        loader_provenance["u"],
        "u artifact loader provenance",
    )
    v_loader_provenance = require_mapping(
        loader_provenance["v"],
        "v artifact loader provenance",
    )
    artifact_schema_version = (
        None if manifold_kind == "identity" else ARTIFACT_SCHEMA_VERSION
    )
    u_artifact_sha256 = (
        None
        if u_loader_provenance["sha256"] is None
        else str(u_loader_provenance["sha256"])
    )
    v_artifact_sha256 = (
        None
        if v_loader_provenance["sha256"] is None
        else str(v_loader_provenance["sha256"])
    )
    u_artifact_provenance = {
        "configured_path": configured_u_artifact,
        "resolved_path": (
            None
            if u_loader_provenance["path"] is None
            else str(u_loader_provenance["path"])
        ),
        "schema_version": artifact_schema_version,
        "sha256": u_artifact_sha256,
        "field": str(u_loader_provenance["field"]),
        "input_size": int(u_loader_provenance["input_size"]),
        "latent_size": int(u_loader_provenance["latent_size"]),
    }
    v_artifact_provenance = {
        "configured_path": configured_v_artifact,
        "resolved_path": (
            None
            if v_loader_provenance["path"] is None
            else str(v_loader_provenance["path"])
        ),
        "schema_version": artifact_schema_version,
        "sha256": v_artifact_sha256,
        "field": str(v_loader_provenance["field"]),
        "input_size": int(v_loader_provenance["input_size"]),
        "latent_size": int(v_loader_provenance["latent_size"]),
    }
    manifold_provenance_sha256 = stable_json_hash(
        {
            "kind": manifold_kind,
            "u": {
                "schema_version": u_artifact_provenance["schema_version"],
                "sha256": u_artifact_provenance["sha256"],
                "field": u_artifact_provenance["field"],
                "input_size": u_artifact_provenance["input_size"],
                "latent_size": u_artifact_provenance["latent_size"],
            },
            "v": {
                "schema_version": v_artifact_provenance["schema_version"],
                "sha256": v_artifact_provenance["sha256"],
                "field": v_artifact_provenance["field"],
                "input_size": v_artifact_provenance["input_size"],
                "latent_size": v_artifact_provenance["latent_size"],
            },
        }
    )
    manifold_provenance = {
        "kind": manifold_kind,
        "sha256": manifold_provenance_sha256,
        "u": u_artifact_provenance,
        "v": v_artifact_provenance,
    }
    dd_state_layout_sha256 = stable_json_hash(
        model.state_layout.to_canonical_dict()
    )
    reduced_layout_sha256 = str(model_canonical["reduced_layout_sha256"])
    coupling_plan_sha256 = str(
        baseline_canonical["coupling_plan_sha256"]
    )
    normal_block_pattern_sha256 = model.normal_assembly_plan.pattern_hash()
    model_metadata_sha256 = model.metadata_hash()
    normal_matrix_format = _MATRIX_FORMAT_BY_SOLVER[
        linear_solver_config.name
    ]

    # 10. Write solution.npz directly.
    solution_arrays: dict[str, npt.ArrayLike] = {
        "times": actual_times,
        "requested_times": times,
        "states": states_canonical,
        "initial_state": np.asarray(
            initial_state_canonical,
            dtype=np.float64,
        ),
        "reduced_states": reduced_states,
        "initial_reduced_state": initial_reduced_state,
        "status": np.asarray(status),
        "failed_step": np.asarray(
            -1 if failed_step is None else failed_step,
            dtype=np.int64,
        ),
        "failure_reason": np.asarray(
            "" if failure_reason is None else failure_reason
        ),
        "case_id": np.asarray(case_id),
        "config_sha256": np.asarray(config_sha256),
        "parameter_seed": np.asarray(
            -1 if parameter_seed is None else parameter_seed,
            dtype=np.int64,
        ),
        "step_wall_seconds": np.asarray(
            step_wall_seconds,
            dtype=np.float64,
        ),
        "run_wall_seconds": np.asarray(
            run_wall_seconds,
            dtype=np.float64,
        ),
        "model_name": np.asarray("BurgersDDROMModel"),
        "manifold_kind": np.asarray(manifold_kind),
        "manifold_provenance_sha256": np.asarray(
            manifold_provenance_sha256
        ),
        "u_artifact_sha256": np.asarray(
            "" if u_artifact_sha256 is None else u_artifact_sha256
        ),
        "v_artifact_sha256": np.asarray(
            "" if v_artifact_sha256 is None else v_artifact_sha256
        ),
        "u_artifact_schema_version": np.asarray(
            "" if artifact_schema_version is None else artifact_schema_version
        ),
        "v_artifact_schema_version": np.asarray(
            "" if artifact_schema_version is None else artifact_schema_version
        ),
        "encoder_policy": np.asarray(ENCODER_POLICY),
        "encoder_invocations": np.asarray(
            encoder_invocations,
            dtype=np.int64,
        ),
        "u_manifold_input_size": np.asarray(
            u_manifold.input_size,
            dtype=np.int64,
        ),
        "u_manifold_latent_size": np.asarray(
            u_manifold.latent_size,
            dtype=np.int64,
        ),
        "v_manifold_input_size": np.asarray(
            v_manifold.input_size,
            dtype=np.int64,
        ),
        "v_manifold_latent_size": np.asarray(
            v_manifold.latent_size,
            dtype=np.int64,
        ),
        "u_manifold_metadata_sha256": np.asarray(
            stable_json_hash(u_manifold_metadata)
        ),
        "v_manifold_metadata_sha256": np.asarray(
            stable_json_hash(v_manifold_metadata)
        ),
        "solver_state_ordering": np.asarray(SOLVER_STATE_ORDERING),
        "reduced_state_ordering": np.asarray(REDUCED_STATE_ORDERING),
        "output_state_ordering": np.asarray(OUTPUT_STATE_ORDERING),
        "dd_state_layout_sha256": np.asarray(dd_state_layout_sha256),
        "reduced_layout_sha256": np.asarray(reduced_layout_sha256),
        "coupling_plan_sha256": np.asarray(coupling_plan_sha256),
        "normal_block_pattern_sha256": np.asarray(
            normal_block_pattern_sha256
        ),
        "model_metadata_sha256": np.asarray(model_metadata_sha256),
        "normal_matrix_format": np.asarray(normal_matrix_format),
        **history,
        **initial_condition_arrays,
    }
    write_npz_atomic(solution_path, solution_arrays)

    # 11. Construct and write summary.json directly after the NPZ.
    records = [record for step in step_results for record in step.records]
    step_convergence_reasons = [
        str(reason)
        for reason in history["step_convergence_reason"].tolist()
        if reason
    ]
    gauss_newton_metadata = _config_metadata(gauss_newton_config)
    linear_solver_metadata = _config_metadata(linear_solver_config)
    configured_preconditioner_metadata = (
        None
        if linear_solver_config.preconditioner is None
        else {
            "name": "block_jacobi",
            **_config_metadata(linear_solver_config.preconditioner),
        }
    )
    if configured_preconditioner_metadata is not None:
        linear_solver_metadata["preconditioner"] = (
            configured_preconditioner_metadata
        )
    preconditioner_metadata = (
        configured_preconditioner_metadata
        if uses_block_jacobi
        else None
    )
    plan_metadata = (
        None
        if block_jacobi_plan is None
        else block_jacobi_plan.to_canonical_dict()
    )
    total_assemble_seconds = float(
        sum(record.assemble_seconds for record in records)
    )
    total_residual_gradient_phase_seconds = float(
        sum(record.residual_gradient_phase_seconds for record in records)
    )
    total_normal_matrix_phase_seconds = float(
        sum(record.normal_matrix_phase_seconds for record in records)
    )
    total_linear_solve_seconds = float(
        sum(record.linear_solve_seconds for record in records)
    )
    total_linear_analysis_seconds = float(
        sum(record.linear_analysis_seconds for record in records)
    )
    total_linear_factorization_seconds = float(
        sum(record.linear_factorization_seconds for record in records)
    )
    total_linear_substitution_seconds = float(
        sum(record.linear_substitution_seconds for record in records)
    )
    total_linear_validation_seconds = float(
        sum(record.linear_validation_seconds for record in records)
    )
    total_hessian_symmetry_check_seconds = float(
        sum(record.hessian_symmetry_check_seconds for record in records)
    )
    total_preconditioner_setup_seconds = float(
        sum(record.preconditioner_setup_seconds for record in records)
    )
    summary = {
        "status": status,
        "config": {
            "path": source.as_posix(),
            "sha256": config_sha256,
            "document": document,
        },
        "case": {
            "id": case_id,
            "description": str(case.get("description", "")),
        },
        "grid": {
            **grid.to_canonical_dict(),
            "dx": grid.dx,
            "dy": grid.dy,
            "state_size": state_layout.state_size,
            "state_ordering": "component-major_[u;v]",
            "scalar_ordering": "x-fast_C-order",
        },
        "decomposition": subdomain_layout.to_canonical_dict(),
        "boundary": {
            "west": boundary_config.for_side("west"),
            "east": boundary_config.for_side("east"),
            "south": boundary_config.for_side("south"),
            "north": boundary_config.for_side("north"),
        },
        "physics": {
            "nu": model.baseline_model.nu,
            "epsilon_up": model.baseline_model.epsilon_up,
        },
        "initial_condition": initial_condition_record,
        "time": {
            **time_config.to_canonical_dict(),
            "requested_steps": time_config.num_increments,
            "attempted_steps": len(step_results),
            "stored_snapshots": int(actual_times.size),
        },
        "manifold": {
            "kind": manifold_kind,
            "provenance": manifold_provenance,
            "fieldwise": ["u", "v"],
            "shared_across_subdomains": True,
            "encoder_policy": ENCODER_POLICY,
            "encoder_invocations": encoder_invocations,
            "u": u_manifold_metadata,
            "v": v_manifold_metadata,
        },
        "solver": {
            "nonlinear_method": "full_step_stationary_gauss_newton",
            "stationary_condition": "||A^T R||_2",
            "gauss_newton": gauss_newton_metadata,
            "linear_solver": linear_solver_metadata,
            "preconditioner": preconditioner_metadata,
            "block_jacobi_plan": plan_metadata,
            "sparse_cholesky": (
                None
                if sparse_cholesky_solver is None
                else {
                    "backend": "cholmod",
                    "ordering": "amd",
                    "mode": "supernodal",
                    "stored_triangle": "lower",
                    "size": model.reduced_layout.size,
                    "normal_pattern_sha256": normal_block_pattern_sha256,
                    "lower_nnz": model.normal_assembly_plan.lower_csc_nnz,
                    "estimated_csc_input_bytes": (
                        model.normal_assembly_plan.lower_csc_nnz * 12
                        + (model.reduced_layout.size + 1) * 4
                    ),
                    "analysis_count": sparse_cholesky_solver.analysis_count,
                    "factorization_count": (
                        sparse_cholesky_solver.factorization_count
                    ),
                    "solve_count": sparse_cholesky_solver.solve_count,
                }
            ),
            "update": "H*delta_z=-g; z_new=z+delta_z",
            "convergence": (
                "gradient_absolute_or_initial_relative_or_"
                "residual_relative_change"
            ),
            "residual_change_condition": (
                "|r_k-r_(k-1)|/r_(k-1)"
            ),
            "residual_change_unavailable": "float64_max",
            "residual_role": (
                "diagnostic_and_relative_change_convergence"
            ),
            "increment_role": (
                "diagnostic_and_machine_stagnation_only"
            ),
        },
        "model": {
            "name": "BurgersDDROMModel",
            "solver_state_ordering": SOLVER_STATE_ORDERING,
            "reduced_state_ordering": REDUCED_STATE_ORDERING,
            "output_state_ordering": OUTPUT_STATE_ORDERING,
            "canonical": model_canonical,
            "metadata_sha256": model_metadata_sha256,
        },
        "assembly": {
            "policy": "demand_driven_two_phase",
            "local_reduced_jacobian": "transient_A_st",
            "global_reduced_jacobian": "not_materialized",
            "gradient_assembly": (
                "physical_adjoint_then_decoder_transpose"
            ),
            "normal_equation_assembly": (
                "cached_J_direct_local_H_scatter"
            ),
            "normal_matrix_storage": normal_matrix_format,
            "cross_state_mapping": "full_source_decode_flat_target_gather",
            "local_jacobian_data": "fixed_5_3_3_5",
            "fixed_jacobian_cache": "packed_per_target",
            "parallelism": "none",
        },
        "counts": {
            "attempted_steps": len(step_results),
            "converged_steps": int(
                sum(step.status == "converged" for step in step_results)
            ),
            "failed_steps": int(
                sum(step.status == "failed" for step in step_results)
            ),
            "gradient_converged_steps": step_convergence_reasons.count(
                "gradient"
            ),
            "residual_change_converged_steps": (
                step_convergence_reasons.count("residual_change")
            ),
            "total_gauss_newton_iterations": len(records),
            "max_gauss_newton_iterations_per_step": max(
                (len(step.records) for step in step_results),
                default=0,
            ),
            "total_linear_iterations": int(
                sum(record.linear_iterations for record in records)
            ),
            "total_block_jacobi_setups": int(
                sum(
                    record.preconditioner == "block_jacobi"
                    for record in records
                )
            ),
            "total_sparse_cholesky_analyses": (
                0
                if sparse_cholesky_solver is None
                else sparse_cholesky_solver.analysis_count
            ),
            "total_sparse_cholesky_factorizations": (
                0
                if sparse_cholesky_solver is None
                else sparse_cholesky_solver.factorization_count
            ),
            "total_sparse_cholesky_solves": (
                0
                if sparse_cholesky_solver is None
                else sparse_cholesky_solver.solve_count
            ),
            "total_sparse_cholesky_symbolic_reuses": int(
                sum(record.linear_symbolic_reused for record in records)
            ),
            "encoder_invocations": encoder_invocations,
        },
        "timing": {
            "assembly_policy": "demand_driven_two_phase",
            "run_wall_seconds": run_wall_seconds,
            "step_wall_seconds": step_wall_seconds,
            "total_residual_gradient_phase_seconds": (
                total_residual_gradient_phase_seconds
            ),
            "total_normal_matrix_phase_seconds": (
                total_normal_matrix_phase_seconds
            ),
            "total_assemble_seconds": total_assemble_seconds,
            "total_linear_solve_seconds": total_linear_solve_seconds,
            "total_linear_analysis_seconds": total_linear_analysis_seconds,
            "total_linear_factorization_seconds": (
                total_linear_factorization_seconds
            ),
            "total_linear_substitution_seconds": (
                total_linear_substitution_seconds
            ),
            "total_linear_validation_seconds": (
                total_linear_validation_seconds
            ),
            "total_hessian_symmetry_check_seconds": (
                total_hessian_symmetry_check_seconds
            ),
            "total_preconditioner_setup_seconds": (
                total_preconditioner_setup_seconds
            ),
        },
        "failure": (
            None
            if failed_step is None
            else {"step": failed_step, "reason": failure_reason}
        ),
        "output": {
            "directory": output_directory.as_posix(),
            "solution": solution_path.name,
            "summary": summary_path.name,
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
    }
    write_json_atomic(summary_path, summary)
    print(
        json.dumps(
            {
                "status": status,
                "case_id": case_id,
                "solution": solution_path.as_posix(),
                "summary": summary_path.as_posix(),
                "attempted_steps": len(step_results),
                "total_gauss_newton_iterations": len(records),
            },
            sort_keys=True,
        ),
        flush=flush_logging,
    )
    return 0 if status == "completed" else 2


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if (
        len(arguments) != 1
        or arguments[0].startswith("-")
        or Path(arguments[0]).suffix.lower() != ".json"
    ):
        print(
            "usage: python run_ddrom.py path/to/config.json",
            file=sys.stderr,
        )
        return 2
    try:
        return run_from_config(arguments[0])
    except Exception as exc:
        print(
            f"run_ddrom.py: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
