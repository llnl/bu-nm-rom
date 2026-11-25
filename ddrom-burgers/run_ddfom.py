#!/usr/bin/env python3
"""Run one DD-assembled full-order 2D Burgers trajectory from JSON."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from typing import Any, Sequence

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
from ddom_burgers.execution_utils import (
    REQUIRED_CONFIG_SECTIONS,
    build_initial_state,
    build_linear_solver_config,
    build_newton_config,
    flatten_newton_history,
    parameter_arrays,
    print_newton_records,
    reject_config_indirection,
    require_finite,
    require_integer,
    require_mapping,
    resolve_from_config,
    write_json_atomic,
    write_npz_atomic,
)
from ddom_burgers.fom.newton import solve_newton_time_step
from ddom_burgers.grid import CellCenteredGrid
from ddom_burgers.indexing import StateLayout, SubdomainLayout
from ddom_burgers.metadata import stable_json_hash

SOLVER_STATE_ORDERING = "subdomain-major_[u_s;v_s]"
OUTPUT_STATE_ORDERING = "component-major_[u_global;v_global]"


def run_from_config(config_path: str | Path) -> int:
    # 1. Config path and self-contained JSON loading.
    source = Path(config_path).expanduser().resolve()
    if source.suffix.lower() != ".json":
        raise ValueError(
            "the positional configuration path must name a .json file"
        )
    payload = source.read_bytes()
    document = require_mapping(
        json.loads(payload),
        "the top-level DD-FOM configuration",
    )
    missing = [
        section
        for section in REQUIRED_CONFIG_SECTIONS
        if section not in document
    ]
    if missing:
        raise ValueError(
            f"DD-FOM configuration is missing required sections: {missing}"
        )
    reject_config_indirection(
        document,
        document_label="DD-FOM JSON",
    )
    config_directory = source.parent
    config_sha256 = hashlib.sha256(payload).hexdigest()
    case = require_mapping(document["case"], "case")
    case_id = str(case["id"])
    if not case_id:
        raise ValueError("case.id must be nonempty")

    # 2. Grid, four-side boundary, decomposition, and layout construction.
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
    decomposition = require_mapping(
        document["decomposition"],
        "decomposition",
    )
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
        nu=require_finite(physics_value["nu"], "physics.nu"),
    )
    numerics = NumericsConfig(
        epsilon_up=require_finite(
            physics_value["epsilon_up"],
            "physics.epsilon_up",
        )
    )
    time_value = require_mapping(document["time"], "time")
    time_config = TimeConfig(
        t0=require_finite(time_value["t0"], "time.t0"),
        T=require_finite(time_value["T"], "time.T"),
        dt=require_finite(time_value["dt"], "time.dt"),
        include_t0=time_value.get("include_t0", True),
    )
    if not time_config.include_t0:
        raise ValueError(
            "DD-FOM output must include the t=0 initial snapshot"
        )

    # 3. Canonical initial-state generation or state-file loading.
    (
        initial_state_canonical,
        parameters,
        initial_condition_record,
        parameter_seed,
    ) = build_initial_state(
        require_mapping(
            document["initial_condition"],
            "initial_condition",
        ),
        case_id=case_id,
        config_directory=config_directory,
        grid=grid,
        state_layout=state_layout,
        subdomain_layout=subdomain_layout,
        t0=time_config.t0,
        nu=physics.nu,
    )

    # 4. DD-FOM construction and explicit canonical-to-DD conversion.
    model = BurgersDDFOMModel(
        grid=grid,
        decomposition=subdomain_layout,
        boundary=boundary,
        nu=physics.nu,
        epsilon_up=numerics.epsilon_up,
    )
    current_state_dd = model.from_fom_state(initial_state_canonical)
    model_canonical = model.to_canonical_dict()
    model_metadata_sha256 = stable_json_hash(model_canonical)
    dd_state_layout_sha256 = stable_json_hash(
        model.state_layout.to_canonical_dict()
    )
    coupling_plan_sha256 = str(
        model_canonical["coupling_plan_sha256"]
    )
    global_csr_pattern_sha256 = model.assembly_plan.pattern_hash()

    newton_config = build_newton_config(
        require_mapping(document["newton"], "newton")
    )
    linear_solver_config = build_linear_solver_config(
        require_mapping(document["linear_solver"], "linear_solver")
    )

    # 5. Time array construction.
    times = time_config.times

    logging_value = require_mapping(document["logging"], "logging")
    newton_records_logging = bool(
        logging_value.get("newton_records", True)
    )
    flush_logging = bool(logging_value.get("flush", True))

    # 6. Explicit DD-state time-step loop with canonical trajectory storage.
    stored_times: list[float] = [float(times[0])]
    stored_states_canonical: list[np.ndarray] = [
        np.asarray(
            initial_state_canonical,
            dtype=np.float64,
        ).copy()
    ]
    step_results: list[Any] = []
    step_wall_seconds: list[float] = []
    failed_step: int | None = None
    failure_reason: str | None = None
    run_start = perf_counter()
    for step_index in range(1, times.size):
        step_start = perf_counter()
        dt = float(times[step_index] - times[step_index - 1])

        # 7. Direct Newton solve in subdomain-major DD ordering.
        step = solve_newton_time_step(
            model,
            current_state_dd,
            t_new=float(times[step_index]),
            dt=dt,
            newton_config=newton_config,
            linear_solver_config=linear_solver_config,
        )
        step_wall_seconds.append(perf_counter() - step_start)
        step_results.append(step)

        # Preserve even an attempted failed-step state in canonical ordering.
        current_state_dd = np.asarray(
            step.state,
            dtype=np.float64,
        ).copy()
        current_state_canonical = model.to_fom_state(current_state_dd)
        stored_times.append(float(times[step_index]))
        stored_states_canonical.append(current_state_canonical)

        # 8. Print the Newton records returned by the existing solver.
        if newton_records_logging:
            print_newton_records(
                step_index=step_index,
                t_new=float(times[step_index]),
                records=step.records,
                flush=flush_logging,
            )
        if step.status == "failed":
            failed_step = step_index
            failure_reason = step.failure_reason
            break
    run_wall_seconds = perf_counter() - run_start
    status = "failed" if failed_step is not None else "completed"

    output_value = require_mapping(document["output"], "output")
    output_directory = resolve_from_config(
        config_directory,
        output_value["directory"],
        "output.directory",
    )
    solution_name = str(
        output_value.get("solution_file", "solution.npz")
    )
    summary_name = str(
        output_value.get("summary_file", "summary.json")
    )
    if solution_name != "solution.npz" or summary_name != "summary.json":
        raise ValueError(
            "output.solution_file and output.summary_file must be "
            "solution.npz and summary.json"
        )
    solution_path = output_directory / solution_name
    summary_path = output_directory / summary_name

    history = flatten_newton_history(step_results)
    states_canonical = np.vstack(stored_states_canonical)
    actual_times = np.asarray(stored_times, dtype=np.float64)
    initial_condition_arrays = parameter_arrays(parameters)

    # 9. Save the shared numerical contract plus lightweight DD metadata.
    solution_arrays: dict[str, npt.ArrayLike] = {
        "times": actual_times,
        "requested_times": times,
        "states": states_canonical,
        "initial_state": np.asarray(
            initial_state_canonical,
            dtype=np.float64,
        ),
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
        "model_name": np.asarray("BurgersDDFOMModel"),
        "solver_state_ordering": np.asarray(SOLVER_STATE_ORDERING),
        "output_state_ordering": np.asarray(OUTPUT_STATE_ORDERING),
        "dd_state_layout_sha256": np.asarray(
            dd_state_layout_sha256
        ),
        "coupling_plan_sha256": np.asarray(
            coupling_plan_sha256
        ),
        "global_csr_pattern_sha256": np.asarray(
            global_csr_pattern_sha256
        ),
        **history,
        **initial_condition_arrays,
    }
    write_npz_atomic(solution_path, solution_arrays)

    records = [
        record
        for step in step_results
        for record in step.records
    ]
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
            "nu": model.nu,
            "epsilon_up": model.epsilon_up,
        },
        "initial_condition": initial_condition_record,
        "time": {
            **time_config.to_canonical_dict(),
            "requested_steps": time_config.num_increments,
            "attempted_steps": len(step_results),
            "stored_snapshots": int(actual_times.size),
        },
        "solver": {
            "nonlinear_method": "full_newton",
            "jacobian": "analytic_reassembled_each_iteration",
            "newton": newton_config.to_canonical_dict(),
            "linear_solver": linear_solver_config.to_canonical_dict(),
            "update": "J*delta=-R; x_new=x+delta",
            "relative_residual": (
                "||R^(k)||_2/max(||R^(0)||_2,tiny)"
            ),
            "convergence": "residual_absolute_or_initial_relative",
            "residual_role": "convergence",
            "increment_role": (
                "diagnostic_and_machine_stagnation_only"
            ),
        },
        "model": {
            "name": "BurgersDDFOMModel",
            "solver_state_ordering": SOLVER_STATE_ORDERING,
            "output_state_ordering": OUTPUT_STATE_ORDERING,
            "canonical": model_canonical,
            "metadata_sha256": model_metadata_sha256,
        },
        "assembly": {
            "static_global_nnz": model.assembly_plan.nnz,
            "candidate_count": model.assembly_plan.candidate_count,
            "duplicate_count": model.assembly_plan.duplicate_count,
            "pattern_sha256": global_csr_pattern_sha256,
            "cross_state_mapping": "direct_index",
            "local_jacobian_data": "fixed_5_3_3_5",
            "global_jacobian_assembly": "static_csr_data",
            "duplicate_reduction": (
                "candidate_order_rank_accumulation"
            ),
            "parallelism": "none",
        },
        "counts": {
            "attempted_steps": len(step_results),
            "converged_steps": int(
                sum(
                    step.status == "converged"
                    for step in step_results
                )
            ),
            "failed_steps": int(
                sum(
                    step.status == "failed"
                    for step in step_results
                )
            ),
            "total_newton_iterations": len(records),
            "max_newton_iterations_per_step": max(
                (len(step.records) for step in step_results),
                default=0,
            ),
            "total_linear_iterations": int(
                sum(
                    record.linear_iterations
                    for record in records
                )
            ),
        },
        "timing": {
            "assembly_policy": "demand_driven_two_phase",
            "run_wall_seconds": run_wall_seconds,
            "step_wall_seconds": step_wall_seconds,
            "total_residual_phase_seconds": float(
                sum(
                    record.residual_phase_seconds
                    for record in records
                )
            ),
            "total_jacobian_phase_seconds": float(
                sum(
                    record.jacobian_phase_seconds
                    for record in records
                )
            ),
            "total_assemble_seconds": float(
                sum(
                    record.assemble_seconds
                    for record in records
                )
            ),
            "total_linear_solve_seconds": float(
                sum(
                    record.linear_solve_seconds
                    for record in records
                )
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

    # 10. Save summary.json after the canonical numerical NPZ is complete.
    write_json_atomic(summary_path, summary)
    print(
        json.dumps(
            {
                "status": status,
                "case_id": case_id,
                "solution": solution_path.as_posix(),
                "summary": summary_path.as_posix(),
                "attempted_steps": len(step_results),
                "total_newton_iterations": len(records),
            },
            sort_keys=True,
        ),
        flush=flush_logging,
    )
    return 0 if status == "completed" else 2


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if len(arguments) != 1 or arguments[0].startswith("-"):
        print(
            "usage: python run_ddfom.py path/to/config.json",
            file=sys.stderr,
        )
        return 2
    try:
        return run_from_config(arguments[0])
    except Exception as exc:
        print(
            f"run_ddfom.py: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
