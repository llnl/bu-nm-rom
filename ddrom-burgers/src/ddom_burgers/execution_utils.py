"""Shared low-level utilities for the independent FOM and DD-FOM runners.

This module deliberately contains no model construction, time integration,
whole-run summary construction, or command-line policy.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import numpy.typing as npt

from .config import GMRESConfig, LinearSolverConfig, NewtonConfig
from .exact_solution import analytic_exact_state
from .grid import CellCenteredGrid
from .indexing import StateLayout, SubdomainLayout
from .initial_conditions import (
    InitialConditionParameters,
    parameterized_sinusoid_state,
    sample_initial_condition_parameters,
)
from .seeding import make_rng

Float64Vector = npt.NDArray[np.float64]

REQUIRED_CONFIG_SECTIONS = (
    "case",
    "domain",
    "grid",
    "decomposition",
    "physics",
    "boundary",
    "time",
    "newton",
    "linear_solver",
    "initial_condition",
    "output",
    "logging",
)

_FORBIDDEN_INDIRECTION_KEYS = {
    "schema",
    "schema_path",
    "schema_version",
    "profile",
    "profile_key",
    "profile_path",
    "profile_config",
    "profiles",
    "profile_registry",
    "combined_profile",
    "experiment_config",
    "config_file",
    "config_path",
    "run_envelope",
    "runner",
    "launcher",
    "application" + "_factory",
    "command_handler",
    "cli_overrides",
    "overrides",
}


def reject_config_indirection(
    value: Any,
    location: str = "config",
    *,
    document_label: str = "FOM JSON",
) -> None:
    """Reject nested configuration/profile references in a run document."""

    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            normalized = key.strip().lower()
            if normalized in _FORBIDDEN_INDIRECTION_KEYS:
                raise ValueError(
                    f"{location}.{key} is forbidden; "
                    f"the {document_label} must be self-contained"
                )
            if (
                isinstance(child, str)
                and child.lower().endswith(".json")
                and any(
                    token in normalized
                    for token in ("config", "profile", "schema")
                )
            ):
                raise ValueError(
                    f"{location}.{key} cannot reference another "
                    "configuration JSON"
                )
            reject_config_indirection(
                child,
                f"{location}.{key}",
                document_label=document_label,
            )
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_config_indirection(
                child,
                f"{location}[{index}]",
                document_label=document_label,
            )


def require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    """Return a JSON object or raise the runner's established type error."""

    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a JSON object")
    return value


def require_integer(value: Any, name: str) -> int:
    """Return an integer while rejecting booleans."""

    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    return int(value)


def require_nonnegative_integer(value: Any, name: str) -> int:
    """Return a nonnegative integer while rejecting booleans."""

    result = require_integer(value, name)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def require_finite(value: Any, name: str) -> float:
    """Convert one scalar to finite float using the established semantics."""

    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def resolve_from_config(
    config_directory: Path,
    value: Any,
    name: str,
) -> Path:
    """Resolve a nonempty path relative to its configuration document."""

    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty path string")
    path = Path(value).expanduser()
    return (
        path.resolve()
        if path.is_absolute()
        else (config_directory / path).resolve()
    )


def load_state_file(
    initial_condition: Mapping[str, Any],
    *,
    config_directory: Path,
    state_layout: StateLayout,
) -> tuple[Float64Vector, Path, str | None]:
    """Load one finite canonical component-major state from NPY or NPZ."""

    path = resolve_from_config(
        config_directory,
        initial_condition["path"],
        "initial_condition.path",
    )
    array_key: str | None = None
    if path.suffix.lower() == ".npy":
        state = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            key_value = initial_condition.get("array_key")
            if key_value is None:
                if "state" in archive.files:
                    array_key = "state"
                elif len(archive.files) == 1:
                    array_key = archive.files[0]
                else:
                    raise ValueError(
                        "initial_condition.array_key is required when the "
                        "NPZ does not contain a unique state array"
                    )
            else:
                array_key = str(key_value)
            if array_key not in archive.files:
                raise KeyError(
                    f"state array {array_key!r} is not present in {path}"
                )
            state = archive[array_key]
    else:
        raise ValueError(
            "state_file initial conditions require a .npy or .npz path"
        )
    vector = np.ascontiguousarray(state, dtype=np.float64)
    if vector.shape != (state_layout.state_size,):
        raise ValueError(
            "state-file array must have shape "
            f"({state_layout.state_size},), got {vector.shape}"
        )
    if not np.all(np.isfinite(vector)):
        raise ValueError("state-file array contains nonfinite values")
    return vector, path, array_key


def explicit_initial_condition_parameters(
    value: Mapping[str, Any],
) -> InitialConditionParameters:
    """Resolve either the supported ``mu`` or coordinate representation."""

    legacy_names = ("mu_u", "mu_v", "zero_gamma")
    if any(name in value for name in legacy_names):
        raise ValueError(
            "explicit parameterized IC no longer accepts mu_u, mu_v, or "
            "zero_gamma; supply one (nsub,2) mu array"
        )

    coordinate_names = ("gamma", "xi", "eta")
    coordinate_presence = [name in value for name in coordinate_names]
    has_mu = "mu" in value
    if has_mu and any(coordinate_presence):
        raise ValueError(
            "explicit parameterized IC must supply either mu or "
            "gamma/xi/eta, not both"
        )
    if has_mu:
        return InitialConditionParameters.from_mu(value["mu"])
    if any(coordinate_presence):
        if not all(coordinate_presence):
            raise ValueError(
                "explicit parameter coordinates require gamma, xi, and eta "
                "together"
            )
        return InitialConditionParameters.from_coordinates(
            value["gamma"],
            value["xi"],
            value["eta"],
        )
    raise ValueError(
        "explicit parameterized IC requires either mu or gamma/xi/eta"
    )


def build_initial_state(
    initial_condition: Mapping[str, Any],
    *,
    case_id: str,
    config_directory: Path,
    grid: CellCenteredGrid,
    state_layout: StateLayout,
    subdomain_layout: SubdomainLayout,
    t0: float,
    nu: float,
) -> tuple[
    Float64Vector,
    InitialConditionParameters | None,
    dict[str, Any],
    int | None,
]:
    """Build or load a canonical component-major initial state."""

    mode = str(initial_condition["mode"])
    if mode == "analytic_exact":
        a0 = require_finite(
            initial_condition.get("a0", 2.0),
            "initial_condition.a0",
        )
        raw_k = initial_condition.get("k")
        k = (
            None
            if raw_k is None
            else require_finite(raw_k, "initial_condition.k")
        )
        state = analytic_exact_state(grid, t=t0, nu=nu, a0=a0, k=k)
        resolved_k = (
            2.0 * np.pi / (grid.x_max - grid.x_min)
            if k is None
            else k
        )
        return state, None, {"mode": mode, "a0": a0, "k": resolved_k}, None

    if mode == "parameterized":
        source = str(initial_condition["source"])
        parameter_seed: int | None = None
        if source == "explicit":
            parameters = explicit_initial_condition_parameters(
                initial_condition
            )
            provenance: dict[str, Any] = {
                "mode": mode,
                "source": source,
                "representation": parameters.representation,
                "parameter_hash": parameters.parameter_hash(),
                "mu_hash": parameters.mu_hash(),
            }
        elif source == "sample":
            parameter_seed = require_nonnegative_integer(
                initial_condition["seed"],
                "initial_condition.seed",
            )
            gamma = require_mapping(
                initial_condition.get(
                    "gamma",
                    {"low": 0.5, "high": 1.5},
                ),
                "initial_condition.gamma",
            )
            gamma_low = require_finite(
                gamma.get("low", 0.5),
                "initial_condition.gamma.low",
            )
            gamma_high = require_finite(
                gamma.get("high", 1.5),
                "initial_condition.gamma.high",
            )
            p_xi = require_finite(
                initial_condition["p_xi"],
                "initial_condition.p_xi",
            )
            p_eta = require_finite(
                initial_condition["p_eta"],
                "initial_condition.p_eta",
            )
            rng = make_rng(
                parameter_seed,
                "fom_initial_condition",
                case_id,
            )
            parameters = sample_initial_condition_parameters(
                subdomain_layout,
                rng,
                p_xi=p_xi,
                p_eta=p_eta,
                gamma_low=gamma_low,
                gamma_high=gamma_high,
            )
            provenance = {
                "mode": mode,
                "source": source,
                "seed": parameter_seed,
                "seed_namespace": ["fom_initial_condition", case_id],
                "gamma": {"low": gamma_low, "high": gamma_high},
                "p_xi": p_xi,
                "p_eta": p_eta,
                "representation": parameters.representation,
                "parameter_hash": parameters.parameter_hash(),
                "mu_hash": parameters.mu_hash(),
            }
        else:
            raise ValueError(
                "parameterized initial_condition.source must be 'explicit' "
                "or 'sample'"
            )
        if parameters.nsub != subdomain_layout.nsub:
            raise ValueError(
                "initial-condition parameter count must equal "
                "nsub_x*nsub_y; "
                f"got {parameters.nsub} and {subdomain_layout.nsub}"
            )
        state = parameterized_sinusoid_state(
            subdomain_layout,
            parameters,
        )
        return state, parameters, provenance, parameter_seed

    if mode == "state_file":
        state, path, key = load_state_file(
            initial_condition,
            config_directory=config_directory,
            state_layout=state_layout,
        )
        return (
            state,
            None,
            {"mode": mode, "path": path.as_posix(), "array_key": key},
            None,
        )

    raise ValueError(
        "initial_condition.mode must be 'analytic_exact', 'parameterized', "
        "or 'state_file'"
    )


def build_newton_config(value: Mapping[str, Any]) -> NewtonConfig:
    """Construct the established full-Newton configuration."""

    removed_increment_controls = sorted(
        {
            "absolute_increment_tolerance",
            "relative_increment_tolerance",
        }.intersection(value)
    )
    if removed_increment_controls:
        raise ValueError(
            "newton increment tolerances are unsupported; increment is "
            "diagnostic and used only for machine-scale stagnation: "
            f"{removed_increment_controls}"
        )

    return NewtonConfig(
        absolute_residual_tolerance=require_finite(
            value["absolute_residual_tolerance"],
            "newton.absolute_residual_tolerance",
        ),
        relative_residual_tolerance=require_finite(
            value["relative_residual_tolerance"],
            "newton.relative_residual_tolerance",
        ),
        max_iterations=require_integer(
            value["max_iterations"],
            "newton.max_iterations",
        ),
        initial_guess=str(
            value.get(
                "initial_guess",
                "previous_time_step_state",
            )
        ),
        line_search=value.get("line_search", False),
        damping=value.get("damping", False),
    )


def build_linear_solver_config(
    value: Mapping[str, Any],
) -> LinearSolverConfig:
    """Construct sparse-direct or GMRES configuration with legacy defaults."""

    gmres_value = require_mapping(
        value.get("gmres", {}),
        "linear_solver.gmres",
    )
    gmres = GMRESConfig(
        rtol=require_finite(
            gmres_value.get("rtol", 1.0e-10),
            "linear_solver.gmres.rtol",
        ),
        atol=require_finite(
            gmres_value.get("atol", 0.0),
            "linear_solver.gmres.atol",
        ),
        maxiter=require_integer(
            gmres_value.get("maxiter", 1000),
            "linear_solver.gmres.maxiter",
        ),
        restart=require_integer(
            gmres_value.get("restart", 100),
            "linear_solver.gmres.restart",
        ),
        preconditioner=str(
            gmres_value.get("preconditioner", "ilu")
        ),
        ilu_drop_tolerance=require_finite(
            gmres_value.get("ilu_drop_tolerance", 1.0e-4),
            "linear_solver.gmres.ilu_drop_tolerance",
        ),
        ilu_fill_factor=require_finite(
            gmres_value.get("ilu_fill_factor", 10.0),
            "linear_solver.gmres.ilu_fill_factor",
        ),
    )
    return LinearSolverConfig(name=str(value["name"]), gmres=gmres)


def print_newton_records(
    *,
    step_index: int,
    t_new: float,
    records: Sequence[Any],
    flush: bool,
) -> None:
    """Print one step's Newton records in the established text format."""

    print(f"[Step {step_index}] t_new = {t_new:.6f}", flush=flush)
    for record in records:
        print(
            f"  Newton {record.iteration:2d} | "
            f"res_abs = {record.residual_abs:11.4e} | "
            f"res_rel = {record.residual_rel:11.4e} | "
            f"inc_abs = {record.increment_abs:11.4e} | "
            f"inc_rel = {record.increment_rel:11.4e} | "
            f"linear: {record.linear_solver} "
            f"(info={record.linear_info}, "
            f"iter={record.linear_iterations:2d}) | "
            f"res_phase = {record.residual_phase_seconds:6.4f}s | "
            f"jac_phase = {record.jacobian_phase_seconds:6.4f}s | "
            f"solve_time = {record.linear_solve_seconds:6.4f}s",
            flush=flush,
        )


def flatten_newton_history(
    step_results: Sequence[Any],
) -> dict[str, np.ndarray]:
    """Flatten per-step Newton records to the established NPZ arrays."""

    step_status: list[int] = []
    newton_iterations: list[int] = []
    iteration_offsets = [0]
    iteration_step: list[int] = []
    iteration: list[int] = []
    residual_abs: list[float] = []
    residual_rel: list[float] = []
    increment_abs: list[float] = []
    increment_rel: list[float] = []
    linear_solver: list[str] = []
    linear_info: list[int] = []
    linear_iterations: list[int] = []
    residual_phase_seconds: list[float] = []
    jacobian_phase_seconds: list[float] = []
    terminal_matrix_materialized: list[bool] = []
    assemble_seconds: list[float] = []
    linear_solve_seconds: list[float] = []

    for step_index, step in enumerate(step_results, start=1):
        step_status.append(1 if step.status == "converged" else 0)
        newton_iterations.append(len(step.records))
        for record in step.records:
            iteration_step.append(step_index)
            iteration.append(record.iteration)
            residual_abs.append(record.residual_abs)
            residual_rel.append(record.residual_rel)
            increment_abs.append(record.increment_abs)
            increment_rel.append(record.increment_rel)
            linear_solver.append(record.linear_solver)
            linear_info.append(record.linear_info)
            linear_iterations.append(record.linear_iterations)
            residual_phase_seconds.append(record.residual_phase_seconds)
            jacobian_phase_seconds.append(record.jacobian_phase_seconds)
            terminal_matrix_materialized.append(
                record.terminal_matrix_materialized
            )
            assemble_seconds.append(record.assemble_seconds)
            linear_solve_seconds.append(record.linear_solve_seconds)
        iteration_offsets.append(len(iteration))

    return {
        "step_status": np.asarray(step_status, dtype=np.int8),
        "newton_iterations": np.asarray(
            newton_iterations,
            dtype=np.int32,
        ),
        "iteration_offsets": np.asarray(
            iteration_offsets,
            dtype=np.int64,
        ),
        "iteration_step": np.asarray(iteration_step, dtype=np.int32),
        "iteration": np.asarray(iteration, dtype=np.int32),
        "residual_abs": np.asarray(residual_abs, dtype=np.float64),
        "residual_rel": np.asarray(residual_rel, dtype=np.float64),
        "increment_abs": np.asarray(increment_abs, dtype=np.float64),
        "increment_rel": np.asarray(increment_rel, dtype=np.float64),
        "linear_solver": np.asarray(linear_solver, dtype="U32"),
        "linear_info": np.asarray(linear_info, dtype=np.int32),
        "linear_iterations": np.asarray(
            linear_iterations,
            dtype=np.int32,
        ),
        "residual_phase_seconds": np.asarray(
            residual_phase_seconds,
            dtype=np.float64,
        ),
        "jacobian_phase_seconds": np.asarray(
            jacobian_phase_seconds,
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
    }


def parameter_arrays(
    parameters: InitialConditionParameters | None,
) -> dict[str, np.ndarray]:
    """Package optional initial-condition parameter arrays for NPZ output."""

    if parameters is None:
        return {}
    return {
        "parameter_representation": np.asarray(
            parameters.representation
        ),
        **parameters.to_npz_arrays(),
    }


def write_npz_atomic(
    path: Path,
    arrays: Mapping[str, npt.ArrayLike],
) -> None:
    """Write one NPZ via the runner's existing temporary-file convention."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    """Write one JSON file via the runner's existing atomic convention."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(
            value,
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


__all__ = [
    "REQUIRED_CONFIG_SECTIONS",
    "build_initial_state",
    "build_linear_solver_config",
    "build_newton_config",
    "explicit_initial_condition_parameters",
    "flatten_newton_history",
    "load_state_file",
    "parameter_arrays",
    "print_newton_records",
    "reject_config_indirection",
    "require_finite",
    "require_integer",
    "require_mapping",
    "require_nonnegative_integer",
    "resolve_from_config",
    "write_json_atomic",
    "write_npz_atomic",
]
