"""Strict loading and local-field extraction for Burgers FOM training data."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence
from zipfile import BadZipFile

import numpy as np
import numpy.typing as npt

from .config import BoundaryConfig, NumericsConfig, PhysicsConfig, TimeConfig
from .execution_utils import (
    REQUIRED_CONFIG_SECTIONS,
    reject_config_indirection,
    require_finite,
    require_integer,
    require_mapping,
    require_nonnegative_integer,
    resolve_from_config,
)
from .grid import CellCenteredGrid
from .indexing import StateLayout, SubdomainLayout
from .initial_conditions import (
    InitialConditionParameters,
    parameterized_sinusoid_state,
)
from .metadata import read_json, sha256_file, stable_json_hash

Float64Vector = npt.NDArray[np.float64]
Float64Matrix = npt.NDArray[np.float64]
Field = Literal["u", "v"]
ParameterRepresentation = Literal["coordinates", "mu"]

_SPLITS = ("train", "validation", "test")
_CASE_DIRECTORY_PATTERN = re.compile(r"case_([0-9]{6})\Z")
_PARAMETERIZED_INITIAL_STATE_ATOL = 1.0e-15
_PARAMETER_ARRAY_KEYS = {
    "parameter_representation",
    "gamma",
    "xi",
    "eta",
    "mu",
}
_LEGACY_PARAMETER_ARRAY_KEYS = {"mu_u", "mu_v", "zero_gamma"}
_DD_SOLUTION_MARKERS = {
    # DD-FOM metadata.
    "model_name",
    "solver_state_ordering",
    "output_state_ordering",
    "dd_state_layout_sha256",
    "coupling_plan_sha256",
    "global_csr_pattern_sha256",
    # DD-ROM state and manifold metadata.
    "reduced_states",
    "initial_reduced_state",
    "manifold_kind",
    "encoder_policy",
    "encoder_invocations",
    "u_manifold_input_size",
    "u_manifold_latent_size",
    "v_manifold_input_size",
    "v_manifold_latent_size",
    "u_manifold_metadata_sha256",
    "v_manifold_metadata_sha256",
    "reduced_state_ordering",
    "reduced_layout_sha256",
    "normal_block_pattern_sha256",
    "model_metadata_sha256",
    "normal_matrix_format",
    # DD-ROM iteration-history metadata.
    "step_convergence_reason",
    "gauss_newton_iterations",
    "residual_change_rel",
    "gradient_abs",
    "gradient_rel",
    "linear_residual_abs",
    "linear_residual_rel",
    "hessian_symmetry_error",
    "finite_entries",
    "positive_curvature",
    "convergence_reason",
    "breakdown_reason",
    "preconditioner",
    "preconditioner_setup_seconds",
    "preconditioner_shifted_blocks",
    "preconditioner_max_shift",
}
_REQUIRED_SOLUTION_KEYS = {
    "times",
    "requested_times",
    "states",
    "initial_state",
    "status",
    "failed_step",
    "failure_reason",
    "case_id",
    "config_sha256",
    "parameter_seed",
    "step_wall_seconds",
    "run_wall_seconds",
    "step_status",
    "newton_iterations",
    "iteration_offsets",
    "iteration_step",
    "iteration",
    "residual_abs",
    "residual_rel",
    "increment_abs",
    "increment_rel",
    "linear_solver",
    "linear_info",
    "linear_iterations",
    "assemble_seconds",
    "linear_solve_seconds",
}


@dataclass(frozen=True)
class TrainingLayout:
    """Authoritative grid, subdomain, and canonical-state layouts."""

    grid: CellCenteredGrid
    subdomains: SubdomainLayout
    state_layout: StateLayout


@dataclass(frozen=True)
class FOMCaseData:
    """One validated, completed FOM trajectory and its compact provenance."""

    case_dir: Path
    case_id: str
    times: Float64Vector
    states: Float64Matrix
    initial_state: Float64Vector
    config_sha256: str
    parameter_hash: str | None
    mu_hash: str | None
    layout: TrainingLayout
    parameter_seed: int | None = None
    parameter_representation: ParameterRepresentation | None = None


def _error(case_dir: Path, field: str, message: str) -> ValueError:
    return ValueError(f"{case_dir}: {field}: {message}")


def _validate_selector(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return require_nonnegative_integer(value, name)


def list_case_dirs(
    dataset_root: str | Path,
    split: str,
    *,
    case_start: int | None = None,
    case_end: int | None = None,
    case_ids: Sequence[int] | None = None,
) -> tuple[Path, ...]:
    """Return deterministically selected case directories from one split."""

    if not isinstance(split, str) or split not in _SPLITS:
        raise ValueError(
            f"split must be one of {_SPLITS}, got {split!r}"
        )

    start = _validate_selector(case_start, "case_start")
    end = _validate_selector(case_end, "case_end")
    if end is not None and start is not None and end < start:
        raise ValueError(
            f"case_end={end} must not be less than case_start={start}"
        )
    if case_ids is not None and (case_start is not None or case_end is not None):
        raise ValueError(
            "case_ids cannot be combined with case_start or case_end"
        )

    requested_ids: tuple[int, ...] | None = None
    if case_ids is not None:
        if isinstance(case_ids, (str, bytes)) or not isinstance(
            case_ids, Sequence
        ):
            raise TypeError("case_ids must be a sequence of integers")
        checked_ids: list[int] = []
        for position, value in enumerate(case_ids):
            checked_ids.append(
                require_nonnegative_integer(value, f"case_ids[{position}]")
            )
        if len(checked_ids) != len(set(checked_ids)):
            duplicates = sorted(
                value
                for value in set(checked_ids)
                if checked_ids.count(value) > 1
            )
            raise ValueError(f"case_ids contains duplicate IDs: {duplicates}")
        requested_ids = tuple(checked_ids)

    root = Path(dataset_root).expanduser().resolve()
    split_directory = (root / split).resolve()
    if not split_directory.is_dir():
        if requested_ids:
            raise ValueError(
                f"split directory {split_directory} is missing; "
                f"missing case IDs: {list(requested_ids)}"
            )
        return ()

    indexed_paths: list[tuple[int, Path]] = []
    for child in split_directory.iterdir():
        if not child.is_dir():
            continue
        match = _CASE_DIRECTORY_PATTERN.fullmatch(child.name)
        if match is None:
            if child.name.startswith("case_"):
                raise ValueError(
                    f"malformed case directory {child.resolve()}; expected "
                    "case_ followed by exactly six digits"
                )
            continue
        indexed_paths.append((int(match.group(1)), child.resolve()))

    indexed_paths.sort(key=lambda item: item[0])
    resolved_paths = [path for _, path in indexed_paths]
    if len(resolved_paths) != len(set(resolved_paths)):
        duplicates = sorted(
            path.as_posix()
            for path in set(resolved_paths)
            if resolved_paths.count(path) > 1
        )
        raise ValueError(
            "case discovery resolves multiple directory entries to the same "
            f"path: {duplicates}"
        )

    if requested_ids is not None:
        by_id = {index: path for index, path in indexed_paths}
        missing_ids = [index for index in requested_ids if index not in by_id]
        if missing_ids:
            raise ValueError(
                f"split {split_directory} is missing requested case IDs: "
                f"{missing_ids}"
            )
        return tuple(by_id[index] for index in requested_ids)

    selected: list[Path] = []
    for index, path in indexed_paths:
        if start is not None and index < start:
            continue
        if end is not None and index >= end:
            continue
        selected.append(path)
    return tuple(selected)


def _read_object(path: Path, case_dir: Path, label: str) -> dict[str, Any]:
    try:
        value = read_json(path)
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ) as exc:
        raise _error(case_dir, label, str(exc)) from exc
    return dict(value)


def _section(
    document: Mapping[str, Any],
    key: str,
    case_dir: Path,
    prefix: str,
) -> Mapping[str, Any]:
    if key not in document:
        raise _error(case_dir, f"{prefix}.{key}", "missing JSON object")
    try:
        return require_mapping(document[key], f"{prefix}.{key}")
    except TypeError as exc:
        raise _error(case_dir, f"{prefix}.{key}", str(exc)) from exc


def _same_json_value(actual: Any, expected: Any) -> bool:
    try:
        return stable_json_hash({"value": actual}) == stable_json_hash(
            {"value": expected}
        )
    except (TypeError, ValueError):
        return False


def _require_value(
    mapping: Mapping[str, Any],
    key: str,
    expected: Any,
    case_dir: Path,
    prefix: str,
) -> None:
    field = f"{prefix}.{key}"
    if key not in mapping:
        raise _error(case_dir, field, "missing value")
    actual = mapping[key]
    if not _same_json_value(actual, expected):
        raise _error(
            case_dir,
            field,
            f"expected {expected!r}, got {actual!r}",
        )


def _require_exact_mapping(
    actual: Mapping[str, Any],
    expected: Mapping[str, Any],
    case_dir: Path,
    prefix: str,
) -> None:
    missing = sorted(set(expected) - set(actual))
    unexpected = sorted(set(actual) - set(expected))
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append(f"missing keys {missing}")
        if unexpected:
            details.append(f"unexpected keys {unexpected}")
        raise _error(case_dir, prefix, " and ".join(details))
    for key, expected_value in expected.items():
        _require_value(actual, key, expected_value, case_dir, prefix)


def _construct_config_contract(
    document: Mapping[str, Any],
    config_path: Path,
    case_dir: Path,
) -> tuple[
    str,
    TrainingLayout,
    BoundaryConfig,
    PhysicsConfig,
    NumericsConfig,
    TimeConfig,
    Mapping[str, Any],
]:
    forbidden = sorted({"manifold", "gauss_newton"}.intersection(document))
    if forbidden:
        raise _error(
            case_dir,
            "config",
            f"DD-ROM markers are forbidden: {forbidden}",
        )
    missing = [
        section for section in REQUIRED_CONFIG_SECTIONS if section not in document
    ]
    if missing:
        raise _error(
            case_dir,
            "config",
            f"missing required sections: {missing}",
        )
    for section_name in REQUIRED_CONFIG_SECTIONS:
        _section(document, section_name, case_dir, "config")

    try:
        reject_config_indirection(document)
    except (TypeError, ValueError) as exc:
        raise _error(case_dir, "config", str(exc)) from exc

    case_value = _section(document, "case", case_dir, "config")
    case_id_value = case_value.get("id")
    if not isinstance(case_id_value, str) or not case_id_value:
        raise _error(
            case_dir,
            "config.case.id",
            "must be a nonempty string",
        )
    case_id = case_id_value

    output = _section(document, "output", case_dir, "config")
    _require_value(
        output,
        "solution_file",
        "solution.npz",
        case_dir,
        "config.output",
    )
    _require_value(
        output,
        "summary_file",
        "summary.json",
        case_dir,
        "config.output",
    )
    try:
        output_directory = resolve_from_config(
            config_path.parent,
            output["directory"],
            "output.directory",
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise _error(case_dir, "config.output.directory", str(exc)) from exc
    if output_directory != case_dir:
        raise _error(
            case_dir,
            "config.output.directory",
            f"resolves to {output_directory}, expected {case_dir}",
        )

    domain = _section(document, "domain", case_dir, "config")
    grid_value = _section(document, "grid", case_dir, "config")
    decomposition = _section(
        document, "decomposition", case_dir, "config"
    )
    boundary_value = _section(document, "boundary", case_dir, "config")
    physics_value = _section(document, "physics", case_dir, "config")
    time_value = _section(document, "time", case_dir, "config")
    initial_condition = _section(
        document, "initial_condition", case_dir, "config"
    )

    try:
        grid = CellCenteredGrid(
            x_min=require_finite(domain["x_min"], "domain.x_min"),
            x_max=require_finite(domain["x_max"], "domain.x_max"),
            y_min=require_finite(domain["y_min"], "domain.y_min"),
            y_max=require_finite(domain["y_max"], "domain.y_max"),
            Nx=require_integer(grid_value["Nx"], "grid.Nx"),
            Ny=require_integer(grid_value["Ny"], "grid.Ny"),
        )
        boundary = BoundaryConfig(
            west=str(boundary_value["west"]),
            east=str(boundary_value["east"]),
            south=str(boundary_value["south"]),
            north=str(boundary_value["north"]),
        )
        subdomains = SubdomainLayout(
            grid=grid,
            nsub_x=require_integer(
                decomposition["nsub_x"], "decomposition.nsub_x"
            ),
            nsub_y=require_integer(
                decomposition["nsub_y"], "decomposition.nsub_y"
            ),
        )
        state_layout = StateLayout(Nx=grid.Nx, Ny=grid.Ny)
        physics = PhysicsConfig(
            nu=require_finite(physics_value["nu"], "physics.nu")
        )
        numerics = NumericsConfig(
            epsilon_up=require_finite(
                physics_value["epsilon_up"], "physics.epsilon_up"
            )
        )
        time_config = TimeConfig(
            t0=require_finite(time_value["t0"], "time.t0"),
            T=require_finite(time_value["T"], "time.T"),
            dt=require_finite(time_value["dt"], "time.dt"),
            include_t0=time_value.get("include_t0", True),
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise _error(case_dir, "config layout/physics/time", str(exc)) from exc
    if not time_config.include_t0:
        raise _error(
            case_dir,
            "config.time.include_t0",
            "completed FOM training output must include the initial snapshot",
        )

    layout = TrainingLayout(
        grid=grid,
        subdomains=subdomains,
        state_layout=state_layout,
    )
    return (
        case_id,
        layout,
        boundary,
        physics,
        numerics,
        time_config,
        initial_condition,
    )


def _validate_summary(
    summary: Mapping[str, Any],
    config_document: Mapping[str, Any],
    config_sha256: str,
    case_id: str,
    layout: TrainingLayout,
    boundary: BoundaryConfig,
    physics: PhysicsConfig,
    numerics: NumericsConfig,
    time_config: TimeConfig,
    stored_snapshots: int,
    case_dir: Path,
) -> Mapping[str, Any]:
    dd_markers = sorted({"model", "assembly", "manifold"}.intersection(summary))
    if dd_markers:
        raise _error(
            case_dir,
            "summary",
            f"DD-only markers are forbidden: {dd_markers}",
        )
    _require_value(summary, "status", "completed", case_dir, "summary")

    summary_config = _section(summary, "config", case_dir, "summary")
    summary_config_path = summary_config.get("path")
    if not isinstance(summary_config_path, str) or not summary_config_path:
        raise _error(
            case_dir,
            "summary.config.path",
            "must record a nonempty historical path",
        )
    _require_value(
        summary_config,
        "sha256",
        config_sha256,
        case_dir,
        "summary.config",
    )
    _require_value(
        summary_config,
        "document",
        config_document,
        case_dir,
        "summary.config",
    )
    summary_case = _section(summary, "case", case_dir, "summary")
    _require_value(summary_case, "id", case_id, case_dir, "summary.case")

    expected_grid: dict[str, Any] = {
        **layout.grid.to_canonical_dict(),
        "dx": layout.grid.dx,
        "dy": layout.grid.dy,
        "state_size": layout.state_layout.state_size,
        "state_ordering": "component-major_[u;v]",
        "scalar_ordering": "x-fast_C-order",
    }
    summary_grid = _section(summary, "grid", case_dir, "summary")
    _require_exact_mapping(
        summary_grid, expected_grid, case_dir, "summary.grid"
    )
    summary_decomposition = _section(
        summary, "decomposition", case_dir, "summary"
    )
    _require_exact_mapping(
        summary_decomposition,
        layout.subdomains.to_canonical_dict(),
        case_dir,
        "summary.decomposition",
    )
    expected_boundary = {
        "west": boundary.for_side("west"),
        "east": boundary.for_side("east"),
        "south": boundary.for_side("south"),
        "north": boundary.for_side("north"),
    }
    summary_boundary = _section(summary, "boundary", case_dir, "summary")
    _require_exact_mapping(
        summary_boundary, expected_boundary, case_dir, "summary.boundary"
    )
    summary_physics = _section(summary, "physics", case_dir, "summary")
    _require_exact_mapping(
        summary_physics,
        {"nu": physics.nu, "epsilon_up": numerics.epsilon_up},
        case_dir,
        "summary.physics",
    )

    summary_time = _section(summary, "time", case_dir, "summary")
    expected_time: dict[str, Any] = {
        **time_config.to_canonical_dict(),
        "requested_steps": time_config.num_increments,
        "attempted_steps": time_config.num_increments,
        "stored_snapshots": stored_snapshots,
    }
    _require_exact_mapping(
        summary_time, expected_time, case_dir, "summary.time"
    )

    solver = _section(summary, "solver", case_dir, "summary")
    _require_value(
        solver,
        "nonlinear_method",
        "full_newton",
        case_dir,
        "summary.solver",
    )
    counts = _section(summary, "counts", case_dir, "summary")
    _require_value(
        counts,
        "attempted_steps",
        time_config.num_increments,
        case_dir,
        "summary.counts",
    )
    _require_value(
        counts, "failed_steps", 0, case_dir, "summary.counts"
    )
    _require_value(summary, "failure", None, case_dir, "summary")

    output = _section(summary, "output", case_dir, "summary")
    output_directory = output.get("directory")
    if not isinstance(output_directory, str) or not output_directory:
        raise _error(
            case_dir,
            "summary.output.directory",
            "must record a nonempty historical directory",
        )
    _require_value(
        output, "solution", "solution.npz", case_dir, "summary.output"
    )
    _require_value(
        output, "summary", "summary.json", case_dir, "summary.output"
    )
    return _section(summary, "initial_condition", case_dir, "summary")


def _npz_value(
    solution: Any,
    key: str,
    case_dir: Path,
) -> np.ndarray:
    try:
        return np.asarray(solution[key])
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as exc:
        raise _error(case_dir, f"solution.{key}", str(exc)) from exc


def _string_scalar(solution: Any, key: str, case_dir: Path) -> str:
    array = _npz_value(solution, key, case_dir)
    if array.shape != ():
        raise _error(
            case_dir,
            f"solution.{key}",
            f"must be a 0-dimensional string scalar, got shape {array.shape}",
        )
    value = array.item()
    if not isinstance(value, str):
        raise _error(
            case_dir,
            f"solution.{key}",
            f"must be a string scalar, got {type(value).__name__}",
        )
    return value


def _integer_scalar(solution: Any, key: str, case_dir: Path) -> int:
    array = _npz_value(solution, key, case_dir)
    if array.shape != ():
        raise _error(
            case_dir,
            f"solution.{key}",
            f"must be a 0-dimensional integer scalar, got shape {array.shape}",
        )
    if array.dtype.kind not in "iu" or array.dtype.kind == "b":
        raise _error(
            case_dir,
            f"solution.{key}",
            f"must have signed or unsigned integer dtype, got {array.dtype}",
        )
    return int(array.item())


def _numeric_array(
    solution: Any,
    key: str,
    case_dir: Path,
) -> np.ndarray:
    array = _npz_value(solution, key, case_dir)
    if array.dtype.kind not in "iuf":
        raise _error(
            case_dir,
            f"solution.{key}",
            f"must be a real numeric array, got dtype {array.dtype}",
        )
    output = np.array(array, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(output)):
        raise _error(
            case_dir,
            f"solution.{key}",
            "contains nonfinite values",
        )
    return output


def _parameter_integer_array(
    solution: Any,
    key: str,
    case_dir: Path,
) -> np.ndarray:
    array = _npz_value(solution, key, case_dir)
    if array.dtype.kind not in "iu" or array.dtype.kind == "b":
        raise _error(
            case_dir,
            f"solution.{key}",
            f"must be an integer array, got dtype {array.dtype}",
        )
    return np.array(array, order="C", copy=True)


def _explicit_config_parameters(
    initial_condition: Mapping[str, Any],
    representation: str,
    case_dir: Path,
) -> InitialConditionParameters:
    coordinate_keys = ("gamma", "xi", "eta")
    coordinate_presence = [key in initial_condition for key in coordinate_keys]
    has_mu = "mu" in initial_condition
    if has_mu and any(coordinate_presence):
        raise _error(
            case_dir,
            "config.initial_condition",
            "explicit parameters cannot mix mu and gamma/xi/eta",
        )
    try:
        if representation == "mu":
            if not has_mu or any(coordinate_presence):
                raise _error(
                    case_dir,
                    "config.initial_condition",
                    "mu representation requires only config mu",
                )
            return InitialConditionParameters.from_mu(initial_condition["mu"])
        if has_mu or not all(coordinate_presence):
            raise _error(
                case_dir,
                "config.initial_condition",
                "coordinate representation requires gamma, xi, and eta",
            )
        return InitialConditionParameters.from_coordinates(
            initial_condition["gamma"],
            initial_condition["xi"],
            initial_condition["eta"],
        )
    except (TypeError, ValueError) as exc:
        raise _error(
            case_dir, "config.initial_condition", str(exc)
        ) from exc


def _validate_parameter_provenance(
    solution: Any,
    solution_keys: set[str],
    initial_condition: Mapping[str, Any],
    summary_initial_condition: Mapping[str, Any],
    parameter_seed: int,
    initial_state: Float64Vector,
    layout: TrainingLayout,
    case_id: str,
    case_dir: Path,
) -> tuple[
    str | None,
    str | None,
    int | None,
    ParameterRepresentation | None,
]:
    mode = initial_condition.get("mode")
    if not isinstance(mode, str) or mode not in {
        "parameterized",
        "analytic_exact",
        "state_file",
    }:
        raise _error(
            case_dir,
            "config.initial_condition.mode",
            f"unsupported mode {mode!r}",
        )
    _require_value(
        summary_initial_condition,
        "mode",
        mode,
        case_dir,
        "summary.initial_condition",
    )

    present_parameter_keys = _PARAMETER_ARRAY_KEYS.intersection(solution_keys)
    legacy_keys = _LEGACY_PARAMETER_ARRAY_KEYS.intersection(solution_keys)
    if legacy_keys:
        raise _error(
            case_dir,
            "solution parameter metadata",
            f"legacy keys are forbidden: {sorted(legacy_keys)}",
        )

    if mode != "parameterized":
        if present_parameter_keys:
            raise _error(
                case_dir,
                "solution parameter metadata",
                f"{mode} output must not contain {sorted(present_parameter_keys)}",
            )
        if parameter_seed != -1:
            raise _error(
                case_dir,
                "solution.parameter_seed",
                f"{mode} output requires -1, got {parameter_seed}",
            )
        if mode == "state_file":
            path_value = initial_condition.get("path")
            if not isinstance(path_value, str) or not path_value:
                raise _error(
                    case_dir,
                    "config.initial_condition.path",
                    "must be a nonempty path string",
                )
            summary_path = summary_initial_condition.get("path")
            if not isinstance(summary_path, str) or not summary_path:
                raise _error(
                    case_dir,
                    "summary.initial_condition.path",
                    "must record the historical nonempty path",
                )
            if "array_key" not in summary_initial_condition:
                raise _error(
                    case_dir,
                    "summary.initial_condition.array_key",
                    "missing value",
                )
            array_key = summary_initial_condition["array_key"]
            if array_key is not None and not isinstance(array_key, str):
                raise _error(
                    case_dir,
                    "summary.initial_condition.array_key",
                    "must be null or a string",
                )
            state_suffix = Path(path_value).suffix.lower()
            if state_suffix not in {".npy", ".npz"}:
                raise _error(
                    case_dir,
                    "config.initial_condition.path",
                    "state_file mode requires an NPY or NPZ path",
                )
            if state_suffix == ".npy" and array_key is not None:
                raise _error(
                    case_dir,
                    "summary.initial_condition.array_key",
                    "NPY state files require a null array key",
                )
            if state_suffix == ".npz" and (
                not isinstance(array_key, str)
            ):
                raise _error(
                    case_dir,
                    "summary.initial_condition.array_key",
                    "NPZ state files require a resolved string array key",
                )
            configured_key = initial_condition.get("array_key")
            if (
                state_suffix == ".npz"
                and configured_key is not None
                and array_key != str(configured_key)
            ):
                raise _error(
                    case_dir,
                    "summary.initial_condition.array_key",
                    f"expected {str(configured_key)!r}, got {array_key!r}",
                )
        return None, None, None, None

    if "parameter_representation" not in solution_keys:
        raise _error(
            case_dir,
            "solution.parameter_representation",
            "missing value for parameterized initial condition",
        )
    representation = _string_scalar(
        solution, "parameter_representation", case_dir
    )
    if representation not in {"coordinates", "mu"}:
        raise _error(
            case_dir,
            "solution.parameter_representation",
            f"unsupported representation {representation!r}",
        )
    if "mu" not in solution_keys:
        raise _error(case_dir, "solution.mu", "missing parameter array")

    arrays: dict[str, np.ndarray] = {
        "mu": _numeric_array(solution, "mu", case_dir)
    }
    coordinate_names = {"gamma", "xi", "eta"}
    if representation == "coordinates":
        missing_coordinates = sorted(coordinate_names - solution_keys)
        if missing_coordinates:
            raise _error(
                case_dir,
                "solution parameter metadata",
                f"coordinates representation is missing {missing_coordinates}",
            )
        arrays["gamma"] = _numeric_array(solution, "gamma", case_dir)
        arrays["xi"] = _parameter_integer_array(solution, "xi", case_dir)
        arrays["eta"] = _parameter_integer_array(solution, "eta", case_dir)
    else:
        unexpected_coordinates = sorted(coordinate_names.intersection(solution_keys))
        if unexpected_coordinates:
            raise _error(
                case_dir,
                "solution parameter metadata",
                f"mu representation cannot contain {unexpected_coordinates}",
            )

    try:
        parameters = InitialConditionParameters.from_npz_arrays(arrays)
    except (TypeError, ValueError) as exc:
        raise _error(case_dir, "solution parameter arrays", str(exc)) from exc
    if parameters.representation != representation:
        raise _error(
            case_dir,
            "solution.parameter_representation",
            f"reconstructed {parameters.representation!r}, stored {representation!r}",
        )
    if parameters.nsub != layout.subdomains.nsub:
        raise _error(
            case_dir,
            "solution.mu",
            f"parameter count {parameters.nsub} does not equal nsub "
            f"{layout.subdomains.nsub}",
        )

    source = initial_condition.get("source")
    if not isinstance(source, str) or source not in {"sample", "explicit"}:
        raise _error(
            case_dir,
            "config.initial_condition.source",
            f"unsupported source {source!r}",
        )
    _require_value(
        summary_initial_condition,
        "source",
        source,
        case_dir,
        "summary.initial_condition",
    )
    _require_value(
        summary_initial_condition,
        "representation",
        representation,
        case_dir,
        "summary.initial_condition",
    )
    parameter_hash = parameters.parameter_hash()
    mu_hash = parameters.mu_hash()
    _require_value(
        summary_initial_condition,
        "parameter_hash",
        parameter_hash,
        case_dir,
        "summary.initial_condition",
    )
    _require_value(
        summary_initial_condition,
        "mu_hash",
        mu_hash,
        case_dir,
        "summary.initial_condition",
    )

    public_seed: int | None
    if source == "sample":
        try:
            configured_seed = require_nonnegative_integer(
                initial_condition["seed"], "initial_condition.seed"
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise _error(
                case_dir, "config.initial_condition.seed", str(exc)
            ) from exc
        if representation != "coordinates":
            raise _error(
                case_dir,
                "solution.parameter_representation",
                "sample source requires coordinates representation",
            )
        if parameter_seed != configured_seed:
            raise _error(
                case_dir,
                "solution.parameter_seed",
                f"expected {configured_seed}, got {parameter_seed}",
            )
        _require_value(
            summary_initial_condition,
            "seed",
            configured_seed,
            case_dir,
            "summary.initial_condition",
        )
        _require_value(
            summary_initial_condition,
            "seed_namespace",
            ["fom_initial_condition", case_id],
            case_dir,
            "summary.initial_condition",
        )
        public_seed = configured_seed
    else:
        if parameter_seed != -1:
            raise _error(
                case_dir,
                "solution.parameter_seed",
                f"explicit source requires -1, got {parameter_seed}",
            )
        expected_parameters = _explicit_config_parameters(
            initial_condition, representation, case_dir
        )
        if expected_parameters.parameter_hash() != parameter_hash:
            raise _error(
                case_dir,
                "solution parameter arrays",
                "do not match explicit config parameters",
            )
        public_seed = None

    reconstructed = parameterized_sinusoid_state(
        layout.subdomains, parameters
    )
    if not np.allclose(
        reconstructed,
        initial_state,
        rtol=0.0,
        atol=_PARAMETERIZED_INITIAL_STATE_ATOL,
    ):
        raise _error(
            case_dir,
            "solution.initial_state",
            "does not match reconstructed parameterized initial condition",
        )
    validated_representation: ParameterRepresentation
    if representation == "coordinates":
        validated_representation = "coordinates"
    else:
        validated_representation = "mu"
    return parameter_hash, mu_hash, public_seed, validated_representation


def _load_solution(
    solution_path: Path,
    config_sha256: str,
    case_id: str,
    layout: TrainingLayout,
    time_config: TimeConfig,
    initial_condition: Mapping[str, Any],
    summary: Mapping[str, Any],
    config_document: Mapping[str, Any],
    boundary: BoundaryConfig,
    physics: PhysicsConfig,
    numerics: NumericsConfig,
    case_dir: Path,
) -> tuple[
    Float64Vector,
    Float64Matrix,
    Float64Vector,
    str | None,
    str | None,
    int | None,
    ParameterRepresentation | None,
]:
    try:
        solution_archive = np.load(solution_path, allow_pickle=False)
    except (BadZipFile, EOFError, OSError, TypeError, ValueError) as exc:
        raise _error(case_dir, "solution.npz", str(exc)) from exc
    if not isinstance(solution_archive, np.lib.npyio.NpzFile):
        raise _error(
            case_dir,
            "solution.npz",
            "must be an NPZ archive",
        )
    with solution_archive as solution:
        solution_keys = set(solution.files)
        dd_markers = sorted(_DD_SOLUTION_MARKERS.intersection(solution_keys))
        if dd_markers:
            raise _error(
                case_dir,
                "solution",
                f"DD-only markers are forbidden: {dd_markers}",
            )
        missing = sorted(_REQUIRED_SOLUTION_KEYS - solution_keys)
        if missing:
            raise _error(
                case_dir,
                "solution",
                f"missing required keys: {missing}",
            )

        status = _string_scalar(solution, "status", case_dir)
        failed_step = _integer_scalar(solution, "failed_step", case_dir)
        failure_reason = _string_scalar(solution, "failure_reason", case_dir)
        stored_case_id = _string_scalar(solution, "case_id", case_dir)
        stored_config_sha256 = _string_scalar(
            solution, "config_sha256", case_dir
        )
        parameter_seed = _integer_scalar(
            solution, "parameter_seed", case_dir
        )
        if status != "completed":
            raise _error(
                case_dir,
                "solution.status",
                f"expected 'completed', got {status!r}",
            )
        if failed_step != -1:
            raise _error(
                case_dir,
                "solution.failed_step",
                f"completed output requires -1, got {failed_step}",
            )
        if failure_reason != "":
            raise _error(
                case_dir,
                "solution.failure_reason",
                f"completed output requires an empty string, got {failure_reason!r}",
            )
        if stored_case_id != case_id:
            raise _error(
                case_dir,
                "solution.case_id",
                f"expected {case_id!r}, got {stored_case_id!r}",
            )
        if stored_config_sha256 != config_sha256:
            raise _error(
                case_dir,
                "solution.config_sha256",
                f"expected {config_sha256}, got {stored_config_sha256}",
            )

        times = _numeric_array(solution, "times", case_dir)
        requested_times = _numeric_array(
            solution, "requested_times", case_dir
        )
        states = _numeric_array(solution, "states", case_dir)
        initial_state = _numeric_array(
            solution, "initial_state", case_dir
        )

        if times.ndim != 1 or times.size == 0:
            raise _error(
                case_dir,
                "solution.times",
                f"must have nonempty shape (T,), got {times.shape}",
            )
        if requested_times.ndim != 1 or requested_times.size == 0:
            raise _error(
                case_dir,
                "solution.requested_times",
                f"must have nonempty shape (T,), got {requested_times.shape}",
            )
        if np.any(np.diff(times) <= 0.0):
            raise _error(
                case_dir,
                "solution.times",
                "must be strictly increasing",
            )
        if times[0] != time_config.t0:
            raise _error(
                case_dir,
                "solution.times[0]",
                f"expected {time_config.t0}, got {times[0]}",
            )
        if times[-1] != time_config.T:
            raise _error(
                case_dir,
                "solution.times[-1]",
                f"expected {time_config.T}, got {times[-1]}",
            )
        if not np.array_equal(requested_times, time_config.times):
            raise _error(
                case_dir,
                "solution.requested_times",
                "does not exactly match TimeConfig.times",
            )
        if not np.array_equal(times, requested_times):
            raise _error(
                case_dir,
                "solution.times",
                "completed output must equal requested_times exactly",
            )

        state_size = layout.state_layout.state_size
        expected_state_shape = (times.size, state_size)
        if states.ndim != 2 or states.shape != expected_state_shape:
            raise _error(
                case_dir,
                "solution.states",
                f"expected shape {expected_state_shape}, got {states.shape}",
            )
        if initial_state.ndim != 1 or initial_state.shape != (state_size,):
            raise _error(
                case_dir,
                "solution.initial_state",
                f"expected shape ({state_size},), got {initial_state.shape}",
            )
        if not np.array_equal(states[0], initial_state):
            raise _error(
                case_dir,
                "solution.states[0]",
                "does not exactly match initial_state",
            )

        summary_initial_condition = _validate_summary(
            summary,
            config_document,
            config_sha256,
            case_id,
            layout,
            boundary,
            physics,
            numerics,
            time_config,
            int(times.size),
            case_dir,
        )
        (
            parameter_hash,
            mu_hash,
            public_seed,
            representation,
        ) = _validate_parameter_provenance(
            solution,
            solution_keys,
            initial_condition,
            summary_initial_condition,
            parameter_seed,
            initial_state,
            layout,
            case_id,
            case_dir,
        )

    # ``_numeric_array`` already returns independent C-contiguous float64
    # arrays.  Re-copying the trajectory here doubles the peak allocation for
    # every loaded case without strengthening the ownership contract.
    times.setflags(write=False)
    states.setflags(write=False)
    initial_state.setflags(write=False)
    return (
        times,
        states,
        initial_state,
        parameter_hash,
        mu_hash,
        public_seed,
        representation,
    )


def load_fom_case(case_dir: str | Path) -> FOMCaseData:
    """Load and validate one completed, portable Burgers FOM case."""

    resolved_case_dir = Path(case_dir).expanduser().resolve()
    required_paths = {
        "config.json": resolved_case_dir / "config.json",
        "solution.npz": resolved_case_dir / "solution.npz",
        "summary.json": resolved_case_dir / "summary.json",
    }
    for filename, path in required_paths.items():
        if not path.is_file():
            raise _error(
                resolved_case_dir,
                filename,
                "required regular file is missing",
            )

    config_path = required_paths["config.json"]
    config_document = _read_object(
        config_path, resolved_case_dir, "config.json"
    )
    summary = _read_object(
        required_paths["summary.json"], resolved_case_dir, "summary.json"
    )
    try:
        config_sha256 = sha256_file(config_path)
    except OSError as exc:
        raise _error(
            resolved_case_dir, "config.json SHA-256", str(exc)
        ) from exc
    (
        case_id,
        layout,
        boundary,
        physics,
        numerics,
        time_config,
        initial_condition,
    ) = _construct_config_contract(
        config_document, config_path, resolved_case_dir
    )
    (
        times,
        states,
        initial_state,
        parameter_hash,
        mu_hash,
        parameter_seed,
        parameter_representation,
    ) = _load_solution(
        required_paths["solution.npz"],
        config_sha256,
        case_id,
        layout,
        time_config,
        initial_condition,
        summary,
        config_document,
        boundary,
        physics,
        numerics,
        resolved_case_dir,
    )
    return FOMCaseData(
        case_dir=resolved_case_dir,
        case_id=case_id,
        times=times,
        states=states,
        initial_state=initial_state,
        config_sha256=config_sha256,
        parameter_hash=parameter_hash,
        mu_hash=mu_hash,
        layout=layout,
        parameter_seed=parameter_seed,
        parameter_representation=parameter_representation,
    )


def _validate_field(field: str) -> Field:
    if not isinstance(field, str) or field not in {"u", "v"}:
        raise ValueError(f"field must be 'u' or 'v', got {field!r}")
    return field  # type: ignore[return-value]


def collect_case_field_samples(
    case: FOMCaseData,
    field: Literal["u", "v"],
) -> Float64Matrix:
    """Collect one case in ``sid -> time`` order as ``(T*nsub,N_local)``."""

    selected_field = _validate_field(field)
    if not isinstance(case, FOMCaseData):
        raise TypeError("case must be FOMCaseData")
    states = case.states
    state_layout = case.layout.state_layout
    subdomains = case.layout.subdomains
    if not isinstance(states, np.ndarray) or states.dtype != np.float64:
        raise TypeError("case.states must be a float64 NumPy array")
    expected_shape = (case.times.size, state_layout.state_size)
    if states.ndim != 2 or states.shape != expected_shape:
        raise ValueError(
            f"{case.case_dir}: case.states must have shape {expected_shape}, "
            f"got {states.shape}"
        )
    if not np.all(np.isfinite(states)):
        raise ValueError(f"{case.case_dir}: case.states contains nonfinite values")

    state_slice = (
        state_layout.u_slice
        if selected_field == "u"
        else state_layout.v_slice
    )
    field_global = states[:, state_slice]
    samples = np.empty(
        (case.times.size * subdomains.nsub, subdomains.N_local),
        dtype=np.float64,
        order="C",
    )
    for sid in range(subdomains.nsub):
        rows = subdomains.owned_global_indices(sid)
        block = field_global[:, rows]
        if block.shape != (case.times.size, subdomains.N_local):
            raise ValueError(
                f"{case.case_dir}: sid {sid} field block has shape "
                f"{block.shape}, expected "
                f"({case.times.size}, {subdomains.N_local})"
            )
        start = sid * case.times.size
        samples[start : start + case.times.size] = block
    expected_sample_shape = (
        case.times.size * subdomains.nsub,
        subdomains.N_local,
    )
    if samples.shape != expected_sample_shape:
        raise ValueError(
            f"{case.case_dir}: collected samples have shape {samples.shape}, "
            f"expected {expected_sample_shape}"
        )
    if not np.all(np.isfinite(samples)):
        raise ValueError(f"{case.case_dir}: collected samples are nonfinite")
    if np.shares_memory(samples, states):
        raise RuntimeError("collected samples unexpectedly alias case.states")
    return samples


def _layout_difference(
    first: TrainingLayout,
    other: TrainingLayout,
) -> str | None:
    grid_fields = ("x_min", "x_max", "y_min", "y_max", "Nx", "Ny")
    for field in grid_fields:
        if getattr(first.grid, field) != getattr(other.grid, field):
            return f"grid.{field}"

    subdomain_fields = (
        "nsub_x",
        "nsub_y",
        "nsub",
        "local_shape",
        "N_local",
    )
    for field in subdomain_fields:
        if getattr(first.subdomains, field) != getattr(other.subdomains, field):
            return f"subdomains.{field}"

    state_fields = ("Nx", "Ny", "field_shape", "state_size")
    for field in state_fields:
        if getattr(first.state_layout, field) != getattr(
            other.state_layout, field
        ):
            return f"state_layout.{field}"
    if first.state_layout.to_canonical_dict() != (
        other.state_layout.to_canonical_dict()
    ):
        return "state_layout.ordering"
    if first.subdomains.to_canonical_dict() != (
        other.subdomains.to_canonical_dict()
    ):
        return "subdomains.ordering"
    return None


def collect_field_samples(
    case_dirs: Sequence[str | Path],
    field: Literal["u", "v"],
) -> tuple[TrainingLayout, Float64Matrix]:
    """Collect ordered cases as ``case -> sid -> time`` float64 samples."""

    selected_field = _validate_field(field)
    if isinstance(case_dirs, (str, bytes, Path)) or not isinstance(
        case_dirs, Sequence
    ):
        raise TypeError("case_dirs must be a sequence of case paths")
    if len(case_dirs) == 0:
        raise ValueError("case_dirs must contain at least one case")

    resolved_paths: list[Path] = []
    for value in case_dirs:
        resolved_paths.append(Path(value).expanduser().resolve())
    if len(resolved_paths) != len(set(resolved_paths)):
        duplicates = sorted(
            path.as_posix()
            for path in set(resolved_paths)
            if resolved_paths.count(path) > 1
        )
        raise ValueError(f"duplicate resolved case paths: {duplicates}")

    cases: list[FOMCaseData] = []
    case_ids: dict[str, Path] = {}
    for path in resolved_paths:
        case = load_fom_case(path)
        if case.case_id in case_ids:
            raise ValueError(
                f"duplicate case ID {case.case_id!r}: "
                f"{case_ids[case.case_id]} and {case.case_dir}"
            )
        case_ids[case.case_id] = case.case_dir
        cases.append(case)

    first_case = cases[0]
    first_layout = first_case.layout
    case_samples: list[np.ndarray] = []
    for case in cases:
        mismatch = _layout_difference(first_layout, case.layout)
        if mismatch is not None:
            raise ValueError(
                f"layout mismatch ({mismatch}) between first case "
                f"{first_case.case_dir} and {case.case_dir}"
            )
        case_samples.append(
            collect_case_field_samples(case, selected_field)
        )

    samples = np.concatenate(case_samples, axis=0)
    samples = np.array(samples, dtype=np.float64, order="C", copy=True)
    expected_rows = sum(
        case.times.size * first_layout.subdomains.nsub for case in cases
    )
    expected_shape = (expected_rows, first_layout.subdomains.N_local)
    if samples.shape != expected_shape:
        raise ValueError(
            f"collected samples have shape {samples.shape}, expected "
            f"{expected_shape}"
        )
    if not np.all(np.isfinite(samples)):
        raise ValueError("collected samples contain nonfinite values")
    return first_layout, samples


__all__ = [
    "FOMCaseData",
    "TrainingLayout",
    "collect_case_field_samples",
    "collect_field_samples",
    "list_case_dirs",
    "load_fom_case",
]
