#!/usr/bin/env python3
"""Compare one completed FOM trajectory with one completed DD-ROM trajectory."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence
import zipfile

import numpy as np
import numpy.typing as npt


REPOSITORY_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ddom_burgers.execution_utils import write_npz_atomic
from ddom_burgers.fom.diagnostics import state_error_metrics
from ddom_burgers.grid import CellCenteredGrid
from ddom_burgers.indexing import StateLayout
from ddom_burgers.metadata import read_json, write_json_atomic


SPEEDUP_DEFINITION = "FOM seconds / DD-ROM seconds"
_RUNTIME_KINDS = ("identity", "pod", "ae")
_SOLUTION_FIELDS = (
    "times",
    "requested_times",
    "states",
    "initial_state",
    "status",
    "case_id",
)
_METRIC_NAMES = (
    "u_l2_abs",
    "u_l2_rel",
    "u_linf_abs",
    "u_linf_rel",
    "v_l2_abs",
    "v_l2_rel",
    "v_linf_abs",
    "v_linf_rel",
    "state_l2_abs",
    "state_l2_rel",
    "state_linf_abs",
    "state_linf_rel",
)


class ComparisonInputError(ValueError):
    """An invalid comparison configuration or incompatible input pair."""


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ComparisonInputError(f"{name} must be a JSON object")
    return value


def _require_fields(
    value: Mapping[str, Any],
    fields: Sequence[str],
    name: str,
) -> None:
    missing = [field for field in fields if field not in value]
    if missing:
        raise ComparisonInputError(f"{name} is missing required fields: {missing}")


def _nonempty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ComparisonInputError(f"{name} must be a nonempty string")
    return value


def _scalar_string(value: npt.ArrayLike, name: str) -> str:
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind == "O":
        raise ComparisonInputError(f"{name} must be a non-object scalar")
    result = array.item()
    return _nonempty_string(result, name)


def _finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(
        value,
        (int, float, np.integer, np.floating),
    ):
        raise ComparisonInputError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ComparisonInputError(f"{name} must be a finite number")
    return result


def _resolve_path(directory: Path, value: Any, name: str) -> Path:
    configured = _nonempty_string(value, name)
    path = Path(configured).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (directory / path).resolve()


def _load_json(path: Path, name: str) -> Mapping[str, Any]:
    if not path.is_file():
        raise ComparisonInputError(f"{name} must be a regular file: {path}")
    try:
        value = read_json(path)
        json.dumps(value, allow_nan=False)
    except (OSError, UnicodeError, TypeError, ValueError) as exc:
        raise ComparisonInputError(f"cannot read {name}: {exc}") from exc
    return _mapping(value, name)


def _load_solution(path: Path, name: str) -> dict[str, np.ndarray]:
    if not path.is_file():
        raise ComparisonInputError(f"{name} must be a regular file: {path}")
    try:
        loaded = np.load(path, allow_pickle=False)
        if not isinstance(loaded, np.lib.npyio.NpzFile):
            raise ComparisonInputError(f"{name} must be an NPZ archive")
        with loaded as archive:
            arrays = {
                key: np.asarray(archive[key]).copy() for key in archive.files
            }
    except ComparisonInputError:
        raise
    except (EOFError, OSError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        raise ComparisonInputError(f"cannot read {name}: {exc}") from exc

    _require_fields(arrays, _SOLUTION_FIELDS, name)
    return arrays


def _numeric_array(
    value: npt.ArrayLike,
    name: str,
    *,
    dimensions: int,
) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf" or array.ndim != dimensions:
        raise ComparisonInputError(
            f"{name} must be a {dimensions}-dimensional real numeric array"
        )
    if not np.all(np.isfinite(array)):
        raise ComparisonInputError(f"{name} must contain only finite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _validate_run_pair(
    fom_solution: Mapping[str, np.ndarray],
    fom_summary: Mapping[str, Any],
    ddrom_solution: Mapping[str, np.ndarray],
    ddrom_summary: Mapping[str, Any],
) -> dict[str, Any]:
    runs: dict[str, dict[str, Any]] = {}
    for label, solution, summary in (
        ("FOM", fom_solution, fom_summary),
        ("DD-ROM", ddrom_solution, ddrom_summary),
    ):
        _require_fields(solution, _SOLUTION_FIELDS, f"{label} solution")
        solution_status = _scalar_string(solution["status"], f"{label} status")
        if solution_status != "completed" or summary.get("status") != "completed":
            raise ComparisonInputError(
                f"{label} solution and summary status must be completed"
            )
        solution_case = _scalar_string(solution["case_id"], f"{label} case_id")
        summary_case = _mapping(summary.get("case"), f"{label} summary.case")
        summary_case_id = _nonempty_string(
            summary_case.get("id"),
            f"{label} summary.case.id",
        )
        if solution_case != summary_case_id:
            raise ComparisonInputError(
                f"{label} solution case_id must equal summary.case.id"
            )
        times = _numeric_array(solution["times"], f"{label} times", dimensions=1)
        requested = _numeric_array(
            solution["requested_times"], f"{label} requested_times", dimensions=1
        )
        states = _numeric_array(solution["states"], f"{label} states", dimensions=2)
        initial = _numeric_array(
            solution["initial_state"], f"{label} initial_state", dimensions=1
        )
        if times.size == 0 or np.any(np.diff(times) <= 0.0):
            raise ComparisonInputError(
                f"{label} times must be nonempty and strictly increasing"
            )
        if not np.array_equal(times, requested):
            raise ComparisonInputError(
                f"completed {label} times must equal requested_times"
            )
        if states.shape[0] != times.size:
            raise ComparisonInputError(f"{label} states and times have incompatible shapes")
        if not np.array_equal(initial, states[0]):
            raise ComparisonInputError(f"{label} initial_state must equal states[0]")
        runs[label] = {
            "case_id": solution_case,
            "times": times,
            "requested_times": requested,
            "states": states,
            "initial_state": initial,
        }

    fom_run = runs["FOM"]
    ddrom_run = runs["DD-ROM"]
    if fom_run["case_id"] != ddrom_run["case_id"]:
        raise ComparisonInputError("FOM and DD-ROM simulation case IDs must match")
    for name in ("times", "requested_times", "initial_state"):
        if not np.array_equal(fom_run[name], ddrom_run[name]):
            raise ComparisonInputError(f"FOM and DD-ROM {name} must match exactly")
    fom_states = fom_run["states"]
    ddrom_states = ddrom_run["states"]
    if fom_states.shape != ddrom_states.shape:
        raise ComparisonInputError("FOM and DD-ROM state shapes must match")

    matching_sections: dict[str, Mapping[str, Any]] = {}
    for section in ("grid", "decomposition", "boundary", "physics", "time"):
        fom_record = _mapping(
            fom_summary.get(section), f"FOM summary.{section}"
        )
        ddrom_record = _mapping(
            ddrom_summary.get(section), f"DD-ROM summary.{section}"
        )
        if fom_record != ddrom_record:
            raise ComparisonInputError(f"FOM and DD-ROM {section} must match")
        matching_sections[section] = fom_record
    grid_record = matching_sections["grid"]
    _require_fields(
        grid_record,
        (
            "x_min", "x_max", "y_min", "y_max", "Nx", "Ny",
            "state_size", "state_ordering", "scalar_ordering",
        ),
        "FOM summary.grid",
    )
    for field in ("Nx", "Ny", "state_size"):
        value = grid_record[field]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ComparisonInputError(f"grid.{field} must be a positive integer")
    try:
        grid = CellCenteredGrid(
            x_min=_finite_number(grid_record["x_min"], "grid.x_min"),
            x_max=_finite_number(grid_record["x_max"], "grid.x_max"),
            y_min=_finite_number(grid_record["y_min"], "grid.y_min"),
            y_max=_finite_number(grid_record["y_max"], "grid.y_max"),
            Nx=grid_record["Nx"],
            Ny=grid_record["Ny"],
        )
    except (TypeError, ValueError) as exc:
        raise ComparisonInputError(f"invalid grid: {exc}") from exc
    if grid_record["state_ordering"] != "component-major_[u;v]":
        raise ComparisonInputError("grid.state_ordering is not canonical")
    if grid_record["scalar_ordering"] != "x-fast_C-order":
        raise ComparisonInputError("grid.scalar_ordering is not canonical")
    if grid_record["state_size"] != 2 * grid.N:
        raise ComparisonInputError("grid.state_size is inconsistent with Nx and Ny")
    if fom_states.shape[1] != grid_record["state_size"]:
        raise ComparisonInputError("states do not match grid.state_size")
    fom_initial_condition = _mapping(
        fom_summary.get("initial_condition"), "FOM summary.initial_condition"
    )
    ddrom_initial_condition = _mapping(
        ddrom_summary.get("initial_condition"), "DD-ROM summary.initial_condition"
    )
    mode = fom_initial_condition.get("mode")
    if mode != ddrom_initial_condition.get("mode"):
        raise ComparisonInputError(
            "FOM and DD-ROM initial_condition.mode must match"
        )
    if mode != "state_file" and fom_initial_condition != ddrom_initial_condition:
        raise ComparisonInputError(
            "FOM and DD-ROM initial-condition metadata must match"
        )

    _require_fields(ddrom_solution, ("manifold_kind",), "DD-ROM solution")
    manifold_kind = _scalar_string(
        ddrom_solution["manifold_kind"],
        "DD-ROM manifold_kind",
    )
    if manifold_kind not in _RUNTIME_KINDS:
        raise ComparisonInputError(
            "DD-ROM manifold_kind must be identity, pod, or ae"
        )
    manifold = _mapping(ddrom_summary.get("manifold"), "DD-ROM summary.manifold")
    if manifold.get("kind") != manifold_kind:
        raise ComparisonInputError(
            "DD-ROM solution and summary manifold kinds must match"
        )
    return {
        "case_id": fom_run["case_id"],
        "times": fom_run["times"],
        "fom_states": fom_states,
        "ddrom_states": ddrom_states,
        "grid_object": grid,
        "manifold_kind": manifold_kind,
    }


def _metric_history(
    grid: CellCenteredGrid,
    ddrom_states: np.ndarray,
    fom_states: np.ndarray,
) -> dict[str, np.ndarray]:
    history = {
        name: np.empty(fom_states.shape[0], dtype=np.float64)
        for name in _METRIC_NAMES
    }
    for time_index in range(fom_states.shape[0]):
        metrics = state_error_metrics(
            grid,
            ddrom_states[time_index],
            fom_states[time_index],
        )
        for name in _METRIC_NAMES:
            history[name][time_index] = metrics[name]
    for name, values in history.items():
        if not np.all(np.isfinite(values)):
            raise ComparisonInputError(f"computed metric {name} is not finite")
    return history


def _space_time_metrics(
    grid: CellCenteredGrid,
    ddrom_states: np.ndarray,
    fom_states: np.ndarray,
) -> dict[str, float]:
    layout = StateLayout(Nx=grid.Nx, Ny=grid.Ny)
    area = grid.dx * grid.dy
    tiny = np.finfo(np.float64).tiny
    snapshot_count = fom_states.shape[0]
    u_error_sums = np.empty(snapshot_count, dtype=np.float64)
    v_error_sums = np.empty(snapshot_count, dtype=np.float64)
    u_reference_sums = np.empty(snapshot_count, dtype=np.float64)
    v_reference_sums = np.empty(snapshot_count, dtype=np.float64)
    u_linf_abs = 0.0
    v_linf_abs = 0.0
    state_linf_abs = 0.0
    state_linf_reference = 0.0

    # Sum over stored snapshots without time-step weighting. Only one snapshot
    # of error fields is needed, even when the full trajectory is very large.
    for time_index in range(snapshot_count):
        difference = ddrom_states[time_index] - fom_states[time_index]
        du = difference[layout.u_slice]
        dv = difference[layout.v_slice]
        fom_u = fom_states[time_index, layout.u_slice]
        fom_v = fom_states[time_index, layout.v_slice]
        du_squared = du * du
        dv_squared = dv * dv
        fom_u_squared = fom_u * fom_u
        fom_v_squared = fom_v * fom_v
        u_error_sums[time_index] = np.sum(du_squared)
        v_error_sums[time_index] = np.sum(dv_squared)
        u_reference_sums[time_index] = np.sum(fom_u_squared)
        v_reference_sums[time_index] = np.sum(fom_v_squared)
        u_linf_abs = max(u_linf_abs, float(np.max(np.abs(du))))
        v_linf_abs = max(v_linf_abs, float(np.max(np.abs(dv))))
        state_linf_abs = max(
            state_linf_abs,
            float(np.max(np.sqrt(du_squared + dv_squared))),
        )
        state_linf_reference = max(
            state_linf_reference,
            float(np.max(np.sqrt(fom_u_squared + fom_v_squared))),
        )

    u_squared_sum = float(np.sum(u_error_sums))
    v_squared_sum = float(np.sum(v_error_sums))
    fom_u_squared_sum = float(np.sum(u_reference_sums))
    fom_v_squared_sum = float(np.sum(v_reference_sums))
    u_abs = float(np.sqrt(area * u_squared_sum))
    v_abs = float(np.sqrt(area * v_squared_sum))
    state_abs = float(np.sqrt(area * (u_squared_sum + v_squared_sum)))
    u_reference = float(np.sqrt(area * fom_u_squared_sum))
    v_reference = float(np.sqrt(area * fom_v_squared_sum))
    state_reference = float(
        np.sqrt(area * (fom_u_squared_sum + fom_v_squared_sum))
    )
    result = {
        "u_space_time_l2_abs": u_abs,
        "u_space_time_l2_rel": u_abs / max(u_reference, tiny),
        "v_space_time_l2_abs": v_abs,
        "v_space_time_l2_rel": v_abs / max(v_reference, tiny),
        "state_space_time_l2_abs": state_abs,
        "state_space_time_l2_rel": state_abs / max(state_reference, tiny),
        "u_space_time_linf_abs": u_linf_abs,
        "v_space_time_linf_abs": v_linf_abs,
        "state_space_time_linf_abs": state_linf_abs,
        "state_space_time_linf_rel": (
            state_linf_abs / max(state_linf_reference, tiny)
        ),
    }
    if not all(math.isfinite(value) for value in result.values()):
        raise ComparisonInputError("computed space-time metrics are not finite")
    return result


def _timing_record(
    fom_timing: Mapping[str, Any],
    ddrom_timing: Mapping[str, Any],
    key: str,
    *,
    required_positive: bool,
) -> dict[str, Any]:
    unavailable: list[str] = []
    values: dict[str, float | None] = {}
    for run_name, timing in (("FOM", fom_timing), ("DD-ROM", ddrom_timing)):
        if key not in timing:
            if required_positive:
                raise ComparisonInputError(f"{run_name} timing.{key} is required")
            values[run_name] = None
            unavailable.append(f"{run_name} timing.{key} is unavailable")
            continue
        seconds = _finite_number(timing[key], f"{run_name} timing.{key}")
        if seconds < 0.0 or (required_positive and seconds == 0.0):
            qualifier = "positive" if required_positive else "nonnegative"
            raise ComparisonInputError(
                f"{run_name} timing.{key} must be {qualifier}"
            )
        values[run_name] = seconds
        if seconds == 0.0:
            unavailable.append(f"{run_name} timing.{key} is zero")

    speedup: float | None = None
    if not unavailable:
        fom_seconds = values["FOM"]
        ddrom_seconds = values["DD-ROM"]
        assert fom_seconds is not None and ddrom_seconds is not None
        ratio = fom_seconds / ddrom_seconds
        if math.isfinite(ratio):
            speedup = ratio
        elif required_positive:
            raise ComparisonInputError(
                f"FOM/DD-ROM timing.{key} ratio is not finite"
            )
        else:
            unavailable.append("the FOM/DD-ROM timing ratio is not finite")
    record = {
        "fom_seconds": values["FOM"],
        "ddrom_seconds": values["DD-ROM"],
        "speedup": speedup,
    }
    if not required_positive:
        record["unavailable_reason"] = (
            None if not unavailable else "; ".join(unavailable)
        )
    return record


def _timing_comparison(
    fom_summary: Mapping[str, Any],
    ddrom_summary: Mapping[str, Any],
) -> dict[str, Any]:
    fom_timing = _mapping(fom_summary.get("timing"), "FOM summary.timing")
    ddrom_timing = _mapping(
        ddrom_summary.get("timing"),
        "DD-ROM summary.timing",
    )
    run_all = _timing_record(
        fom_timing,
        ddrom_timing,
        "run_wall_seconds",
        required_positive=True,
    )
    phases: dict[str, dict[str, Any]] = {}
    for output_name, input_name in (
        ("total_assemble", "total_assemble_seconds"),
        ("total_linear_solve", "total_linear_solve_seconds"),
    ):
        phases[output_name] = _timing_record(
            fom_timing,
            ddrom_timing,
            input_name,
            required_positive=False,
        )
    return {
        "speedup_definition": SPEEDUP_DEFINITION,
        "run_all": run_all,
        **phases,
    }


def compute_comparison(
    fom_solution: Mapping[str, np.ndarray],
    fom_summary: Mapping[str, Any],
    ddrom_solution: Mapping[str, np.ndarray],
    ddrom_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate original runs and compute their small comparison metrics.

    No files are written, and the result does not retain trajectory states or
    error fields. Callers can release the solution arrays after this returns.
    """
    matched = _validate_run_pair(
        fom_solution,
        fom_summary,
        ddrom_solution,
        ddrom_summary,
    )
    timing = _timing_comparison(fom_summary, ddrom_summary)
    times = matched["times"]
    grid = matched["grid_object"]
    fom_states = matched["fom_states"]
    ddrom_states = matched["ddrom_states"]
    history = _metric_history(grid, ddrom_states, fom_states)
    space_time = _space_time_metrics(grid, ddrom_states, fom_states)
    final: dict[str, float] = {}
    maximum_over_time: dict[str, float] = {}
    for name, values in history.items():
        final[name] = float(values[-1])
        maximum_over_time[name] = float(np.max(values))
    return {
        "times": times,
        "history": history,
        "final": final,
        "maximum_over_time": maximum_over_time,
        "space_time": space_time,
        "timing": timing,
        "case_id": matched["case_id"],
        "manifold_kind": matched["manifold_kind"],
        "grid_object": grid,
    }


def compare_from_config(config_path: str | Path) -> dict[str, Any]:
    source = Path(config_path).expanduser().resolve()
    if source.suffix.lower() != ".json":
        raise ComparisonInputError(
            "the comparison configuration must be a .json file"
        )
    document = _load_json(source, "comparison configuration")
    _require_fields(document, ("case", "input", "output"), "comparison")

    case = _mapping(document["case"], "comparison.case")
    comparison_case_id = _nonempty_string(case.get("id"), "case.id")
    description = case.get("description", "")
    if not isinstance(description, str):
        raise ComparisonInputError("case.description must be a string")

    input_config = _mapping(document["input"], "comparison.input")
    input_fields = (
        "fom_solution_path",
        "fom_summary_path",
        "ddrom_solution_path",
        "ddrom_summary_path",
    )
    _require_fields(input_config, input_fields, "comparison.input")
    resolved_paths: dict[str, Path] = {}
    for field in input_fields:
        configured = _nonempty_string(input_config[field], f"input.{field}")
        path = Path(configured).expanduser()
        resolved_paths[field] = (
            path.resolve()
            if path.is_absolute()
            else (source.parent / path).resolve()
        )

    output = _mapping(document["output"], "comparison.output")
    _require_fields(
        output,
        ("directory", "comparison_file", "summary_file"),
        "comparison.output",
    )
    if output["comparison_file"] != "comparison.npz":
        raise ComparisonInputError("output.comparison_file must be comparison.npz")
    if output["summary_file"] != "summary.json":
        raise ComparisonInputError("output.summary_file must be summary.json")
    output_directory = _resolve_path(
        source.parent,
        output["directory"],
        "output.directory",
    )
    comparison_path = output_directory / "comparison.npz"
    summary_path = output_directory / "summary.json"
    protected_paths = {source, *resolved_paths.values()}
    if comparison_path in protected_paths or summary_path in protected_paths:
        raise ComparisonInputError("comparison outputs must not overwrite inputs")

    fom_solution = _load_solution(resolved_paths["fom_solution_path"], "FOM solution")
    fom_summary = _load_json(resolved_paths["fom_summary_path"], "FOM summary")
    ddrom_solution = _load_solution(
        resolved_paths["ddrom_solution_path"], "DD-ROM solution"
    )
    ddrom_summary = _load_json(
        resolved_paths["ddrom_summary_path"], "DD-ROM summary"
    )
    computed = compute_comparison(
        fom_solution,
        fom_summary,
        ddrom_solution,
        ddrom_summary,
    )
    fom_states = np.ascontiguousarray(fom_solution["states"], dtype=np.float64)
    ddrom_states = np.ascontiguousarray(ddrom_solution["states"], dtype=np.float64)
    signed_errors = np.ascontiguousarray(ddrom_states - fom_states)
    absolute_errors = np.ascontiguousarray(np.abs(signed_errors))

    arrays: dict[str, npt.ArrayLike] = {
        "times": computed["times"],
        "fom_states": fom_states,
        "ddrom_states": ddrom_states,
        "signed_errors": signed_errors,
        "absolute_errors": absolute_errors,
        **computed["history"],
        **{
            name: np.asarray(value, dtype=np.float64)
            for name, value in computed["space_time"].items()
        },
        "case_id": np.asarray(computed["case_id"]),
        "comparison_case_id": np.asarray(comparison_case_id),
        "manifold_kind": np.asarray(computed["manifold_kind"]),
    }

    summary = {
        "status": "completed",
        "comparison_case": {
            "id": comparison_case_id,
            "description": description,
        },
        "simulation_case": {"id": computed["case_id"]},
        "manifold": {"kind": computed["manifold_kind"]},
        "final": computed["final"],
        "maximum_over_time": computed["maximum_over_time"],
        "space_time": computed["space_time"],
        "timing": computed["timing"],
        "output": {
            "directory": output_directory.as_posix(),
            "comparison": "comparison.npz",
            "summary": "summary.json",
        },
    }
    try:
        write_npz_atomic(comparison_path, arrays)
        write_json_atomic(summary_path, summary)
    except OSError as exc:
        raise ComparisonInputError(f"cannot write comparison outputs: {exc}") from exc
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    try:
        if len(arguments) != 1 or arguments[0].startswith("-"):
            raise ComparisonInputError(
                "usage: python compare_fom_ddrom.py path/to/comparison.json"
            )
        summary = compare_from_config(arguments[0])
    except ComparisonInputError as exc:
        print(f"compare_fom_ddrom.py: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "status": summary["status"],
                "comparison_case": summary["comparison_case"]["id"],
                "simulation_case": summary["simulation_case"]["id"],
                "manifold_kind": summary["manifold"]["kind"],
                "timing": summary["timing"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
