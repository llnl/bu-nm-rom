#!/usr/bin/env python3
"""Generate the analytic reference and compare it with a stored FOM solution."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np
import numpy.typing as npt

_REPOSITORY_ROOT = Path(__file__).resolve().parent
_SOURCE_ROOT = _REPOSITORY_ROOT / "src"
if _SOURCE_ROOT.is_dir() and str(_SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_ROOT))

from ddom_burgers.exact_solution import analytic_exact_state
from ddom_burgers.fom.diagnostics import state_error_metrics
from ddom_burgers.grid import CellCenteredGrid
from ddom_burgers.metadata import sha256_file


_FORBIDDEN_INDIRECTION_KEYS = {
    "schema", "schema_path", "schema_version", "profile", "profile_key",
    "profile_path", "profile_config", "profiles", "config_file", "config_path",
    "run_envelope", "runner", "launcher", "overrides", "cli_overrides",
}


def _reject_config_indirection(value: Any, location: str = "evaluation") -> None:
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            key = str(raw_key)
            normalized = key.strip().lower()
            if normalized in _FORBIDDEN_INDIRECTION_KEYS:
                raise ValueError(
                    f"{location}.{key} is forbidden; the evaluation JSON must be self-contained"
                )
            if (
                isinstance(child, str)
                and child.lower().endswith(".json")
                and any(token in normalized for token in ("config", "profile", "schema"))
            ):
                raise ValueError(
                    f"{location}.{key} cannot reference another configuration JSON"
                )
            _reject_config_indirection(child, f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_config_indirection(child, f"{location}[{index}]")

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


def _one_config(argv: Sequence[str]) -> Path:
    if len(argv) != 1 or argv[0].startswith("-"):
        raise ValueError(
            "usage: python compare_fom_analytic.py path/to/evaluation.json"
        )
    return Path(argv[0]).expanduser().resolve()


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _atomic_save_npz(path: Path, arrays: Mapping[str, npt.ArrayLike]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".npz", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        np.savez(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.stem}.", suffix=".json", dir=path.parent
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv: Sequence[str] | None = None) -> int:
    try:
        path = _one_config(list(sys.argv[1:] if argv is None else argv))
        document = _mapping(json.loads(path.read_text(encoding="utf-8")), "evaluation")
        _reject_config_indirection(document)
        input_data = _mapping(document["input"], "input")
        domain = _mapping(document["domain"], "domain")
        grid_data = _mapping(document["grid"], "grid")
        physics = _mapping(document["physics"], "physics")
        analytic = _mapping(document["analytic"], "analytic")
        output = _mapping(document["output"], "output")

        solution_path = (path.parent / str(input_data["solution_path"])).resolve()
        output_directory = (path.parent / str(output["directory"])).resolve()
        comparison_filename = str(output.get("comparison_file", "comparison.npz"))
        summary_filename = str(output.get("summary_file", "summary.json"))
        if comparison_filename != "comparison.npz":
            raise ValueError("output.comparison_file must be comparison.npz")
        if summary_filename != "summary.json":
            raise ValueError("output.summary_file must be summary.json")

        grid = CellCenteredGrid(
            x_min=float(domain["x_min"]),
            x_max=float(domain["x_max"]),
            y_min=float(domain["y_min"]),
            y_max=float(domain["y_max"]),
            Nx=int(grid_data["Nx"]),
            Ny=int(grid_data["Ny"]),
        )
        nu = float(physics["nu"])
        a0 = float(analytic.get("a0", 2.0))
        k_value = analytic.get("k")
        k = None if k_value is None else float(k_value)

        with np.load(solution_path, allow_pickle=False) as solution:
            times = np.ascontiguousarray(solution["times"], dtype=np.float64)
            states = np.ascontiguousarray(solution["states"], dtype=np.float64)
            status = str(np.asarray(solution["status"]).item())
        if status != "completed":
            raise ValueError("FOM solution status must be completed")
        if states.shape != (times.size, 2 * grid.N):
            raise ValueError("FOM state shape is incompatible with evaluation grid")

        exact_states = np.empty_like(states)
        metrics = {
            name: np.empty(times.size, dtype=np.float64) for name in _METRIC_NAMES
        }
        for index, time_value in enumerate(times):
            exact = analytic_exact_state(
                grid,
                t=float(time_value),
                nu=nu,
                a0=a0,
                k=k,
            )
            exact_states[index] = exact
            values = state_error_metrics(grid, states[index], exact)
            for name in _METRIC_NAMES:
                metrics[name][index] = values[name]

        signed_errors = np.ascontiguousarray(states - exact_states, dtype=np.float64)
        absolute_errors = np.ascontiguousarray(np.abs(signed_errors), dtype=np.float64)
        comparison_path = output_directory / comparison_filename
        summary_path = output_directory / summary_filename
        _atomic_save_npz(
            comparison_path,
            {
                "times": times,
                "fom_states": states,
                "analytic_states": exact_states,
                "signed_errors": signed_errors,
                "absolute_errors": absolute_errors,
                **metrics,
            },
        )

        final_index = times.size - 1
        summary = {
            "status": "completed",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "case": dict(_mapping(document.get("case", {"id": "analytic-comparison"}), "case")),
            "input": {
                "solution_path": solution_path.as_posix(),
                "solution_sha256": sha256_file(solution_path),
            },
            "grid": grid.to_canonical_dict(),
            "physics": {"nu": nu},
            "analytic": {
                "a0": a0,
                "k": 2.0 * np.pi / (grid.x_max - grid.x_min) if k is None else k,
                "evaluation_points": "cell_centers",
            },
            "final_time": float(times[final_index]),
            "final": {name: float(metrics[name][final_index]) for name in _METRIC_NAMES},
            "maximum_over_time": {
                name: float(np.max(metrics[name])) for name in _METRIC_NAMES
            },
            "output": {
                "directory": output_directory.as_posix(),
                "comparison": comparison_filename,
                "summary": summary_filename,
            },
        }
        _atomic_write_json(summary_path, summary)
        print(json.dumps(summary["final"], indent=2, sort_keys=True))
        return 0
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        print(f"compare_fom_analytic.py: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
