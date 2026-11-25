#!/usr/bin/env python3
"""Generate deterministic self-contained FOM case configurations."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ddom_burgers.execution_utils import (
    REQUIRED_CONFIG_SECTIONS,
    reject_config_indirection,
    require_mapping,
    require_nonnegative_integer,
    resolve_from_config,
)
from ddom_burgers.metadata import (
    canonical_json_dumps,
    sha256_bytes,
    write_json_atomic,
)


_SPECIFICATION_KEYS = {
    "dataset_name",
    "base_fom_config",
    "output_root",
    "parameter_seed",
    "splits",
}
_SPLIT_NAMES = ("train", "validation", "test")
_CASE_DIRECTORY_PATTERN = re.compile(r"case_(\d{6})\Z")
_SCHEMA_VERSION = "ddom_burgers.fom_dataset_manifest.v1"


def _require_exact_keys(
    value: Mapping[str, Any],
    expected: set[str],
    location: str,
) -> None:
    actual = set(value)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        details: list[str] = []
        if missing:
            details.append(f"missing keys {missing}")
        if unexpected:
            details.append(f"unknown keys {unexpected}")
        raise ValueError(f"{location} has " + " and ".join(details))


def _load_json_object(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    if not path.is_file():
        raise ValueError(f"{label} path is not a regular file: {path}")
    payload = path.read_bytes()
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} is not valid UTF-8: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} is not valid JSON: {path}: {exc}") from exc
    document = require_mapping(parsed, label)
    return dict(document), payload


def _validate_dataset_name(value: Any) -> str:
    if not isinstance(value, str):
        raise TypeError("dataset_name must be a string")
    name = value.strip()
    if not name:
        raise ValueError("dataset_name must be nonempty after trimming")
    if name == "." or ".." in name:
        raise ValueError("dataset_name cannot be '.' or contain '..'")
    if "/" in name or "\\" in name or "\x00" in name:
        raise ValueError(
            "dataset_name cannot contain '/', '\\', or a null character"
        )
    return name


def _validate_specification(
    document: Mapping[str, Any],
    *,
    specification_directory: Path,
) -> tuple[str, dict[str, Any], Path, int, dict[str, int]]:
    _require_exact_keys(document, _SPECIFICATION_KEYS, "dataset specification")
    dataset_name = _validate_dataset_name(document["dataset_name"])
    base_document = dict(
        require_mapping(
            document["base_fom_config"],
            "base_fom_config",
        )
    )
    output_root = resolve_from_config(
        specification_directory,
        document["output_root"],
        "output_root",
    )
    parameter_seed = require_nonnegative_integer(
        document["parameter_seed"],
        "parameter_seed",
    )

    splits_value = require_mapping(document["splits"], "splits")
    _require_exact_keys(splits_value, set(_SPLIT_NAMES), "splits")
    split_counts: dict[str, int] = {}
    for split_name in _SPLIT_NAMES:
        split = require_mapping(
            splits_value[split_name],
            f"splits.{split_name}",
        )
        _require_exact_keys(split, {"count"}, f"splits.{split_name}")
        split_counts[split_name] = require_nonnegative_integer(
            split["count"],
            f"splits.{split_name}.count",
        )
    return (
        dataset_name,
        base_document,
        output_root,
        parameter_seed,
        split_counts,
    )


def _validate_base_config(document: Mapping[str, Any]) -> None:
    missing = [
        section
        for section in REQUIRED_CONFIG_SECTIONS
        if section not in document
    ]
    if missing:
        raise ValueError(
            f"base FOM config is missing required sections: {missing}"
        )
    reject_config_indirection(
        document,
        location="base_fom_config",
        document_label="base FOM JSON",
    )
    require_mapping(document["case"], "base_fom_config.case")
    time = require_mapping(document["time"], "base_fom_config.time")
    initial_condition = require_mapping(
        document["initial_condition"],
        "base_fom_config.initial_condition",
    )
    require_mapping(document["output"], "base_fom_config.output")
    if "include_t0" not in time or time["include_t0"] is not True:
        raise ValueError("base_fom_config.time.include_t0 must be boolean true")
    if initial_condition.get("mode") != "parameterized":
        raise ValueError(
            "base_fom_config.initial_condition.mode must be 'parameterized'"
        )
    if initial_condition.get("source") != "sample":
        raise ValueError(
            "base_fom_config.initial_condition.source must be 'sample'"
        )


def _canonical_json_bytes(value: Any) -> bytes:
    text = canonical_json_dumps(value, indent=2) + "\n"
    return text.encode("utf-8")


def _build_case_document(
    base_document: Mapping[str, Any],
    *,
    dataset_name: str,
    split_name: str,
    case_index: int,
    parameter_seed: int,
) -> tuple[dict[str, Any], str]:
    document = copy.deepcopy(dict(base_document))
    case = document["case"]
    initial_condition = document["initial_condition"]
    output = document["output"]
    case_id = f"{dataset_name}_{split_name}_{case_index:06d}"
    case["id"] = case_id
    case["description"] = (
        f"Dataset {dataset_name}, split {split_name}, case {case_index:06d}"
    )
    initial_condition["seed"] = parameter_seed
    output["directory"] = "."
    output["solution_file"] = "solution.npz"
    output["summary_file"] = "summary.json"
    return document, case_id


def _check_directory_target(path: Path, description: str) -> None:
    if path.exists() and not path.is_dir():
        raise ValueError(f"{description} must be a directory, found: {path}")


def _preflight_owned_case_directories(
    output_root: Path,
    split_counts: Mapping[str, int],
) -> None:
    _check_directory_target(output_root, "output_root")
    for split_name in _SPLIT_NAMES:
        split_directory = output_root / split_name
        _check_directory_target(
            split_directory,
            f"split directory for {split_name}",
        )
        if not split_directory.exists():
            continue
        requested_count = split_counts[split_name]
        for child in split_directory.iterdir():
            match = _CASE_DIRECTORY_PATTERN.fullmatch(child.name)
            if match is None or not child.is_dir():
                continue
            case_index = int(match.group(1))
            if case_index >= requested_count:
                raise ValueError(
                    f"owned case directory {child} exceeds requested "
                    f"splits.{split_name}.count={requested_count}; "
                    "count decrease does not delete existing cases"
                )


def _preflight_target_collision(
    target: Path,
    *,
    specification_path: Path,
) -> None:
    resolved_target = target.resolve()
    if resolved_target == specification_path:
        raise ValueError(
            f"generated target {target} would overwrite dataset specification "
            f"{specification_path}"
        )


def _preflight_file(
    path: Path,
    intended_bytes: bytes,
    *,
    overwrite: bool,
    numerical_outputs: tuple[Path, Path] | None = None,
) -> None:
    if not path.exists():
        return
    if not path.is_file():
        raise ValueError(f"generated file target is not a regular file: {path}")
    if path.read_bytes() == intended_bytes:
        return
    if not overwrite:
        raise ValueError(
            f"generated file conflicts with differing existing bytes: {path}"
        )
    if numerical_outputs is None:
        return
    for output_path in numerical_outputs:
        if output_path.exists():
            raise ValueError(
                f"cannot overwrite differing config {path} because numerical "
                f"output exists: {output_path}"
            )


def generate_from_spec(
    specification_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Generate case configs and return the resolved manifest path."""

    source = Path(specification_path).expanduser().resolve()
    specification, specification_bytes = _load_json_object(
        source,
        "dataset specification",
    )
    (
        dataset_name,
        base_document,
        output_root,
        parameter_seed,
        split_counts,
    ) = _validate_specification(
        specification,
        specification_directory=source.parent,
    )
    _validate_base_config(base_document)

    manifest_splits: dict[str, Any] = {}
    case_plans: list[tuple[Path, dict[str, Any], bytes]] = []
    for split_name in _SPLIT_NAMES:
        case_entries: list[dict[str, Any]] = []
        for case_index in range(split_counts[split_name]):
            case_directory_name = f"case_{case_index:06d}"
            relative_config_path = (
                Path(split_name) / case_directory_name / "config.json"
            )
            config_path = output_root / relative_config_path
            case_document, case_id = _build_case_document(
                base_document,
                dataset_name=dataset_name,
                split_name=split_name,
                case_index=case_index,
                parameter_seed=parameter_seed,
            )
            config_bytes = _canonical_json_bytes(case_document)
            case_plans.append((config_path, case_document, config_bytes))
            case_entries.append(
                {
                    "index": case_index,
                    "case_id": case_id,
                    "config": relative_config_path.as_posix(),
                    "config_sha256": sha256_bytes(config_bytes),
                }
            )
        manifest_splits[split_name] = {
            "count": split_counts[split_name],
            "cases": case_entries,
        }

    manifest = {
        "schema_version": _SCHEMA_VERSION,
        "generator": Path(__file__).name,
        "dataset_name": dataset_name,
        "parameter_seed": parameter_seed,
        "dataset_spec_sha256": sha256_bytes(specification_bytes),
        "base_fom_config": {
            "source": "inline",
            "sha256": sha256_bytes(_canonical_json_bytes(base_document)),
        },
        "output_root": ".",
        "splits": manifest_splits,
    }
    manifest_path = output_root / "manifest.json"
    manifest_bytes = _canonical_json_bytes(manifest)

    _preflight_owned_case_directories(output_root, split_counts)
    all_file_targets = [path for path, _, _ in case_plans]
    all_file_targets.append(manifest_path)
    for target in all_file_targets:
        _preflight_target_collision(
            target,
            specification_path=source,
        )
    for config_path, _, config_bytes in case_plans:
        _check_directory_target(
            config_path.parent,
            f"case directory for {config_path}",
        )
        _preflight_file(
            config_path,
            config_bytes,
            overwrite=overwrite,
            numerical_outputs=(
                config_path.parent / "solution.npz",
                config_path.parent / "summary.json",
            ),
        )
    _preflight_file(
        manifest_path,
        manifest_bytes,
        overwrite=overwrite,
    )

    output_root.mkdir(parents=True, exist_ok=True)
    for split_name in _SPLIT_NAMES:
        (output_root / split_name).mkdir(parents=True, exist_ok=True)
    for config_path, case_document, config_bytes in case_plans:
        if config_path.is_file() and config_path.read_bytes() == config_bytes:
            continue
        write_json_atomic(config_path, case_document)
    if not (
        manifest_path.is_file()
        and manifest_path.read_bytes() == manifest_bytes
    ):
        write_json_atomic(manifest_path, manifest)
    return manifest_path.resolve()


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="generate_fom_dataset_configs.py",
        description=(
            "Generate deterministic self-contained FOM configs from one "
            "dataset specification JSON."
        ),
    )
    parser.add_argument("specification_path", help="path to dataset spec JSON")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace differing configs only when numerical outputs are absent",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _argument_parser().parse_args(argv)
    try:
        manifest_path = generate_from_spec(
            arguments.specification_path,
            overwrite=arguments.overwrite,
        )
    except (OSError, TypeError, ValueError) as exc:
        print(
            f"generate_fom_dataset_configs.py: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 2
    print(f"Generated FOM dataset manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
