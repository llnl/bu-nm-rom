"""Small, schema-free hashing and strict JSON utilities.

Runtime trajectory, checkpoint, diagnostics, manifest, registry, migration, and
compatibility schemas are intentionally absent.  Phase handoff manifests are
plain development audit JSON files.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import numpy.typing as npt

JSONScalar = None | bool | int | float | str
JSONValue = JSONScalar | list["JSONValue"] | dict[str, "JSONValue"]


def _canonical_float(value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"nonfinite JSON number {value!r} is not permitted")
    return result


def to_jsonable(value: Any) -> JSONValue:
    """Convert supported Python/NumPy/dataclass values to strict JSON data."""

    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _canonical_float(float(value))
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "O":
            raise TypeError("object arrays cannot be represented in canonical metadata")
        return to_jsonable(value.tolist())
    if is_dataclass(value):
        # Avoid dataclasses.asdict on MappingProxyType fields: iterate explicitly.
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in fields(value)
        }
    if isinstance(value, Mapping):
        converted: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON mapping keys must be strings, got {type(key).__name__}")
            converted[key] = to_jsonable(item)
        return converted
    if isinstance(value, (tuple, list)):
        return [to_jsonable(item) for item in value]
    raise TypeError(f"unsupported canonical JSON value {type(value).__name__}")


def canonical_json_dumps(value: Any, *, indent: int | None = None) -> str:
    """Serialize strict, sorted JSON with a stable byte representation."""

    return json.dumps(
        to_jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":") if indent is None else None,
        indent=indent,
        allow_nan=False,
    )


def stable_json_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json_dumps(value).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    target = Path(path)
    digest = hashlib.sha256()
    with target.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array: npt.ArrayLike) -> str:
    """Hash array dtype, shape, and C-order payload without pickle semantics."""

    value = np.asarray(array)
    if value.dtype.kind == "O":
        raise TypeError("object arrays are forbidden")
    contiguous = np.ascontiguousarray(value)
    header = canonical_json_dumps(
        {"dtype": contiguous.dtype.str, "shape": list(contiguous.shape)}
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(header)
    digest.update(memoryview(contiguous).cast("B"))
    return digest.hexdigest()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: str | Path) -> dict[str, JSONValue]:
    target = Path(path)
    value = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{target} must contain a JSON object")
    return value


def write_json_atomic(path: str | Path, value: Any) -> Path:
    """Atomically write canonical human-readable JSON."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = canonical_json_dumps(value, indent=2) + "\n"
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target


def freeze_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    """Recursively copy JSON-like mappings into immutable containers."""

    if value is None:
        return MappingProxyType({})

    def freeze(item: Any) -> Any:
        if isinstance(item, Mapping):
            frozen: dict[str, Any] = {}
            for key, child in item.items():
                if not isinstance(key, str):
                    raise TypeError(
                        f"immutable metadata keys must be strings, got {type(key).__name__}"
                    )
                frozen[key] = freeze(child)
            return MappingProxyType(frozen)
        if isinstance(item, (list, tuple)):
            return tuple(freeze(child) for child in item)
        if isinstance(item, (np.integer, np.floating)):
            return item.item()
        return item

    return freeze(value)
