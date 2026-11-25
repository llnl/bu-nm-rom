"""Strict loaders for trusted, locally generated manifold artifacts.

The supported files are pickle payloads for compatibility with the existing
offline exporters.  Pickle can execute code while loading: artifact files are
trusted locally generated model artifacts; do not load untrusted pickle files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import numbers
from pathlib import Path
import pickle
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp

from ..api import LocalManifold
from ..grid import CellCenteredGrid
from ..indexing import SubdomainLayout
from ..metadata import canonical_json_dumps, sha256_file
from .manifolds import (
    AffinePODManifold,
    IdentityManifold,
    NonlinearDecoderManifold,
)


ARTIFACT_SCHEMA_VERSION = "ddom_burgers.local_manifold_artifact.v1"
STATE_ORDERING = "component-major_[u;v]"
SCALAR_ORDERING = "x-fast_C-order"

FieldName = Literal["u", "v"]
ArtifactKind = Literal["pod", "ae"]

_COMMON_KEYS = (
    "schema_version",
    "kind",
    "field",
    "input_size",
    "latent_size",
    "grid",
    "decomposition",
    "local_shape",
    "state_ordering",
    "scalar_ordering",
    "shared_across_subdomains",
    "dataset",
)


def _validated_artifact_path(path: str | Path) -> Path:
    try:
        target = Path(path)
    except TypeError as exc:
        raise TypeError("artifact path must be a string or pathlib.Path") from exc
    if not target.exists():
        raise FileNotFoundError(f"manifold artifact does not exist: {target}")
    if not target.is_file():
        raise ValueError(f"manifold artifact path must be a regular file: {target}")
    return target


def _load_pickle_mapping(path: str | Path) -> tuple[Path, Mapping[str, Any]]:
    """Load one trusted pickle payload after validating its path.

    Artifact files are trusted locally generated model artifacts; do not load
    untrusted pickle files.
    """

    target = _validated_artifact_path(path)
    try:
        with target.open("rb") as stream:
            payload = pickle.load(stream)
    except (EOFError, ImportError, IndexError, pickle.UnpicklingError) as exc:
        raise ValueError(f"failed to read manifold artifact {target}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"manifold artifact payload must be a mapping, got "
            f"{type(payload).__name__}"
        )
    for key in payload:
        if not isinstance(key, str):
            raise TypeError(
                "manifold artifact mapping keys must be strings, "
                f"got {type(key).__name__}"
            )
    return target, payload


def _require_keys(
    value: Mapping[str, Any],
    keys: Sequence[str],
    *,
    location: str,
) -> None:
    missing = [key for key in keys if key not in value]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{location} is missing required key(s): {joined}")


def _require_mapping(value: Any, *, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(
            f"{location} must be a mapping, got {type(value).__name__}"
        )
    return value


def _positive_integer(value: Any, *, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{location} must be an integer, got {type(value).__name__}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{location} must be positive, got {result}")
    return result


def _validate_canonical_metadata(
    actual: Any,
    expected: Any,
    *,
    location: str,
) -> None:
    try:
        actual_json = canonical_json_dumps(actual)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"artifact {location} is not canonical JSON metadata") from exc
    expected_json = canonical_json_dumps(expected)
    if actual_json != expected_json:
        raise ValueError(
            f"artifact {location} is internally inconsistent: expected "
            f"canonical metadata {expected!r}, got {actual!r}"
        )


def _validated_artifact_layout(
    payload: Mapping[str, Any],
) -> tuple[CellCenteredGrid, SubdomainLayout]:
    """Reconstruct and validate the artifact's training-layout provenance."""

    grid_value = _require_mapping(payload["grid"], location="artifact grid")
    _require_keys(
        grid_value,
        ("x_min", "x_max", "y_min", "y_max", "Nx", "Ny"),
        location="artifact grid",
    )
    try:
        artifact_grid = CellCenteredGrid(
            x_min=grid_value["x_min"],
            x_max=grid_value["x_max"],
            y_min=grid_value["y_min"],
            y_max=grid_value["y_max"],
            Nx=grid_value["Nx"],
            Ny=grid_value["Ny"],
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"artifact grid is invalid: {exc}") from exc
    _validate_canonical_metadata(
        grid_value,
        artifact_grid.to_canonical_dict(),
        location="grid",
    )

    decomposition_value = _require_mapping(
        payload["decomposition"],
        location="artifact decomposition",
    )
    _require_keys(
        decomposition_value,
        (
            "nsub_x",
            "nsub_y",
            "nsub",
            "sid_order",
            "local_shape",
            "N_local",
        ),
        location="artifact decomposition",
    )
    try:
        artifact_subdomains = SubdomainLayout(
            grid=artifact_grid,
            nsub_x=_positive_integer(
                decomposition_value["nsub_x"],
                location="artifact decomposition.nsub_x",
            ),
            nsub_y=_positive_integer(
                decomposition_value["nsub_y"],
                location="artifact decomposition.nsub_y",
            ),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "artifact decomposition is inconsistent with artifact grid: "
            f"{exc}"
        ) from exc
    _validate_canonical_metadata(
        decomposition_value,
        artifact_subdomains.to_canonical_dict(),
        location="decomposition",
    )
    return artifact_grid, artifact_subdomains


def _validate_dataset(value: Any) -> None:
    dataset = _require_mapping(value, location="artifact dataset")
    _require_keys(
        dataset,
        ("identifier", "train_split", "validation_split", "test_split"),
        location="artifact dataset",
    )
    identifier = dataset["identifier"]
    if not isinstance(identifier, str) or not identifier:
        raise ValueError("artifact dataset.identifier must be a nonempty string")

    manifest_sha256 = dataset.get("manifest_sha256")
    fingerprint = dataset.get("fingerprint")
    has_manifest_hash = (
        isinstance(manifest_sha256, str) and bool(manifest_sha256)
    )
    has_fingerprint = isinstance(fingerprint, str) and bool(fingerprint)
    if not has_manifest_hash and not has_fingerprint:
        raise ValueError(
            "artifact dataset requires a nonempty manifest_sha256 or fingerprint"
        )
    for key in ("train_split", "validation_split", "test_split"):
        try:
            canonical_json_dumps(dataset[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"artifact dataset.{key} is not canonical metadata") from exc


def _validate_runtime_layout(
    grid: CellCenteredGrid,
    subdomains: SubdomainLayout,
) -> None:
    if not isinstance(grid, CellCenteredGrid):
        raise TypeError("grid must be CellCenteredGrid")
    if not isinstance(subdomains, SubdomainLayout):
        raise TypeError("subdomains must be SubdomainLayout")
    if subdomains.grid.to_canonical_dict() != grid.to_canonical_dict():
        raise ValueError("subdomains.grid must exactly match grid")


def _validate_common_metadata(
    payload: Mapping[str, Any],
    *,
    expected_kind: ArtifactKind,
    expected_field: FieldName,
    grid: CellCenteredGrid,
    subdomains: SubdomainLayout,
) -> tuple[int, int]:
    _validate_runtime_layout(grid, subdomains)
    if expected_field not in ("u", "v"):
        raise ValueError(
            f"expected_field must be 'u' or 'v', got {expected_field!r}"
        )
    _require_keys(payload, _COMMON_KEYS, location="manifold artifact")

    if payload["schema_version"] != ARTIFACT_SCHEMA_VERSION:
        raise ValueError(
            "unsupported manifold artifact schema_version: expected "
            f"{ARTIFACT_SCHEMA_VERSION!r}, got {payload['schema_version']!r}"
        )
    if payload["kind"] != expected_kind:
        raise ValueError(
            f"{expected_field} artifact kind must be {expected_kind!r}, "
            f"got {payload['kind']!r}"
        )
    if payload["field"] != expected_field:
        raise ValueError(
            f"artifact field must be {expected_field!r}, got {payload['field']!r}"
        )

    input_size = _positive_integer(
        payload["input_size"], location="artifact input_size"
    )
    latent_size = _positive_integer(
        payload["latent_size"], location="artifact latent_size"
    )
    artifact_grid, artifact_subdomains = _validated_artifact_layout(payload)
    if input_size != artifact_subdomains.N_local:
        raise ValueError(
            "artifact input_size must equal artifact decomposition N_local: "
            f"expected {artifact_subdomains.N_local}, got {input_size}"
        )
    if input_size != subdomains.N_local:
        raise ValueError(
            "artifact input_size must equal runtime subdomain N_local: "
            f"expected {subdomains.N_local}, got {input_size}"
        )

    local_shape_value = payload["local_shape"]
    if not isinstance(local_shape_value, list) or len(local_shape_value) != 2:
        raise TypeError(
            "artifact local_shape must use canonical JSON list form "
            "[Ny_local, Nx_local], got "
            f"{type(local_shape_value).__name__} {local_shape_value!r}"
        )
    local_shape = [
        _positive_integer(
            item,
            location=f"artifact local_shape[{index}]",
        )
        for index, item in enumerate(local_shape_value)
    ]
    artifact_local_shape = [
        artifact_subdomains.Ny_local,
        artifact_subdomains.Nx_local,
    ]
    if local_shape != artifact_local_shape:
        raise ValueError(
            "artifact local_shape must match artifact decomposition: "
            f"expected {artifact_local_shape}, got {local_shape!r}"
        )
    runtime_local_shape = [subdomains.Ny_local, subdomains.Nx_local]
    if local_shape != runtime_local_shape:
        raise ValueError(
            f"artifact local_shape must match runtime {runtime_local_shape}, "
            f"got {local_shape!r}"
        )

    spacing_epsilon = 64.0 * np.finfo(np.float64).eps
    for axis, artifact_spacing, runtime_spacing in (
        ("dx", artifact_grid.dx, grid.dx),
        ("dy", artifact_grid.dy, grid.dy),
    ):
        spacing_tolerance = spacing_epsilon * max(
            1.0,
            abs(artifact_spacing),
            abs(runtime_spacing),
        )
        if not math.isclose(
            artifact_spacing,
            runtime_spacing,
            rel_tol=0.0,
            abs_tol=spacing_tolerance,
        ):
            raise ValueError(
                f"artifact grid {axis} must match runtime grid {axis}: "
                f"expected {runtime_spacing}, got {artifact_spacing}"
            )
    if payload["state_ordering"] != STATE_ORDERING:
        raise ValueError(
            f"artifact state_ordering must be {STATE_ORDERING!r}, "
            f"got {payload['state_ordering']!r}"
        )
    if payload["scalar_ordering"] != SCALAR_ORDERING:
        raise ValueError(
            f"artifact scalar_ordering must be {SCALAR_ORDERING!r}, "
            f"got {payload['scalar_ordering']!r}"
        )
    if payload["shared_across_subdomains"] is not True:
        raise ValueError("artifact shared_across_subdomains must be true")
    _validate_dataset(payload["dataset"])
    return input_size, latent_size


def _real_array(
    value: Any,
    *,
    location: str,
    ndim: int,
) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            f"{location} must have a real numeric dtype, got {array.dtype}"
        )
    if array.ndim != ndim:
        raise ValueError(
            f"{location} must have rank {ndim}, got shape {array.shape}"
        )
    result = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{location} contains nonfinite values")
    return result


def _layer_dimensions(value: Any, *, location: str) -> tuple[int, ...]:
    if not isinstance(value, list) or len(value) < 2:
        raise ValueError(
            f"{location} must be a list [input, ..., output] with at least "
            "two entries"
        )
    dimensions: list[int] = []
    for index, item in enumerate(value):
        dimensions.append(
            _positive_integer(item, location=f"{location}[{index}]")
        )
    return tuple(dimensions)


def _validate_weight_shape(
    weight: Any,
    *,
    location: str,
    expected_shape: tuple[int, int],
) -> None:
    if sp.issparse(weight):
        if not isinstance(weight, sp.csr_matrix):
            raise TypeError(
                f"{location} must be a dense array or CSR matrix, "
                f"got {type(weight).__name__}"
            )
        if weight.dtype.kind not in ("i", "u", "f"):
            raise TypeError(
                f"{location} must have a real numeric dtype, got {weight.dtype}"
            )
        if weight.shape != expected_shape:
            raise ValueError(
                f"{location} must have shape {expected_shape}, got {weight.shape}"
            )
        if not np.all(np.isfinite(weight.data)):
            raise ValueError(f"{location} contains nonfinite values")
        return

    array = _real_array(weight, location=location, ndim=2)
    if array.shape != expected_shape:
        raise ValueError(
            f"{location} must have shape {expected_shape}, got {array.shape}"
        )


def _validate_dtype_metadata(payload: Mapping[str, Any]) -> None:
    stored_dtype = payload["stored_dtype"]
    runtime_dtype = payload["runtime_dtype"]
    if stored_dtype not in ("float32", "float64"):
        raise ValueError(
            "artifact stored_dtype must be 'float32' or 'float64', "
            f"got {stored_dtype!r}"
        )
    if runtime_dtype != "float64":
        raise ValueError(
            "artifact runtime_dtype must be 'float64', "
            f"got {runtime_dtype!r}"
        )


def load_pod_manifold(
    path: str | Path,
    expected_field: FieldName,
    grid: CellCenteredGrid,
    subdomains: SubdomainLayout,
    *,
    orthonormal_tolerance: float = 1.0e-10,
) -> AffinePODManifold:
    """Load one trusted canonical POD artifact for a runtime field/layout.

    Artifact files are trusted locally generated model artifacts; do not load
    untrusted pickle files.
    """

    _, payload = _load_pickle_mapping(path)
    input_size, latent_size = _validate_common_metadata(
        payload,
        expected_kind="pod",
        expected_field=expected_field,
        grid=grid,
        subdomains=subdomains,
    )
    _require_keys(payload, ("mu", "Phi", "r"), location="POD artifact")
    if "model" in payload and payload["model"] != "pod":
        raise ValueError(
            f"POD artifact model must be 'pod', got {payload['model']!r}"
        )

    rank = _positive_integer(payload["r"], location="POD artifact r")
    if rank != latent_size:
        raise ValueError(
            f"POD artifact r must equal latent_size {latent_size}, got {rank}"
        )
    mu = _real_array(payload["mu"], location="POD artifact mu", ndim=1)
    phi = _real_array(payload["Phi"], location="POD artifact Phi", ndim=2)
    if mu.shape != (input_size,):
        raise ValueError(
            f"POD artifact mu must have shape ({input_size},), got {mu.shape}"
        )
    expected_phi_shape = (input_size, latent_size)
    if phi.shape != expected_phi_shape:
        raise ValueError(
            f"POD artifact Phi must have shape {expected_phi_shape}, got {phi.shape}"
        )

    if "evals_r" in payload:
        eigenvalues = _real_array(
            payload["evals_r"], location="POD artifact evals_r", ndim=1
        )
        if eigenvalues.shape != (latent_size,):
            raise ValueError(
                "POD artifact evals_r must have shape "
                f"({latent_size},), got {eigenvalues.shape}"
            )

    return AffinePODManifold(
        mu,
        phi,
        orthonormal_tolerance=orthonormal_tolerance,
    )


def load_nonlinear_decoder_manifold(
    path: str | Path,
    expected_field: FieldName,
    grid: CellCenteredGrid,
    subdomains: SubdomainLayout,
) -> NonlinearDecoderManifold:
    """Load one trusted canonical scaled NumPy decoder artifact.

    The normalization must already be absorbed into the exported weights.
    Artifact files are trusted locally generated model artifacts; do not load
    untrusted pickle files.
    """

    _, payload = _load_pickle_mapping(path)
    input_size, latent_size = _validate_common_metadata(
        payload,
        expected_kind="ae",
        expected_field=expected_field,
        grid=grid,
        subdomains=subdomains,
    )
    _require_keys(
        payload,
        (
            "en_hidden_sizes",
            "activation",
            "encoder_layer_dimensions",
            "decoder_layer_dimensions",
            "normalization",
            "stored_dtype",
            "runtime_dtype",
        ),
        location="nonlinear decoder artifact",
    )

    activation_value = payload["activation"]
    if not isinstance(activation_value, str):
        raise TypeError(
            "nonlinear decoder artifact activation must be a string, "
            f"got {type(activation_value).__name__}"
        )
    activation = activation_value.strip().lower()
    if activation not in ("silu", "sigmoid", "tanh"):
        raise ValueError(
            "nonlinear decoder artifact activation must be 'silu', "
            f"'sigmoid', or 'tanh', got {activation!r}"
        )
    encoder_dimensions = _layer_dimensions(
        payload["encoder_layer_dimensions"],
        location="artifact encoder_layer_dimensions",
    )
    decoder_dimensions = _layer_dimensions(
        payload["decoder_layer_dimensions"],
        location="artifact decoder_layer_dimensions",
    )
    if len(decoder_dimensions) != 3:
        raise ValueError(
            "artifact decoder_layer_dimensions must be exactly "
            "[latent_size, hidden_size, input_size] for two affine layers, "
            f"got {list(decoder_dimensions)!r}"
        )
    if encoder_dimensions[0] != input_size:
        raise ValueError(
            "artifact encoder input dimension must equal input_size "
            f"{input_size}, got {encoder_dimensions[0]}"
        )
    if encoder_dimensions[-1] != latent_size:
        raise ValueError(
            "artifact encoder output dimension must equal latent_size "
            f"{latent_size}, got {encoder_dimensions[-1]}"
        )
    if decoder_dimensions[0] != latent_size:
        raise ValueError(
            "artifact decoder input dimension must equal latent_size "
            f"{latent_size}, got {decoder_dimensions[0]}"
        )
    if decoder_dimensions[-1] != input_size:
        raise ValueError(
            "artifact decoder output dimension must equal input_size "
            f"{input_size}, got {decoder_dimensions[-1]}"
        )

    hidden_sizes_value = payload["en_hidden_sizes"]
    if not isinstance(hidden_sizes_value, list):
        raise TypeError("artifact en_hidden_sizes must be a list")
    hidden_sizes = [
        _positive_integer(
            item,
            location=f"artifact en_hidden_sizes[{index}]",
        )
        for index, item in enumerate(hidden_sizes_value)
    ]
    expected_hidden_sizes = list(encoder_dimensions[1:-1])
    if hidden_sizes != expected_hidden_sizes:
        raise ValueError(
            "artifact en_hidden_sizes must match encoder_layer_dimensions: "
            f"expected {expected_hidden_sizes}, got {hidden_sizes!r}"
        )

    normalization = _require_mapping(
        payload["normalization"], location="artifact normalization"
    )
    _require_keys(
        normalization,
        ("mode", "kind", "absorbed_into_weights"),
        location="artifact normalization",
    )
    for key in ("mode", "kind"):
        if not isinstance(normalization[key], str) or not normalization[key]:
            raise ValueError(
                f"artifact normalization.{key} must be a nonempty string"
            )
    if normalization["absorbed_into_weights"] is not True:
        raise ValueError(
            "artifact normalization.absorbed_into_weights must be true"
        )
    _validate_dtype_metadata(payload)

    encoder_weights: list[Any] = []
    encoder_biases: list[np.ndarray] = []
    for layer_index in range(len(encoder_dimensions) - 1):
        layer_number = layer_index + 1
        weight_key = f"en_W{layer_number}"
        bias_key = f"en_b{layer_number}"
        _require_keys(
            payload,
            (weight_key, bias_key),
            location="nonlinear decoder artifact",
        )
        expected_shape = (
            encoder_dimensions[layer_index + 1],
            encoder_dimensions[layer_index],
        )
        _validate_weight_shape(
            payload[weight_key],
            location=f"artifact {weight_key}",
            expected_shape=expected_shape,
        )
        bias = _real_array(
            payload[bias_key], location=f"artifact {bias_key}", ndim=1
        )
        if bias.shape != (expected_shape[0],):
            raise ValueError(
                f"artifact {bias_key} must have shape ({expected_shape[0]},), "
                f"got {bias.shape}"
            )
        encoder_weights.append(payload[weight_key])
        encoder_biases.append(bias)

    decoder_weights: list[Any] = []
    decoder_biases: list[np.ndarray] = []
    for layer_index in range(len(decoder_dimensions) - 1):
        layer_number = layer_index + 1
        weight_key = f"de_W{layer_number}"
        bias_key = f"de_b{layer_number}"
        _require_keys(
            payload,
            (weight_key, bias_key),
            location="nonlinear decoder artifact",
        )
        expected_shape = (
            decoder_dimensions[layer_index + 1],
            decoder_dimensions[layer_index],
        )
        if layer_index == 0 and sp.issparse(payload[weight_key]):
            raise TypeError(
                "artifact de_W1 must be a dense array for the decoder hidden "
                f"layer, got {type(payload[weight_key]).__name__}"
            )
        _validate_weight_shape(
            payload[weight_key],
            location=f"artifact {weight_key}",
            expected_shape=expected_shape,
        )
        bias = _real_array(
            payload[bias_key], location=f"artifact {bias_key}", ndim=1
        )
        if bias.shape != (expected_shape[0],):
            raise ValueError(
                f"artifact {bias_key} must have shape ({expected_shape[0]},), "
                f"got {bias.shape}"
            )
        decoder_weights.append(payload[weight_key])
        decoder_biases.append(bias)

    manifold_metadata = {
        key: payload[key]
        for key in (
            "schema_version",
            "kind",
            "field",
            "input_size",
            "latent_size",
            "activation",
            "encoder_layer_dimensions",
            "decoder_layer_dimensions",
            "normalization",
            "stored_dtype",
            "runtime_dtype",
            "grid",
            "decomposition",
            "local_shape",
            "state_ordering",
            "scalar_ordering",
            "shared_across_subdomains",
            "dataset",
        )
    }
    manifold_metadata["activation"] = activation
    return NonlinearDecoderManifold(
        encoder_weights=encoder_weights,
        encoder_biases=encoder_biases,
        decoder_weights=decoder_weights,
        decoder_biases=decoder_biases,
        activation=activation,
        metadata=manifold_metadata,
    )


def _artifact_provenance(
    path: str | Path,
    *,
    field: FieldName,
    manifold: LocalManifold,
) -> dict[str, object]:
    target = _validated_artifact_path(path).resolve()
    return {
        "path": str(target),
        "sha256": sha256_file(target),
        "input_size": int(manifold.input_size),
        "latent_size": int(manifold.latent_size),
        "field": field,
    }


def load_manifold_pair(
    manifold_config: Mapping[str, Any],
    grid: CellCenteredGrid,
    subdomains: SubdomainLayout,
) -> tuple[LocalManifold, LocalManifold, dict[str, object]]:
    """Load the configured shared u/v manifold pair and file provenance.

    ``pod`` and ``ae`` paths are trusted pickle files.  Artifact
    files are trusted locally generated model artifacts; do not load untrusted
    pickle files.
    """

    config = _require_mapping(manifold_config, location="manifold_config")
    _validate_runtime_layout(grid, subdomains)

    if "name" in config:
        raise ValueError("manifold_config does not support 'name'; use 'kind'")
    _require_keys(config, ("kind",), location="manifold_config")
    kind_value = config["kind"]
    if not isinstance(kind_value, str):
        raise TypeError("manifold_config.kind must be a string")
    kind = kind_value

    if kind == "identity":
        u_manifold = IdentityManifold(subdomains.N_local)
        v_manifold = IdentityManifold(subdomains.N_local)
        provenance: dict[str, object] = {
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
        return u_manifold, v_manifold, provenance

    if kind == "pod":
        _require_keys(
            config,
            ("u_artifact", "v_artifact"),
            location="POD manifold_config",
        )
        u_path = config["u_artifact"]
        v_path = config["v_artifact"]
        u_manifold = load_pod_manifold(u_path, "u", grid, subdomains)
        v_manifold = load_pod_manifold(v_path, "v", grid, subdomains)
    elif kind == "ae":
        _require_keys(
            config,
            ("u_artifact", "v_artifact"),
            location="nonlinear decoder manifold_config",
        )
        u_path = config["u_artifact"]
        v_path = config["v_artifact"]
        u_manifold = load_nonlinear_decoder_manifold(
            u_path, "u", grid, subdomains
        )
        v_manifold = load_nonlinear_decoder_manifold(
            v_path, "v", grid, subdomains
        )
    else:
        raise ValueError(
            "manifold_config.kind must be 'identity', 'pod', or "
            f"'ae', got {kind_value!r}"
        )

    provenance = {
        "kind": kind,
        "u": _artifact_provenance(u_path, field="u", manifold=u_manifold),
        "v": _artifact_provenance(v_path, field="v", manifold=v_manifold),
    }
    return u_manifold, v_manifold, provenance


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "SCALAR_ORDERING",
    "STATE_ORDERING",
    "load_manifold_pair",
    "load_nonlinear_decoder_manifold",
    "load_pod_manifold",
]
