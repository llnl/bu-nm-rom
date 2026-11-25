#!/usr/bin/env python3
"""Train fieldwise Burgers autoencoders and export canonical manifolds.

Direct entry point: ``basis/train/train_ae.py``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import copy
import json
import math
import numbers
import os
from pathlib import Path, PureWindowsPath
import pickle
import random
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Literal
import warnings

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as torch_functional
from torch.nn.utils import prune
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ddom_burgers.config import TimeConfig
from ddom_burgers.ddrom.artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    SCALAR_ORDERING,
    STATE_ORDERING,
    load_manifold_pair,
    load_nonlinear_decoder_manifold,
)
from ddom_burgers.metadata import (
    read_json,
    sha256_array,
    sha256_file,
    stable_json_hash,
    to_jsonable,
    write_json_atomic,
)
from ddom_burgers.training_data import (
    FOMCaseData,
    TrainingLayout,
    collect_case_field_samples,
    list_case_dirs,
    load_fom_case,
)


Float32Vector = npt.NDArray[np.float32]
Float64Vector = npt.NDArray[np.float64]
Float64Matrix = npt.NDArray[np.float64]
FieldName = Literal["u", "v"]

_FOM_MANIFEST_SCHEMA = "ddom_burgers.fom_dataset_manifest.v1"
_FINGERPRINT_SCHEMA = "ddom_burgers.ae_dataset_fingerprint.v1"
_DATASET_METADATA_SCHEMA = "ddom_burgers.ae_dataset_metadata.v1"
_CHECKPOINT_SCHEMA = "ddom_burgers.ae_checkpoint.v2"
_SUMMARY_SCHEMA = "ddom_burgers.ae_training_summary.v3"
_RECONSTRUCTION_ERROR_METRIC = "relative_frobenius"
_ACTIVATIONS = ("silu", "sigmoid", "tanh")
_LAYER_TYPES = ("dense", "prune", "sparse")
_MASK_TYPES = ("old", "knn", "1band")
_NORMALIZATION_MODES = ("none", "global", "per_dof")
_NORMALIZATION_KINDS = ("none", "maxabs", "standardize", "minmax11", "minmax01")
_CONSISTENCY_RTOL = 5.0e-6
_CONSISTENCY_ATOL = 2.0e-6
_JACOBIAN_RTOL = 2.0e-5
_JACOBIAN_ATOL = 2.0e-7
_FD_STEP = 1.0e-6


class _InvocationTimeLimit(RuntimeError):
    """Signal that the invocation deadline was reached at a safe boundary."""


def _strict_bool(value: object) -> bool:
    """Parse an explicit command-line boolean without Python truthiness."""

    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    raise argparse.ArgumentTypeError("expected explicit boolean 'true' or 'false'")


def _positive_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _nonnegative_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative, got {result}")
    return result


def _positive_finite(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} must be a real scalar")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {value!r}")
    return result


def _validate_fields(fields: Sequence[str]) -> tuple[FieldName, ...]:
    if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
        raise TypeError("fields must be a sequence")
    if len(fields) == 0:
        raise ValueError("fields must not be empty")
    checked: list[FieldName] = []
    for field in fields:
        if field not in ("u", "v"):
            raise ValueError(f"fields may contain only 'u' and 'v', got {field!r}")
        checked.append(field)  # type: ignore[arg-type]
    if len(checked) != len(set(checked)):
        raise ValueError("fields must not contain duplicates")
    return tuple(checked)


def _portable_identifier(value: object, *, location: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{location} must be a string")
    if not value or value != value.strip():
        raise ValueError(f"{location} must be nonempty without surrounding whitespace")
    if (
        Path(value).is_absolute()
        or PureWindowsPath(value).is_absolute()
        or value in (".", "..")
        or ".." in value
        or "/" in value
        or "\\" in value
        or "\x00" in value
    ):
        raise ValueError(f"{location} must be a portable identifier, not a path")
    return value


def _portable_tag(value: object) -> str:
    if not isinstance(value, str) or not value or value in (".", ".."):
        raise ValueError("tag must be a nonempty portable directory name")
    if value != value.strip() or "/" in value or "\\" in value or "\x00" in value:
        raise ValueError("tag must be one portable directory name")
    return value


def _filename_float(value: object, *, name: str) -> str:
    """Return one stable, human-readable finite float token."""

    checked = _positive_finite(value, name=name)
    return format(checked, ".15g")


def _training_file_stem(
    *,
    args: argparse.Namespace,
    field_token: str,
    train_ratio: float,
    run_id: str,
) -> str:
    """Build the reference-style stem shared by one training run's files."""

    checked_field = _portable_identifier(field_token, location="filename field")
    checked_run_id = _portable_identifier(run_id, location="filename run_id")
    checked_ratio = float(train_ratio)
    if not math.isfinite(checked_ratio) or not 0.0 < checked_ratio <= 1.0:
        raise ValueError("filename train_ratio must be finite in (0, 1]")
    if not isinstance(args.bias, bool) or not isinstance(args.deterministic, bool):
        raise TypeError("filename bias and deterministic values must be booleans")
    hidden_token = "-".join(str(int(value)) for value in args.en_hidden_sizes)
    if not hidden_token:
        raise ValueError("filename encoder hidden sizes must not be empty")
    stem = (
        f"ae_{checked_field}_{args.en_layer_type}-{args.de_layer_type}_"
        f"mask{args.mask_type}_act{str(args.activation).lower()}_"
        f"nm{args.norm_mode}_nk{args.norm_kind}_"
        f"bias{'T' if args.bias else 'F'}_h{hidden_token}_"
        f"z{int(args.latent_size)}_b{int(args.mask_b)}_"
        f"db{int(args.mask_db)}_k{int(args.mask_k)}_"
        f"val{args.val_mode}_seed{int(args.seed)}_"
        f"tr{format(checked_ratio, '.15g')}_"
        f"det{'T' if args.deterministic else 'F'}_"
        f"bs{int(args.batch_size)}_"
        f"lr{_filename_float(args.lr, name='filename learning_rate')}_"
        f"epoch{int(args.num_epochs)}_lrpat{int(args.lr_patience)}_"
        f"espat{int(args.early_stop_patience)}_r{checked_run_id}"
    )
    _portable_identifier(stem, location="training filename stem")
    longest_name = f"train_summary_{stem}.json"
    if len(os.fsencode(longest_name)) > 255:
        raise ValueError(
            "training filename stem is too long for a portable filename component"
        )
    return stem


def _real_sample_matrix(samples: npt.ArrayLike, *, name: str) -> Float64Matrix:
    try:
        source = np.asarray(samples)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real numeric matrix") from exc
    if source.ndim != 2 or source.shape[0] == 0 or source.shape[1] == 0:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if source.dtype.kind not in ("i", "u", "f"):
        raise TypeError(f"{name} must have a real numeric dtype")
    result = np.array(source, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains nonfinite values")
    return result


def _real_sample_matrix_view(
    samples: npt.ArrayLike,
    *,
    name: str,
) -> Float64Matrix:
    """Validate samples while avoiding a copy for canonical float64 input."""

    try:
        source = np.asarray(samples)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real numeric matrix") from exc
    if source.ndim != 2 or source.shape[0] == 0 or source.shape[1] == 0:
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if source.dtype.kind not in ("i", "u", "f"):
        raise TypeError(f"{name} must have a real numeric dtype")
    result = np.asarray(source, dtype=np.float64, order="C")
    flattened = result.reshape(-1)
    chunk_size = 1_000_000
    for start in range(0, flattened.size, chunk_size):
        if not np.all(np.isfinite(flattened[start : start + chunk_size])):
            raise ValueError(f"{name} contains nonfinite values")
    return result


def compute_scale_offset(
    X_train: npt.ArrayLike,
    *,
    mode: str,
    kind: str,
    eps: float,
) -> tuple[Float32Vector, Float32Vector]:
    """Compute train-only affine normalization arrays in physical DOF order."""

    epsilon = _positive_finite(eps, name="norm_eps")
    if mode not in _NORMALIZATION_MODES:
        raise ValueError(
            f"norm_mode must be one of {_NORMALIZATION_MODES}, got {mode!r}"
        )
    if kind not in _NORMALIZATION_KINDS:
        raise ValueError(
            f"norm_kind must be one of {_NORMALIZATION_KINDS}, got {kind!r}"
        )
    if (mode == "none") != (kind == "none"):
        raise ValueError("norm_mode and norm_kind must both be 'none' or neither")

    samples = _real_sample_matrix_view(X_train, name="X_train")
    input_size = samples.shape[1]
    if mode == "none":
        scale64 = np.ones(input_size, dtype=np.float64)
        offset64 = np.zeros(input_size, dtype=np.float64)
    else:
        axis: int | None = 0 if mode == "per_dof" else None
        if kind == "standardize":
            mean = np.mean(samples, axis=axis, dtype=np.float64)
            std = np.std(samples, axis=axis, dtype=np.float64)
            scale_value = std
            offset_value = mean
        elif kind == "maxabs":
            minimum = np.min(samples, axis=axis)
            maximum = np.max(samples, axis=axis)
            scale_value = np.maximum(np.abs(minimum), np.abs(maximum))
            offset_value = np.zeros_like(scale_value, dtype=np.float64)
        elif kind == "minmax11":
            minimum = np.min(samples, axis=axis)
            maximum = np.max(samples, axis=axis)
            scale_value = 0.5 * (maximum - minimum)
            offset_value = 0.5 * (maximum + minimum)
        elif kind == "minmax01":
            minimum = np.min(samples, axis=axis)
            maximum = np.max(samples, axis=axis)
            scale_value = maximum - minimum
            offset_value = minimum
        else:
            raise AssertionError(f"unvalidated norm_kind {kind!r}")

        if mode == "global":
            scale64 = np.full(input_size, float(scale_value), dtype=np.float64)
            offset64 = np.full(input_size, float(offset_value), dtype=np.float64)
        else:
            scale64 = np.asarray(scale_value, dtype=np.float64).copy()
            offset64 = np.asarray(offset_value, dtype=np.float64).copy()
        scale64[scale64 < epsilon] = 1.0

    if scale64.shape != (input_size,) or offset64.shape != (input_size,):
        raise RuntimeError("normalization arrays have the wrong physical shape")
    if (
        not np.all(np.isfinite(scale64))
        or not np.all(scale64 > 0.0)
        or not np.all(np.isfinite(offset64))
    ):
        raise ValueError("normalization produced invalid scale or offset")
    scale = np.ascontiguousarray(scale64, dtype=np.float32)
    offset = np.ascontiguousarray(offset64, dtype=np.float32)
    if not np.all(np.isfinite(scale)) or not np.all(scale > 0.0):
        raise ValueError("float32 normalization scale is invalid")
    if not np.all(np.isfinite(offset)):
        raise ValueError("float32 normalization offset is invalid")
    return scale, offset


class _StreamingNormalizationAccumulator:
    """Accumulate train-only normalization statistics one case at a time."""

    def __init__(
        self,
        feature_count: int,
        *,
        mode: str,
        kind: str,
        eps: float,
    ) -> None:
        self.feature_count = _positive_int(feature_count, name="feature_count")
        self.eps = _positive_finite(eps, name="norm_eps")
        if mode not in _NORMALIZATION_MODES:
            raise ValueError(
                f"norm_mode must be one of {_NORMALIZATION_MODES}, got {mode!r}"
            )
        if kind not in _NORMALIZATION_KINDS:
            raise ValueError(
                f"norm_kind must be one of {_NORMALIZATION_KINDS}, got {kind!r}"
            )
        if (mode == "none") != (kind == "none"):
            raise ValueError(
                "norm_mode and norm_kind must both be 'none' or neither"
            )
        self.mode = mode
        self.kind = kind
        self.row_count = 0
        self._minimum = np.full(
            self.feature_count, np.inf, dtype=np.float64
        )
        self._maximum = np.full(
            self.feature_count, -np.inf, dtype=np.float64
        )
        self._moment_count = 0
        if kind == "standardize" and mode == "per_dof":
            self._mean: float | Float64Vector = np.zeros(
                self.feature_count, dtype=np.float64
            )
            self._m2: float | Float64Vector = np.zeros(
                self.feature_count, dtype=np.float64
            )
        else:
            self._mean = 0.0
            self._m2 = 0.0

    def update(self, samples: npt.ArrayLike) -> None:
        matrix = _real_sample_matrix_view(samples, name="train samples")
        if matrix.shape[1] != self.feature_count:
            raise ValueError(
                "train sample feature count does not match normalization "
                f"accumulator: expected {self.feature_count}, got {matrix.shape[1]}"
            )
        self._minimum = np.minimum(self._minimum, np.min(matrix, axis=0))
        self._maximum = np.maximum(self._maximum, np.max(matrix, axis=0))
        self.row_count += int(matrix.shape[0])

        if self.kind != "standardize":
            return
        if self.mode == "global":
            batch_count = int(matrix.size)
            batch_mean: float | Float64Vector = float(
                np.mean(matrix, dtype=np.float64)
            )
            centered = matrix - float(batch_mean)
            batch_m2: float | Float64Vector = float(
                np.einsum("ij,ij->", centered, centered, dtype=np.float64)
            )
        elif self.mode == "per_dof":
            batch_count = int(matrix.shape[0])
            batch_mean = np.mean(matrix, axis=0, dtype=np.float64)
            centered = matrix - batch_mean
            batch_m2 = np.einsum(
                "ij,ij->j", centered, centered, dtype=np.float64
            )
        else:
            raise AssertionError("standardize requires global or per_dof mode")

        if self._moment_count == 0:
            self._mean = batch_mean
            self._m2 = batch_m2
            self._moment_count = batch_count
            return
        combined_count = self._moment_count + batch_count
        delta = batch_mean - self._mean
        batch_weight = float(batch_count) / float(combined_count)
        cross_weight = float(self._moment_count) * batch_weight
        self._m2 = (
            self._m2
            + batch_m2
            + cross_weight * np.asarray(delta, dtype=np.float64) ** 2
        )
        self._mean = self._mean + batch_weight * delta
        self._moment_count = combined_count
        if not np.all(np.isfinite(self._mean)) or not np.all(
            np.isfinite(self._m2)
        ):
            raise ValueError("normalization accumulation produced nonfinite values")

    @property
    def minimum(self) -> Float64Vector:
        if self.row_count <= 0:
            raise ValueError("normalization accumulator has no samples")
        return np.array(self._minimum, dtype=np.float64, order="C", copy=True)

    @property
    def maximum(self) -> Float64Vector:
        if self.row_count <= 0:
            raise ValueError("normalization accumulator has no samples")
        return np.array(self._maximum, dtype=np.float64, order="C", copy=True)

    def finalize(self) -> tuple[Float32Vector, Float32Vector]:
        if self.row_count <= 0:
            raise ValueError("cannot finalize normalization without samples")
        if self.mode == "none":
            scale64 = np.ones(self.feature_count, dtype=np.float64)
            offset64 = np.zeros(self.feature_count, dtype=np.float64)
        else:
            if self.kind == "standardize":
                if self._moment_count <= 0:
                    raise RuntimeError("standardization moments are missing")
                variance = np.asarray(self._m2, dtype=np.float64) / float(
                    self._moment_count
                )
                variance = np.maximum(variance, 0.0)
                scale_value = np.sqrt(variance)
                offset_value = np.asarray(self._mean, dtype=np.float64)
            elif self.kind == "maxabs":
                extrema = np.maximum(
                    np.abs(self._minimum), np.abs(self._maximum)
                )
                scale_value = (
                    float(np.max(extrema))
                    if self.mode == "global"
                    else extrema
                )
                offset_value = np.zeros_like(scale_value, dtype=np.float64)
            elif self.kind == "minmax11":
                minimum = (
                    float(np.min(self._minimum))
                    if self.mode == "global"
                    else self._minimum
                )
                maximum = (
                    float(np.max(self._maximum))
                    if self.mode == "global"
                    else self._maximum
                )
                scale_value = 0.5 * (maximum - minimum)
                offset_value = 0.5 * (maximum + minimum)
            elif self.kind == "minmax01":
                minimum = (
                    float(np.min(self._minimum))
                    if self.mode == "global"
                    else self._minimum
                )
                maximum = (
                    float(np.max(self._maximum))
                    if self.mode == "global"
                    else self._maximum
                )
                scale_value = maximum - minimum
                offset_value = minimum
            else:
                raise AssertionError(f"unvalidated norm_kind {self.kind!r}")

            if self.mode == "global":
                scale64 = np.full(
                    self.feature_count, float(scale_value), dtype=np.float64
                )
                offset64 = np.full(
                    self.feature_count, float(offset_value), dtype=np.float64
                )
            else:
                scale64 = np.asarray(scale_value, dtype=np.float64).copy()
                offset64 = np.asarray(offset_value, dtype=np.float64).copy()
            scale64[scale64 < self.eps] = 1.0

        if (
            scale64.shape != (self.feature_count,)
            or offset64.shape != (self.feature_count,)
            or not np.all(np.isfinite(scale64))
            or not np.all(scale64 > 0.0)
            or not np.all(np.isfinite(offset64))
        ):
            raise ValueError("normalization produced invalid scale or offset")
        scale = np.ascontiguousarray(scale64, dtype=np.float32)
        offset = np.ascontiguousarray(offset64, dtype=np.float32)
        if not np.all(np.isfinite(scale)) or not np.all(scale > 0.0):
            raise ValueError("float32 normalization scale is invalid")
        if not np.all(np.isfinite(offset)):
            raise ValueError("float32 normalization offset is invalid")
        return scale, offset


def _local_shape(local_shape: Sequence[int]) -> tuple[int, int]:
    if isinstance(local_shape, (str, bytes)) or not isinstance(local_shape, Sequence):
        raise TypeError("local_shape must be [Ny_local, Nx_local]")
    if len(local_shape) != 2:
        raise ValueError("local_shape must contain Ny_local and Nx_local")
    ny_local = _positive_int(local_shape[0], name="Ny_local")
    nx_local = _positive_int(local_shape[1], name="Nx_local")
    return ny_local, nx_local


def local_physical_points(local_shape: Sequence[int]) -> Float64Matrix:
    """Return local cell centers in x-fast C order."""

    ny_local, nx_local = _local_shape(local_shape)
    x_local = (np.arange(nx_local, dtype=np.float64) + 0.5) / nx_local
    y_local = (np.arange(ny_local, dtype=np.float64) + 0.5) / ny_local
    X, Y = np.meshgrid(x_local, y_local, indexing="xy")
    points = np.column_stack([X.ravel(order="C"), Y.ravel(order="C")])
    return np.ascontiguousarray(points, dtype=np.float64)


def _sliding_support_mask(
    neighborhoods: Sequence[Sequence[int]],
    *,
    output_size: int,
    block_width: int,
    block_stride: int,
) -> np.ndarray:
    hidden_size = block_width + block_stride * (output_size - 1)
    mask = np.zeros((output_size, hidden_size), dtype=bool)
    for output_row, neighbors in enumerate(neighborhoods):
        for neighbor in neighbors:
            start = neighbor * block_stride
            mask[output_row, start : start + block_width] = True
    return mask


def _old_mask(
    local_shape: Sequence[int], *, block_width: int, block_stride: int
) -> np.ndarray:
    ny_local, nx_local = _local_shape(local_shape)
    neighborhoods: list[list[int]] = []
    for j in range(ny_local):
        for i in range(nx_local):
            neighbors = [i + j * nx_local]
            if i > 0:
                neighbors.append(i - 1 + j * nx_local)
            if i + 1 < nx_local:
                neighbors.append(i + 1 + j * nx_local)
            if j > 0:
                neighbors.append(i + (j - 1) * nx_local)
            if j + 1 < ny_local:
                neighbors.append(i + (j + 1) * nx_local)
            neighborhoods.append(sorted(neighbors))
    return _sliding_support_mask(
        neighborhoods,
        output_size=nx_local * ny_local,
        block_width=block_width,
        block_stride=block_stride,
    )


def _knn_mask(
    local_shape: Sequence[int],
    *,
    k: int,
    block_width: int,
    block_stride: int,
) -> np.ndarray:
    points = local_physical_points(local_shape)
    output_size = points.shape[0]
    if k < 1 or k > output_size:
        raise ValueError(f"mask_k must satisfy 1 <= mask_k <= {output_size}")
    point_indices = np.arange(output_size, dtype=np.int64)
    neighborhoods: list[list[int]] = []
    for row in range(output_size):
        differences = points - points[row]
        distances_squared = np.sum(differences * differences, axis=1)
        ordering = np.lexsort((point_indices, distances_squared))
        neighborhoods.append(ordering[:k].astype(np.int64).tolist())
    return _sliding_support_mask(
        neighborhoods,
        output_size=output_size,
        block_width=block_width,
        block_stride=block_stride,
    )


def _one_band_mask(
    local_shape: Sequence[int], *, block_width: int, hidden_size: int
) -> np.ndarray:
    ny_local, nx_local = _local_shape(local_shape)
    output_size = nx_local * ny_local
    if block_width < 1 or block_width > hidden_size:
        raise ValueError("1band requires 1 <= mask_b <= mask_db")
    mask = np.zeros((output_size, hidden_size), dtype=bool)
    maximum_start = hidden_size - block_width
    for row in range(output_size):
        if output_size == 1:
            start = 0
        else:
            start = round(row * maximum_start / (output_size - 1))
        mask[row, start : start + block_width] = True
    return mask


def _validate_connectivity(
    connectivity: npt.ArrayLike,
    *,
    out_features: int,
    in_features: int,
) -> np.ndarray:
    source = np.asarray(connectivity)
    if source.dtype.kind not in ("i", "u"):
        raise TypeError("connectivity must have an integer dtype")
    if source.ndim != 2 or source.shape[0] != 2 or source.shape[1] == 0:
        raise ValueError("connectivity must have nonempty shape (2, nnz)")
    result = np.ascontiguousarray(source, dtype=np.int64)
    rows = result[0]
    columns = result[1]
    if np.any(rows < 0) or np.any(rows >= out_features):
        raise ValueError("connectivity contains an output-row index out of bounds")
    if np.any(columns < 0) or np.any(columns >= in_features):
        raise ValueError("connectivity contains an input-column index out of bounds")
    pairs = list(zip(rows.tolist(), columns.tolist(), strict=True))
    if len(pairs) != len(set(pairs)):
        raise ValueError("connectivity contains duplicate (row, column) entries")
    counts = np.bincount(rows, minlength=out_features)
    if counts.size != out_features or np.any(counts == 0):
        raise ValueError("every output row must have at least one connection")
    ordering = np.lexsort((columns, rows))
    return np.ascontiguousarray(result[:, ordering], dtype=np.int64)


def build_mask(
    local_shape: Sequence[int],
    mask_type: str,
    mask_k: int = 0,
    mask_b: int = 100,
    mask_db: int = 10,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64]]:
    """Build one approved deterministic decoder mask and connectivity."""

    ny_local, nx_local = _local_shape(local_shape)
    output_size = nx_local * ny_local
    block_width = _positive_int(mask_b, name="mask_b")
    hidden_or_stride = _positive_int(mask_db, name="mask_db")
    if mask_type == "old":
        mask = _old_mask(
            (ny_local, nx_local),
            block_width=block_width,
            block_stride=hidden_or_stride,
        )
    elif mask_type == "knn":
        k = _positive_int(mask_k, name="mask_k")
        mask = _knn_mask(
            (ny_local, nx_local),
            k=k,
            block_width=block_width,
            block_stride=hidden_or_stride,
        )
    elif mask_type == "1band":
        mask = _one_band_mask(
            (ny_local, nx_local),
            block_width=block_width,
            hidden_size=hidden_or_stride,
        )
    else:
        raise ValueError(f"mask_type must be one of {_MASK_TYPES}, got {mask_type!r}")
    mask = np.ascontiguousarray(mask, dtype=bool)
    if mask.shape[0] != output_size or not np.all(np.any(mask, axis=1)):
        raise RuntimeError("mask construction did not connect every output row")
    rows, columns = np.nonzero(mask)
    connectivity = np.vstack([rows, columns]).astype(np.int64, copy=False)
    connectivity = _validate_connectivity(
        connectivity,
        out_features=mask.shape[0],
        in_features=mask.shape[1],
    )
    return mask, connectivity


def _torch_from_array(
    array: npt.ArrayLike,
    *,
    dtype: torch.dtype,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Create a copied tensor without relying on the optional NumPy C bridge."""

    if dtype == torch.float32:
        numpy_dtype = np.dtype(np.float32)
    elif dtype == torch.int64:
        numpy_dtype = np.dtype(np.int64)
    elif dtype == torch.bool:
        numpy_dtype = np.dtype(np.bool_)
    else:
        raise TypeError(f"unsupported conversion dtype {dtype}")
    contiguous = np.ascontiguousarray(array, dtype=numpy_dtype)
    tensor = torch.frombuffer(memoryview(contiguous), dtype=dtype)
    tensor = tensor.reshape(contiguous.shape).clone()
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def _tensor_to_array(
    tensor: torch.Tensor,
    *,
    dtype: npt.DTypeLike = np.float32,
) -> np.ndarray:
    """Copy a contiguous tensor through storage bytes into a NumPy array."""

    cpu = tensor.detach().to(device="cpu").contiguous().clone()
    if cpu.dtype == torch.float32:
        storage_dtype = np.dtype(np.float32)
    elif cpu.dtype == torch.float64:
        storage_dtype = np.dtype(np.float64)
    elif cpu.dtype == torch.int64:
        storage_dtype = np.dtype(np.int64)
    elif cpu.dtype == torch.bool:
        storage_dtype = np.dtype(np.bool_)
    elif cpu.dtype == torch.uint8:
        storage_dtype = np.dtype(np.uint8)
    else:
        return np.asarray(cpu.tolist(), dtype=dtype)
    raw = bytes(cpu.untyped_storage())
    result = np.frombuffer(raw, dtype=storage_dtype, count=cpu.numel())
    result = result.reshape(tuple(cpu.shape)).copy()
    return np.asarray(result, dtype=dtype)


def _activation_module(name: str) -> nn.Module:
    if name == "silu":
        return nn.SiLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"activation must be one of {_ACTIVATIONS}, got {name!r}")


class SparseLinear(nn.Module):
    """A trainable linear map with one value per fixed canonical CSR entry."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        connectivity: npt.ArrayLike,
    ) -> None:
        super().__init__()
        self.in_features = _positive_int(in_features, name="in_features")
        self.out_features = _positive_int(out_features, name="out_features")
        canonical = _validate_connectivity(
            connectivity,
            out_features=self.out_features,
            in_features=self.in_features,
        )
        rows = canonical[0]
        columns = canonical[1]
        row_counts = np.bincount(rows, minlength=self.out_features)
        crow_indices = np.concatenate(
            [np.zeros(1, dtype=np.int64), np.cumsum(row_counts, dtype=np.int64)]
        )
        self.register_buffer(
            "crow_indices",
            _torch_from_array(crow_indices, dtype=torch.int64),
        )
        self.register_buffer(
            "col_indices",
            _torch_from_array(columns, dtype=torch.int64),
        )
        self.weight = nn.Parameter(torch.empty(canonical.shape[1]))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_features))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        counts = self.crow_indices[1:] - self.crow_indices[:-1]
        counts_float = torch.clamp(counts.to(dtype=torch.float32), min=1.0)
        bounds = torch.rsqrt(counts_float)
        row_indices = torch.repeat_interleave(
            torch.arange(self.out_features, device=self.weight.device),
            counts,
        )
        with torch.no_grad():
            self.weight.uniform_(-1.0, 1.0)
            self.weight.mul_(bounds[row_indices])
            if self.bias is not None:
                self.bias.uniform_(-1.0, 1.0)
                self.bias.mul_(bounds)

    @property
    def sparse_weight(self) -> torch.Tensor:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Sparse CSR tensor support is in beta state.*",
                category=UserWarning,
            )
            return torch.sparse_csr_tensor(
                self.crow_indices,
                self.col_indices,
                self.weight,
                size=(self.out_features, self.in_features),
                device=self.weight.device,
                dtype=self.weight.dtype,
            )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.shape[-1] != self.in_features:
            raise ValueError(
                f"SparseLinear expected final dimension {self.in_features}, "
                f"got {inputs.shape[-1]}"
            )
        batch_shape = inputs.shape[:-1]
        flattened = inputs.reshape(-1, self.in_features)
        output = torch.sparse.mm(self.sparse_weight, flattened.t()).t()
        if self.bias is not None:
            output = output + self.bias
        return output.reshape(*batch_shape, self.out_features)

    def effective_weight_csr(self) -> sp.csr_matrix:
        values = _tensor_to_array(self.weight, dtype=np.float32).reshape(-1)
        columns = _tensor_to_array(self.col_indices, dtype=np.int64).reshape(-1)
        pointers = _tensor_to_array(self.crow_indices, dtype=np.int64).reshape(-1)
        matrix = sp.csr_matrix(
            (values, columns, pointers),
            shape=(self.out_features, self.in_features),
            dtype=np.float32,
        )
        matrix.sum_duplicates()
        matrix.sort_indices()
        return matrix


def _normalization_buffers(
    input_size: int,
    scale: npt.ArrayLike,
    offset: npt.ArrayLike,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(scale, torch.Tensor):
        scale_array = _tensor_to_array(scale, dtype=np.float32)
    else:
        scale_array = np.asarray(scale, dtype=np.float32)
    if isinstance(offset, torch.Tensor):
        offset_array = _tensor_to_array(offset, dtype=np.float32)
    else:
        offset_array = np.asarray(offset, dtype=np.float32)
    scale_array = np.ascontiguousarray(scale_array, dtype=np.float32)
    offset_array = np.ascontiguousarray(offset_array, dtype=np.float32)
    expected_shape = (input_size,)
    if scale_array.shape != expected_shape or offset_array.shape != expected_shape:
        raise ValueError(f"scale and offset must both have shape {expected_shape}")
    if (
        not np.all(np.isfinite(scale_array))
        or not np.all(scale_array > 0.0)
        or not np.all(np.isfinite(offset_array))
    ):
        raise ValueError("scale and offset must be finite with positive scale")
    return (
        _torch_from_array(scale_array, dtype=torch.float32),
        _torch_from_array(offset_array, dtype=torch.float32),
    )


class Encoder(nn.Module):
    """Physical-input encoder with optional structured first hidden layer."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int],
        latent_size: int,
        activation: str,
        scale: npt.ArrayLike,
        offset: npt.ArrayLike,
        layer_type: str = "dense",
        mask: npt.ArrayLike | None = None,
        connectivity: npt.ArrayLike | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.input_size = _positive_int(input_size, name="input_size")
        self.latent_size = _positive_int(latent_size, name="latent_size")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {_ACTIVATIONS}")
        if layer_type not in _LAYER_TYPES:
            raise ValueError(f"encoder layer_type must be one of {_LAYER_TYPES}")
        if not isinstance(bias, bool):
            raise TypeError("bias must be bool")
        checked_hidden: list[int] = []
        for index, hidden_size in enumerate(hidden_sizes):
            checked_hidden.append(
                _positive_int(hidden_size, name=f"hidden_sizes[{index}]")
            )
        if layer_type in ("prune", "sparse") and len(checked_hidden) != 1:
            raise ValueError(
                "structured encoder requires exactly one effective hidden layer"
            )

        scale_tensor, offset_tensor = _normalization_buffers(
            self.input_size, scale, offset
        )
        self.register_buffer("scale", scale_tensor)
        self.register_buffer("offset", offset_tensor)
        self.activation_name = activation
        self.layer_type = layer_type
        self.hidden_sizes = tuple(checked_hidden)
        self.final_bias = bias

        linears: list[nn.Module] = []
        previous_size = self.input_size
        for index, hidden_size in enumerate(checked_hidden):
            if index == 0 and layer_type == "sparse":
                if connectivity is None:
                    raise ValueError("sparse encoder requires connectivity")
                linear: nn.Module = SparseLinear(
                    previous_size,
                    hidden_size,
                    bias=True,
                    connectivity=connectivity,
                )
            else:
                linear = nn.Linear(previous_size, hidden_size, bias=True)
                if index == 0 and layer_type == "prune":
                    if mask is None:
                        raise ValueError("pruned encoder requires a mask")
                    mask_array = np.asarray(mask, dtype=bool)
                    expected_shape = (hidden_size, previous_size)
                    if mask_array.shape != expected_shape:
                        raise ValueError(
                            f"encoder mask must have shape {expected_shape}, "
                            f"got {mask_array.shape}"
                        )
                    prune.custom_from_mask(
                        linear,
                        name="weight",
                        mask=_torch_from_array(mask_array, dtype=torch.bool),
                    )
            linears.append(linear)
            previous_size = hidden_size
        linears.append(nn.Linear(previous_size, self.latent_size, bias=bias))
        self.linear_layers = nn.ModuleList(linears)
        self.activation = _activation_module(activation)

    @property
    def layer_dimensions(self) -> list[int]:
        return [self.input_size, *self.hidden_sizes, self.latent_size]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = (x - self.offset) / self.scale
        final_index = len(self.linear_layers) - 1
        for index, linear in enumerate(self.linear_layers):
            hidden = linear(hidden)
            if index != final_index:
                hidden = self.activation(hidden)
        return hidden


class Decoder(nn.Module):
    """One-hidden-layer decoder whose public output is physical state."""

    def __init__(
        self,
        latent_size: int,
        hidden_size: int,
        output_size: int,
        activation: str,
        scale: npt.ArrayLike,
        offset: npt.ArrayLike,
        layer_type: str = "prune",
        mask: npt.ArrayLike | None = None,
        connectivity: npt.ArrayLike | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.latent_size = _positive_int(latent_size, name="latent_size")
        self.hidden_size = _positive_int(hidden_size, name="hidden_size")
        self.output_size = _positive_int(output_size, name="output_size")
        if activation not in _ACTIVATIONS:
            raise ValueError(f"activation must be one of {_ACTIVATIONS}")
        if layer_type not in _LAYER_TYPES:
            raise ValueError(f"decoder layer_type must be one of {_LAYER_TYPES}")
        if not isinstance(bias, bool):
            raise TypeError("bias must be bool")
        scale_tensor, offset_tensor = _normalization_buffers(
            self.output_size, scale, offset
        )
        self.register_buffer("scale", scale_tensor)
        self.register_buffer("offset", offset_tensor)
        self.activation_name = activation
        self.layer_type = layer_type
        self.final_bias = bias

        first = nn.Linear(self.latent_size, self.hidden_size, bias=True)
        if layer_type == "sparse":
            if connectivity is None:
                raise ValueError("sparse decoder requires connectivity")
            final: nn.Module = SparseLinear(
                self.hidden_size,
                self.output_size,
                bias=bias,
                connectivity=connectivity,
            )
        else:
            final = nn.Linear(self.hidden_size, self.output_size, bias=bias)
            if layer_type == "prune":
                if mask is None:
                    raise ValueError("pruned decoder requires a mask")
                mask_array = np.asarray(mask, dtype=bool)
                expected_shape = (self.output_size, self.hidden_size)
                if mask_array.shape != expected_shape:
                    raise ValueError(
                        f"decoder mask must have shape {expected_shape}, "
                        f"got {mask_array.shape}"
                    )
                prune.custom_from_mask(
                    final,
                    name="weight",
                    mask=_torch_from_array(mask_array, dtype=torch.bool),
                )
        self.linear_layers = nn.ModuleList([first, final])
        self.activation = _activation_module(activation)

    @property
    def layer_dimensions(self) -> list[int]:
        return [self.latent_size, self.hidden_size, self.output_size]

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        hidden = self.activation(self.linear_layers[0](z))
        normalized = self.linear_layers[1](hidden)
        return self.scale * normalized + self.offset


def count_active_parameters(model: nn.Module) -> int:
    """Count structural trainable values, excluding fixed masked zeros."""

    total = 0
    for module in model.modules():
        if isinstance(module, SparseLinear):
            total += int(module.weight.numel())
            if module.bias is not None:
                total += int(module.bias.numel())
        elif isinstance(module, nn.Linear):
            if hasattr(module, "weight_mask"):
                total += int(torch.count_nonzero(module.weight_mask).item())
            else:
                total += int(module.weight.numel())
            if module.bias is not None:
                total += int(module.bias.numel())
    return total


def relative_frobenius_reconstruction_error(
    actual: npt.ArrayLike,
    reconstructed: npt.ArrayLike,
) -> float:
    """Compute relative Frobenius reconstruction error."""

    actual_array = _real_sample_matrix(actual, name="actual")
    reconstructed_array = _real_sample_matrix(reconstructed, name="reconstructed")
    if reconstructed_array.shape != actual_array.shape:
        raise ValueError("actual and reconstructed must have the same sample shape")
    numerator = float(np.linalg.norm(reconstructed_array - actual_array))
    denominator = float(np.linalg.norm(actual_array))
    if denominator == 0.0:
        raise ValueError("reconstruction error is undefined for zero-norm samples")
    result = numerator / denominator
    if not math.isfinite(result):
        raise ValueError("reconstruction error is nonfinite")
    return result


def _layout_metadata(layout: TrainingLayout) -> dict[str, Any]:
    if not isinstance(layout, TrainingLayout):
        raise TypeError("layout must be TrainingLayout")
    return {
        "grid": layout.grid.to_canonical_dict(),
        "decomposition": layout.subdomains.to_canonical_dict(),
        "state_layout": layout.state_layout.to_canonical_dict(),
    }


def _require_matching_layout(
    reference: TrainingLayout,
    other: TrainingLayout,
    *,
    location: str,
) -> None:
    reference_metadata = _layout_metadata(reference)
    other_metadata = _layout_metadata(other)
    for key in ("grid", "decomposition", "state_layout"):
        if other_metadata[key] != reference_metadata[key]:
            raise ValueError(f"layout mismatch for {location}: {key}")


def _case_record(case: FOMCaseData) -> dict[str, Any]:
    snapshot_count = int(case.times.size)
    return {
        "case_id": case.case_id,
        "config_sha256": case.config_sha256,
        "snapshot_count": snapshot_count,
        "sample_count": snapshot_count * case.layout.subdomains.nsub,
    }


def _json_mapping(value: Any, *, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{location} must be a JSON object")
    return value


def _validate_manifest_cases(
    manifest: Mapping[str, Any],
    split_name: str,
    selected_records: Sequence[Mapping[str, Any]],
) -> None:
    splits = _json_mapping(manifest.get("splits"), location="manifest.splits")
    if split_name not in splits:
        raise ValueError(f"manifest is missing configured split {split_name!r}")
    split = _json_mapping(splits[split_name], location=f"manifest.splits.{split_name}")
    entries = split.get("cases")
    if not isinstance(entries, list):
        raise TypeError(f"manifest.splits.{split_name}.cases must be a list")
    entries_by_id: dict[str, Mapping[str, Any]] = {}
    for index, value in enumerate(entries):
        entry = _json_mapping(
            value, location=f"manifest.splits.{split_name}.cases[{index}]"
        )
        case_id = entry.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(
                f"manifest.splits.{split_name}.cases[{index}].case_id "
                "must be a nonempty string"
            )
        if case_id in entries_by_id:
            raise ValueError(
                f"manifest split {split_name!r} has duplicate case ID " f"{case_id!r}"
            )
        entries_by_id[case_id] = entry
    for record in selected_records:
        case_id = str(record["case_id"])
        entry = entries_by_id.get(case_id)
        if entry is None:
            raise ValueError(
                f"selected case ID {case_id!r} is absent from manifest split "
                f"{split_name!r}"
            )
        actual_hash = str(record["config_sha256"])
        if entry.get("config_sha256") != actual_hash:
            raise ValueError(f"manifest config_sha256 mismatch for case {case_id!r}")


def build_dataset_metadata(
    results_root: Path,
    dataset_identifier: str | None,
    layout: TrainingLayout,
    split_names: Mapping[str, str],
    case_records_by_role: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Return compact metadata derived from the selected dataset cases."""

    roles = ("train", "validation", "test")
    for role in roles:
        if role not in split_names or role not in case_records_by_role:
            raise ValueError(f"missing dataset provenance role {role!r}")
    root = Path(results_root).expanduser().resolve()
    manifest_path = root / "manifest.json"
    manifest_sha256: str | None = None
    if manifest_path.exists() or manifest_path.is_symlink():
        if not manifest_path.is_file():
            raise ValueError(f"manifest path must be a regular file: {manifest_path}")
        manifest = read_json(manifest_path)
        if manifest.get("schema_version") != _FOM_MANIFEST_SCHEMA:
            raise ValueError(
                "unsupported FOM dataset manifest schema_version: expected "
                f"{_FOM_MANIFEST_SCHEMA!r}, got "
                f"{manifest.get('schema_version')!r}"
            )
        manifest_identifier = _portable_identifier(
            manifest.get("dataset_name"), location="manifest.dataset_name"
        )
        if dataset_identifier is not None:
            explicit_identifier = _portable_identifier(
                dataset_identifier, location="dataset_identifier"
            )
            if explicit_identifier != manifest_identifier:
                raise ValueError(
                    "dataset_identifier does not match manifest.dataset_name"
                )
        identifier = manifest_identifier
        for role in roles:
            _validate_manifest_cases(
                manifest,
                split_names[role],
                case_records_by_role[role],
            )
        manifest_sha256 = sha256_file(manifest_path)
    else:
        if dataset_identifier is None:
            raise ValueError(
                "dataset_identifier is required when manifest.json is absent"
            )
        identifier = _portable_identifier(
            dataset_identifier, location="dataset_identifier"
        )

    fingerprint_splits = {
        role: {
            "name": split_names[role],
            "cases": [dict(record) for record in case_records_by_role[role]],
        }
        for role in roles
    }
    fingerprint_input = {
        "schema_version": _FINGERPRINT_SCHEMA,
        "identifier": identifier,
        "layout": _layout_metadata(layout),
        "splits": fingerprint_splits,
    }
    fingerprint = stable_json_hash(fingerprint_input)
    dataset: dict[str, Any] = {
        "metadata_schema_version": _DATASET_METADATA_SCHEMA,
        "identifier": identifier,
        "fingerprint": fingerprint,
        "fingerprint_schema_version": _FINGERPRINT_SCHEMA,
        "train_split": split_names["train"],
        "validation_split": split_names["validation"],
        "test_split": split_names["test"],
    }
    for role in roles:
        records = case_records_by_role[role]
        dataset[f"{role}_case_count"] = len(records)
        dataset[f"{role}_snapshot_count"] = sum(
            int(record["snapshot_count"]) for record in records
        )
        dataset[f"{role}_sample_count"] = sum(
            int(record["sample_count"]) for record in records
        )
        dataset[f"{role}_selection_fingerprint"] = stable_json_hash(
            fingerprint_splits[role]
        )
    if manifest_sha256 is not None:
        dataset["manifest_sha256"] = manifest_sha256
    return dataset


def _select_case_directories(
    args: argparse.Namespace,
) -> dict[str, tuple[Path, ...]]:
    train_directories = list_case_dirs(
        args.results_root,
        args.train_split,
        case_start=args.train_case_start,
        case_end=args.train_case_end,
        case_ids=args.train_case_ids,
    )
    if len(train_directories) == 0:
        raise ValueError(
            f"selected train split {args.train_split!r} must contain at least one case"
        )
    selected: dict[str, tuple[Path, ...]] = {"train": train_directories}

    if args.val_mode == "train":
        selected["validation"] = train_directories
    else:
        validation_directories = list_case_dirs(
            args.results_root,
            args.val_split,
            case_start=args.val_case_start,
            case_end=args.val_case_end,
            case_ids=args.val_case_ids,
        )
        if len(validation_directories) == 0:
            raise ValueError(
                f"selected validation split {args.val_split!r} must contain "
                "at least one case"
            )
        selected["validation"] = validation_directories

    if args.test_mode == "train":
        selected["test"] = train_directories
    else:
        test_directories = list_case_dirs(
            args.results_root,
            args.test_split,
            case_start=args.test_case_start,
            case_end=args.test_case_end,
            case_ids=args.test_case_ids,
        )
        if len(test_directories) == 0:
            raise ValueError(
                f"selected test split {args.test_split!r} must contain at least one case"
            )
        selected["test"] = test_directories
    return selected


class _VerificationProbeAccumulator:
    """Retain only the original float64 rows needed by artifact verification."""

    def __init__(self, total_rows: int, feature_count: int) -> None:
        self.total_rows = _positive_int(total_rows, name="total_rows")
        self.feature_count = _positive_int(feature_count, name="feature_count")
        self.middle_index = self.total_rows // 2
        self._first: Float64Vector | None = None
        self._middle: Float64Vector | None = None
        self._last: Float64Vector | None = None

    def update(self, samples: npt.ArrayLike, *, row_start: int) -> None:
        matrix = _real_sample_matrix_view(samples, name="verification samples")
        if matrix.shape[1] != self.feature_count:
            raise ValueError(
                "verification sample feature count does not match prepared data"
            )
        start = int(row_start)
        end = start + int(matrix.shape[0])
        if start < 0 or end > self.total_rows:
            raise ValueError("verification sample row range is out of bounds")
        if start == 0:
            self._first = np.array(matrix[0], dtype=np.float64, copy=True)
        if start <= self.middle_index < end:
            self._middle = np.array(
                matrix[self.middle_index - start], dtype=np.float64, copy=True
            )
        self._last = np.array(matrix[-1], dtype=np.float64, copy=True)

    def finalize(
        self,
        *,
        minimum: npt.ArrayLike | None = None,
        maximum: npt.ArrayLike | None = None,
    ) -> Float64Matrix:
        if self._first is None or self._middle is None or self._last is None:
            raise RuntimeError("verification probes are incomplete")
        if (minimum is None) != (maximum is None):
            raise ValueError("verification extrema must be provided together")
        if self.total_rows <= 2:
            rows = [self._first]
            if self.total_rows == 2:
                rows.append(self._last)
            result = np.ascontiguousarray(
                np.stack(rows, axis=0), dtype=np.float64
            )
            if not np.all(np.isfinite(result)):
                raise ValueError("verification probes contain nonfinite values")
            return result
        rows: list[np.ndarray] = [self._first]
        if minimum is not None and maximum is not None:
            minimum_array = np.asarray(minimum, dtype=np.float64)
            maximum_array = np.asarray(maximum, dtype=np.float64)
            expected_shape = (self.feature_count,)
            if (
                minimum_array.shape != expected_shape
                or maximum_array.shape != expected_shape
            ):
                raise ValueError("verification extrema have the wrong shape")
            rows.extend([minimum_array, self._middle, maximum_array])
        else:
            rows.append(self._middle)
        rows.append(self._last)
        result = np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float64)
        if not np.all(np.isfinite(result)):
            raise ValueError("verification probes contain nonfinite values")
        return result


class _PreparedTrainingData:
    __slots__ = (
        "layout",
        "records_by_role",
        "tensors_by_field",
        "normalization_by_field",
        "consistency_by_field",
    )

    def __init__(
        self,
        *,
        layout: TrainingLayout,
        records_by_role: dict[str, list[dict[str, Any]]],
        tensors_by_field: dict[FieldName, dict[str, torch.Tensor]],
        normalization_by_field: dict[FieldName, dict[str, Any]],
        consistency_by_field: dict[FieldName, dict[str, Float64Matrix]],
    ) -> None:
        self.layout = layout
        self.records_by_role = records_by_role
        self.tensors_by_field = tensors_by_field
        self.normalization_by_field = normalization_by_field
        self.consistency_by_field = consistency_by_field


def _stored_snapshot_count_hint(case_directory: Path) -> int:
    case_dir = Path(case_directory).expanduser().resolve()
    config = _json_mapping(
        read_json(case_dir / "config.json"),
        location=f"{case_dir}.config",
    )
    config_time = _json_mapping(
        config.get("time"), location=f"{case_dir}.config.time"
    )
    try:
        expected_snapshots = TimeConfig(
            t0=config_time["t0"],
            T=config_time["T"],
            dt=config_time["dt"],
            include_t0=config_time.get("include_t0", True),
        ).num_snapshots
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{case_dir}: invalid config time metadata") from exc

    summary = _json_mapping(
        read_json(case_dir / "summary.json"),
        location=f"{case_dir}.summary",
    )
    time_record = _json_mapping(
        summary.get("time"), location=f"{case_dir}.summary.time"
    )
    value = time_record.get("stored_snapshots")
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{case_dir}: summary.time.stored_snapshots must be an integer"
        )
    snapshot_count = int(value)
    if snapshot_count <= 0:
        raise ValueError(
            f"{case_dir}: summary.time.stored_snapshots must be positive"
        )
    if snapshot_count != expected_snapshots:
        raise ValueError(
            f"{case_dir}: summary.time.stored_snapshots {snapshot_count} does "
            f"not match config time count {expected_snapshots}"
        )
    return snapshot_count


def _copy_samples_to_float32_tensor(
    destination: torch.Tensor,
    samples: np.ndarray,
) -> None:
    if (
        destination.device.type != "cpu"
        or destination.dtype != torch.float32
        or destination.ndim != 2
    ):
        raise TypeError("prepared destination must be a CPU float32 matrix")
    if (
        samples.dtype != np.float64
        or samples.ndim != 2
        or not samples.flags.c_contiguous
    ):
        raise TypeError("case samples must be a C-contiguous float64 matrix")
    if tuple(destination.shape) != samples.shape:
        raise ValueError(
            f"prepared destination shape {tuple(destination.shape)} does not "
            f"match case samples {samples.shape}"
        )
    source = torch.frombuffer(memoryview(samples), dtype=torch.float64).reshape(
        samples.shape
    )
    destination.copy_(source)
    if not bool(torch.isfinite(destination).all().item()):
        raise ValueError("float32 training conversion produced nonfinite values")


def _prepare_training_data(
    selected_paths: Mapping[str, Sequence[Path]],
    *,
    fields: Sequence[str],
    norm_mode: str,
    norm_kind: str,
    norm_eps: float,
    validation_uses_train: bool = False,
    test_uses_train: bool = False,
) -> _PreparedTrainingData:
    """Load each unique case once into final field/split float32 tensors."""

    requested_fields = _validate_fields(fields)
    roles = ("train", "validation", "test")
    for role in roles:
        if role not in selected_paths:
            raise ValueError(f"selected_paths is missing role {role!r}")
        if len(selected_paths[role]) == 0:
            raise ValueError(f"selected {role} paths must not be empty")

    reuse_by_role = {
        "train": False,
        "validation": bool(validation_uses_train),
        "test": bool(test_uses_train),
    }
    for role in ("validation", "test"):
        if reuse_by_role[role] and tuple(selected_paths[role]) != tuple(
            selected_paths["train"]
        ):
            raise RuntimeError(f"{role} train-reuse paths do not match train paths")
    independent_roles = tuple(
        role for role in roles if not reuse_by_role[role]
    )

    resolved_paths_by_role: dict[str, tuple[Path, ...]] = {}
    snapshot_hints_by_role: dict[str, tuple[int, ...]] = {}
    path_roles: dict[Path, str] = {}
    for role in independent_roles:
        resolved_paths = tuple(
            Path(path).expanduser().resolve() for path in selected_paths[role]
        )
        for path in resolved_paths:
            prior_role = path_roles.get(path)
            if prior_role is not None:
                raise ValueError(
                    f"resolved case path overlap: {path} appears in "
                    f"{prior_role} and {role}"
                )
            path_roles[path] = role
        resolved_paths_by_role[role] = resolved_paths
        snapshot_hints_by_role[role] = tuple(
            _stored_snapshot_count_hint(path) for path in resolved_paths
        )

    records_by_role: dict[str, list[dict[str, Any]]] = {
        role: [] for role in roles
    }
    id_roles: dict[str, str] = {}
    reference_layout: TrainingLayout | None = None
    tensors_by_field: dict[FieldName, dict[str, torch.Tensor]] = {}
    normalizers: dict[FieldName, _StreamingNormalizationAccumulator] = {}
    probes: dict[FieldName, dict[str, _VerificationProbeAccumulator]] = {}
    row_offsets: dict[str, int] = {}
    expected_rows_by_role: dict[str, int] = {}

    for role in independent_roles:
        paths = resolved_paths_by_role[role]
        hints = snapshot_hints_by_role[role]
        for path, snapshot_hint in zip(paths, hints, strict=True):
            case = load_fom_case(path)
            prior_id_role = id_roles.get(case.case_id)
            if prior_id_role is not None:
                raise ValueError(
                    "case ID overlap: "
                    f"{case.case_id!r} appears in {prior_id_role} and {role}"
                )
            id_roles[case.case_id] = role
            if reference_layout is None:
                reference_layout = case.layout
                subdomains = reference_layout.subdomains
                expected_rows_by_role = {
                    selected_role: sum(snapshot_hints_by_role[selected_role])
                    * subdomains.nsub
                    for selected_role in independent_roles
                }
                row_offsets = {
                    selected_role: 0 for selected_role in independent_roles
                }
                tensors_by_field = {
                    field: {
                        selected_role: torch.empty(
                            (
                                expected_rows_by_role[selected_role],
                                subdomains.N_local,
                            ),
                            dtype=torch.float32,
                            device="cpu",
                        )
                        for selected_role in independent_roles
                    }
                    for field in requested_fields
                }
                normalizers = {
                    field: _StreamingNormalizationAccumulator(
                        subdomains.N_local,
                        mode=norm_mode,
                        kind=norm_kind,
                        eps=float(norm_eps),
                    )
                    for field in requested_fields
                }
                probes = {
                    field: {
                        selected_role: _VerificationProbeAccumulator(
                            expected_rows_by_role[selected_role],
                            subdomains.N_local,
                        )
                        for selected_role in independent_roles
                    }
                    for field in requested_fields
                }
            else:
                _require_matching_layout(
                    reference_layout,
                    case.layout,
                    location=f"{role} case {case.case_id!r}",
                )
            actual_snapshots = int(case.times.size)
            if actual_snapshots != snapshot_hint:
                raise ValueError(
                    f"{case.case_dir}: summary snapshot hint {snapshot_hint} "
                    f"does not match loaded snapshot count {actual_snapshots}"
                )
            if reference_layout is None:
                raise RuntimeError("prepared layout was not initialized")
            sample_rows = actual_snapshots * reference_layout.subdomains.nsub
            row_start = row_offsets[role]
            row_end = row_start + sample_rows
            if row_end > expected_rows_by_role[role]:
                raise RuntimeError(f"{role} prepared sample buffer overflow")
            records_by_role[role].append(_case_record(case))
            for field in requested_fields:
                case_samples = collect_case_field_samples(case, field)
                if case_samples.shape != (
                    sample_rows,
                    reference_layout.subdomains.N_local,
                ):
                    raise RuntimeError(
                        f"{field} case sample shape {case_samples.shape} is invalid"
                    )
                if role == "train":
                    normalizers[field].update(case_samples)
                probes[field][role].update(case_samples, row_start=row_start)
                _copy_samples_to_float32_tensor(
                    tensors_by_field[field][role][row_start:row_end],
                    case_samples,
                )
                del case_samples
            row_offsets[role] = row_end
            del case

    if reference_layout is None:
        raise RuntimeError("nonempty split checks produced no layout")
    for role in independent_roles:
        if row_offsets[role] != expected_rows_by_role[role]:
            raise RuntimeError(
                f"{role} prepared {row_offsets[role]} rows, expected "
                f"{expected_rows_by_role[role]}"
            )

    for role in ("validation", "test"):
        if reuse_by_role[role]:
            records_by_role[role] = list(records_by_role["train"])
            for field in requested_fields:
                tensors_by_field[field][role] = tensors_by_field[field]["train"]

    normalization_by_field: dict[FieldName, dict[str, Any]] = {}
    consistency_by_field: dict[FieldName, dict[str, Float64Matrix]] = {}
    for field in requested_fields:
        scale, offset = normalizers[field].finalize()
        normalization_by_field[field] = {
            "mode": norm_mode,
            "kind": norm_kind,
            "eps": float(norm_eps),
            "scale": scale,
            "offset": offset,
            "scale_sha256": sha256_array(scale),
            "offset_sha256": sha256_array(offset),
        }
        field_consistency: dict[str, Float64Matrix] = {}
        for role in independent_roles:
            if role == "train":
                field_consistency[role] = probes[field][role].finalize(
                    minimum=normalizers[field].minimum,
                    maximum=normalizers[field].maximum,
                )
            else:
                field_consistency[role] = probes[field][role].finalize()
        for role in ("validation", "test"):
            if reuse_by_role[role]:
                field_consistency[role] = field_consistency["train"]
        consistency_by_field[field] = field_consistency

    return _PreparedTrainingData(
        layout=reference_layout,
        records_by_role=records_by_role,
        tensors_by_field=tensors_by_field,
        normalization_by_field=normalization_by_field,
        consistency_by_field=consistency_by_field,
    )


def _validate_selector_arguments(args: argparse.Namespace) -> None:
    for prefix in ("train", "val", "test"):
        case_ids = getattr(args, f"{prefix}_case_ids")
        case_start = getattr(args, f"{prefix}_case_start")
        case_end = getattr(args, f"{prefix}_case_end")
        if case_ids is not None and (case_start is not None or case_end is not None):
            raise ValueError(
                f"{prefix}_case_ids cannot be combined with "
                f"{prefix}_case_start or {prefix}_case_end"
            )
    if args.val_mode == "train" and any(
        value is not None
        for value in (args.val_case_start, args.val_case_end, args.val_case_ids)
    ):
        raise ValueError("validation case selectors must be omitted with --val_mode train")
    if args.test_mode == "train" and any(
        value is not None
        for value in (args.test_case_start, args.test_case_end, args.test_case_ids)
    ):
        raise ValueError("test case selectors must be omitted with --test_mode train")


def _validate_training_arguments(args: argparse.Namespace) -> tuple[FieldName, ...]:
    fields = _validate_fields(args.fields)
    _validate_selector_arguments(args)
    if args.val_mode not in ("separate", "train"):
        raise ValueError("val_mode must be 'separate' or 'train'")
    if args.test_mode not in ("separate", "train"):
        raise ValueError("test_mode must be 'separate' or 'train'")
    _positive_int(args.latent_size, name="latent_size")
    if args.activation not in _ACTIVATIONS:
        raise ValueError(f"activation must be one of {_ACTIVATIONS}")
    if args.en_layer_type not in _LAYER_TYPES:
        raise ValueError(f"en_layer_type must be one of {_LAYER_TYPES}")
    if args.de_layer_type not in _LAYER_TYPES:
        raise ValueError(f"de_layer_type must be one of {_LAYER_TYPES}")
    if args.mask_type not in _MASK_TYPES:
        raise ValueError(f"mask_type must be one of {_MASK_TYPES}")
    mask_k = _nonnegative_int(args.mask_k, name="mask_k")
    mask_b = _positive_int(args.mask_b, name="mask_b")
    mask_db = _positive_int(args.mask_db, name="mask_db")
    if args.mask_type == "knn" and mask_k == 0:
        raise ValueError("knn requires a positive mask_k")
    if args.mask_type == "1band" and mask_b > mask_db:
        raise ValueError("1band requires 1 <= mask_b <= mask_db")
    if not isinstance(args.bias, bool) or not isinstance(args.deterministic, bool):
        raise TypeError("bias and deterministic must be explicit booleans")
    if not isinstance(args.verify_export, bool):
        raise TypeError("verify_export must be bool")

    hidden_sizes = list(args.en_hidden_sizes)
    if len(hidden_sizes) == 0:
        raise ValueError("en_hidden_sizes must contain at least one value")
    for index, value in enumerate(hidden_sizes):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"en_hidden_sizes[{index}] must be an integer")
    if args.en_layer_type == "dense":
        if hidden_sizes != [0] and any(int(value) <= 0 for value in hidden_sizes):
            raise ValueError(
                "dense en_hidden_sizes must be positive or the single value 0"
            )
    elif hidden_sizes != [0]:
        raise ValueError("prune and sparse encoders require --en_hidden_sizes 0")

    _positive_int(args.batch_size, name="batch_size")
    _positive_int(args.num_epochs, name="num_epochs")
    _positive_int(args.print_interval, name="print_interval")
    _positive_finite(args.lr, name="lr")
    _nonnegative_int(args.lr_patience, name="lr_patience")
    _positive_int(args.early_stop_patience, name="early_stop_patience")
    if args.checkpoint_interval is not None:
        _positive_int(args.checkpoint_interval, name="checkpoint_interval")
    if args.resume_ckpt and args.checkpoint_interval is None:
        raise ValueError("resume_ckpt requires --checkpoint_interval")
    _nonnegative_int(args.seed, name="seed")
    _positive_finite(args.norm_eps, name="norm_eps")
    if args.max_train_hours is not None:
        _positive_finite(args.max_train_hours, name="max_train_hours")
    if args.norm_mode not in _NORMALIZATION_MODES:
        raise ValueError(f"norm_mode must be one of {_NORMALIZATION_MODES}")
    if args.norm_kind not in _NORMALIZATION_KINDS:
        raise ValueError(f"norm_kind must be one of {_NORMALIZATION_KINDS}")
    if (args.norm_mode == "none") != (args.norm_kind == "none"):
        raise ValueError("norm_mode and norm_kind must both be 'none' or neither")
    _portable_tag(args.tag)
    return fields


def _resolve_device(value: object) -> torch.device:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("device must be a nonempty string")
    requested = value.strip().lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        device = torch.device(requested)
    except (RuntimeError, TypeError) as exc:
        raise ValueError(f"invalid device {value!r}") from exc
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA device requested but torch.cuda is unavailable")
    if device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise ValueError("MPS device requested but unavailable")
    if device.type not in ("cpu", "cuda", "mps"):
        raise ValueError(f"unsupported training device type {device.type!r}")
    return device


def set_reproducibility(seed: int, deterministic: bool) -> dict[str, Any]:
    """Set every Phase-5 RNG and deterministic backend policy."""

    checked_seed = _nonnegative_int(seed, name="seed")
    if not isinstance(deterministic, bool):
        raise TypeError("deterministic must be bool")
    random.seed(checked_seed)
    np.random.seed(checked_seed)
    torch.manual_seed(checked_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(checked_seed)
    torch.use_deterministic_algorithms(deterministic)
    cudnn_available = bool(torch.backends.cudnn.is_available())
    if cudnn_available:
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
    return {
        "torch_deterministic_algorithms": bool(
            torch.are_deterministic_algorithms_enabled()
        ),
        "cudnn_available": cudnn_available,
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "num_workers": 0,
    }


def _capture_rng_state(loader_generator: torch.Generator) -> dict[str, Any]:
    cuda_states: list[torch.Tensor] = []
    if torch.cuda.is_available():
        cuda_states = [state.cpu() for state in torch.cuda.get_rng_state_all()]
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().cpu(),
        "torch_cuda": cuda_states,
        "dataloader_generator": loader_generator.get_state().cpu(),
    }


def _restore_rng_state(
    value: Mapping[str, Any], loader_generator: torch.Generator
) -> None:
    required = (
        "python",
        "numpy",
        "torch_cpu",
        "torch_cuda",
        "dataloader_generator",
    )
    missing = [key for key in required if key not in value]
    if missing:
        raise ValueError(f"checkpoint RNG state is missing {missing}")
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch_cpu"].cpu())
    if torch.cuda.is_available():
        cuda_states = value["torch_cuda"]
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError("checkpoint CUDA RNG state count mismatch")
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])
    loader_generator.set_state(value["dataloader_generator"].cpu())


def _clone_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().to(device="cpu").clone()
        for key, value in module.state_dict().items()
    }


def save_checkpoint_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically replace one trusted local PyTorch checkpoint."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "wb") as stream:
            torch.save(dict(payload), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _resume_checkpoint_path(
    *,
    requested_path: Path,
    output_directory: Path,
    field: FieldName,
    run_id: str,
    latent_size: int,
    num_epochs: int,
) -> Path:
    """Resolve a compatible rich-name checkpoint when epochs were extended."""

    if requested_path.is_file():
        return requested_path
    epoch_pattern = re.compile(r"_epoch([0-9]+)_lrpat")
    eligible: list[tuple[int, Path]] = []
    for candidate in output_directory.glob(f"ae_{field}_*_r{run_id}.pth"):
        match = epoch_pattern.search(candidate.name)
        if match is None:
            continue
        requested_epochs = int(match.group(1))
        if requested_epochs <= int(num_epochs):
            eligible.append((requested_epochs, candidate))
    if not eligible:
        legacy_path = output_directory / f"ae_{field}_z{int(latent_size)}.pth"
        return legacy_path if legacy_path.is_file() else requested_path
    largest_epoch = max(epoch for epoch, _ in eligible)
    matches = sorted(path for epoch, path in eligible if epoch == largest_epoch)
    if len(matches) != 1:
        raise ValueError(
            "resume checkpoint lookup is ambiguous for "
            f"field={field!r}, run_id={run_id!r}, epoch={largest_epoch}"
        )
    return matches[0]


def _mark_checkpoint_time_limit(path: Path) -> None:
    """Record a post-training invocation limit in an existing checkpoint."""

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint payload must be a mapping")
    resume_state = checkpoint.get("resume_state")
    if not isinstance(resume_state, Mapping):
        raise ValueError("checkpoint is missing resume_state")
    updated_checkpoint = dict(checkpoint)
    updated_resume_state = dict(resume_state)
    if updated_resume_state.get("stop_reason") != "early_stop":
        updated_resume_state["stop_reason"] = "time_limit"
    updated_checkpoint["resume_state"] = updated_resume_state
    save_checkpoint_atomic(path, updated_checkpoint)


def _canonical_match(actual: Any, expected: Any, *, location: str) -> None:
    try:
        actual_hash = stable_json_hash(actual)
        expected_hash = stable_json_hash(expected)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"checkpoint {location} is not canonical metadata") from exc
    if actual_hash != expected_hash:
        raise ValueError(f"checkpoint {location} mismatch")


def _load_checkpoint(
    path: Path,
    *,
    device: torch.device,
    field: FieldName,
    run_id: str,
    run_signature: Mapping[str, Any],
    run_signature_sha256: str,
    dataset: Mapping[str, Any],
    layout_metadata: Mapping[str, Any],
    architecture: Mapping[str, Any],
    normalization: Mapping[str, Any],
    training_contract: Mapping[str, Any],
) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"requested resume checkpoint is missing: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError("checkpoint payload must be a mapping")
    if checkpoint.get("schema_version") != _CHECKPOINT_SCHEMA:
        raise ValueError("checkpoint schema_version mismatch")
    if checkpoint.get("field") != field:
        raise ValueError("checkpoint field mismatch")
    if checkpoint.get("run_id") != run_id:
        raise ValueError("checkpoint run_id mismatch")
    if checkpoint.get("run_signature_sha256") != run_signature_sha256:
        raise ValueError("checkpoint run_signature_sha256 mismatch")
    saved_run_signature = checkpoint.get("run_signature")
    _canonical_match(saved_run_signature, run_signature, location="run signature")
    if stable_json_hash(saved_run_signature) != checkpoint.get("run_signature_sha256"):
        raise ValueError("checkpoint run signature hash is inconsistent")
    saved_dataset = checkpoint.get("dataset")
    if not isinstance(saved_dataset, Mapping):
        raise TypeError("checkpoint dataset must be a mapping")
    if saved_dataset.get("fingerprint") != dataset.get("fingerprint"):
        raise ValueError("checkpoint dataset fingerprint mismatch")
    _canonical_match(saved_dataset, dataset, location="dataset provenance")
    _canonical_match(checkpoint.get("layout"), layout_metadata, location="layout")
    _canonical_match(
        checkpoint.get("architecture"), architecture, location="architecture"
    )
    saved_normalization = checkpoint.get("normalization")
    if not isinstance(saved_normalization, Mapping):
        raise TypeError("checkpoint normalization must be a mapping")
    for key in ("mode", "kind", "eps", "scale_sha256", "offset_sha256"):
        if saved_normalization.get(key) != normalization.get(key):
            raise ValueError(f"checkpoint normalization.{key} mismatch")
    saved_scale = np.asarray(saved_normalization.get("scale"), dtype=np.float32)
    saved_offset = np.asarray(saved_normalization.get("offset"), dtype=np.float32)
    if not np.array_equal(saved_scale, normalization["scale"]):
        raise ValueError("checkpoint normalization.scale mismatch")
    if not np.array_equal(saved_offset, normalization["offset"]):
        raise ValueError("checkpoint normalization.offset mismatch")
    _canonical_match(
        checkpoint.get("training"), training_contract, location="training contract"
    )
    resume_state = checkpoint.get("resume_state")
    if not isinstance(resume_state, Mapping):
        raise ValueError("checkpoint is missing resume_state")
    required_resume_keys = (
        "encoder_state",
        "decoder_state",
        "optimizer_state",
        "scheduler_state",
        "completed_epoch",
        "train_loss_history",
        "validation_loss_history",
        "learning_rate_history",
        "best_validation_loss",
        "best_epoch",
        "best_encoder_state",
        "best_decoder_state",
        "epochs_without_improvement",
        "rng_state",
        "stop_reason",
    )
    missing = [key for key in required_resume_keys if key not in resume_state]
    if missing:
        raise ValueError(f"checkpoint resume_state is missing {missing}")
    return checkpoint


def _architecture_metadata(
    *,
    args: argparse.Namespace,
    effective_encoder_hidden_sizes: Sequence[int],
    decoder_hidden_size: int,
    mask: np.ndarray,
    connectivity: np.ndarray,
) -> dict[str, Any]:
    return {
        "latent_size": int(args.latent_size),
        "activation": args.activation,
        "bias": bool(args.bias),
        "encoder_layer_type": args.en_layer_type,
        "decoder_layer_type": args.de_layer_type,
        "encoder_hidden_sizes": [int(value) for value in args.en_hidden_sizes],
        "effective_encoder_hidden_sizes": [
            int(value) for value in effective_encoder_hidden_sizes
        ],
        "decoder_hidden_size": int(decoder_hidden_size),
        "mask_type": args.mask_type,
        "mask_k": int(args.mask_k),
        "mask_b": int(args.mask_b),
        "mask_db": int(args.mask_db),
        "mask_shape": [int(value) for value in mask.shape],
        "mask_nnz": int(np.count_nonzero(mask)),
        "mask_sha256": sha256_array(mask),
        "connectivity_sha256": sha256_array(connectivity),
    }


def _run_signature(
    *,
    dataset_fingerprint: str,
    field: FieldName,
    layout: TrainingLayout,
    normalization: Mapping[str, Any],
    architecture: Mapping[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "dataset_fingerprint": dataset_fingerprint,
        "field": field,
        "layout": _layout_metadata(layout),
        "normalization": {
            "mode": normalization["mode"],
            "kind": normalization["kind"],
            "eps": normalization["eps"],
            "scale_sha256": normalization["scale_sha256"],
            "offset_sha256": normalization["offset_sha256"],
        },
        "architecture": dict(architecture),
        "seed": int(args.seed),
        "deterministic": bool(args.deterministic),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "lr_patience": int(args.lr_patience),
        "early_stop_patience": int(args.early_stop_patience),
    }


def _float32_training_tensor(samples: np.ndarray) -> torch.Tensor:
    if samples.dtype != np.float64 or samples.ndim != 2:
        raise TypeError("collected samples must be a float64 matrix")
    if not samples.flags.c_contiguous:
        samples = np.ascontiguousarray(samples, dtype=np.float64)
    source = torch.frombuffer(memoryview(samples), dtype=torch.float64).reshape(
        samples.shape
    )
    tensor = source.to(dtype=torch.float32)
    if not bool(torch.isfinite(tensor).all().item()):
        raise ValueError("float32 training conversion produced nonfinite values")
    return tensor


@torch.no_grad()
def evaluate_mse(
    encoder: Encoder,
    decoder: Decoder,
    samples: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> float:
    """Evaluate sample-weighted MSE without changing any training state."""

    encoder.eval()
    decoder.eval()
    loader = DataLoader(
        TensorDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    total = 0.0
    sample_count = 0
    criterion = nn.MSELoss()
    for (batch,) in loader:
        batch = batch.to(device)
        reconstructed = decoder(encoder(batch))
        loss = criterion(reconstructed, batch)
        batch_count = int(batch.shape[0])
        total += float(loss.item()) * batch_count
        sample_count += batch_count
    if sample_count == 0:
        raise RuntimeError("evaluation received no samples")
    return total / sample_count


@torch.no_grad()
def evaluate_autoencoder(
    encoder: Encoder,
    decoder: Decoder,
    samples: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate held-fixed MSE and relative Frobenius reconstruction."""

    encoder.eval()
    decoder.eval()
    loader = DataLoader(
        TensorDataset(samples),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )
    squared_loss_total = 0.0
    reconstruction_residual_sq = 0.0
    reconstruction_reference_sq = 0.0
    sample_count = 0
    criterion = nn.MSELoss()
    for (batch,) in loader:
        batch = batch.to(device)
        reconstructed = decoder(encoder(batch))
        batch_count = int(batch.shape[0])
        squared_loss_total += (
            float(criterion(reconstructed, batch).item()) * batch_count
        )
        residual = reconstructed - batch
        reconstruction_residual_sq += float(torch.sum(residual * residual).item())
        reconstruction_reference_sq += float(torch.sum(batch * batch).item())
        sample_count += batch_count
    if sample_count == 0:
        raise RuntimeError("evaluation received no samples")
    if reconstruction_reference_sq == 0.0:
        raise ValueError("reconstruction error is undefined for zero-norm samples")
    return {
        "mse": squared_loss_total / sample_count,
        "reconstruction_error": math.sqrt(
            reconstruction_residual_sq / reconstruction_reference_sq
        ),
    }


def _build_checkpoint_payload(
    *,
    field: FieldName,
    run_id: str,
    run_signature: Mapping[str, Any],
    run_signature_sha256: str,
    dataset: Mapping[str, Any],
    layout_metadata: Mapping[str, Any],
    architecture: Mapping[str, Any],
    normalization: Mapping[str, Any],
    training_contract: Mapping[str, Any],
    deterministic_settings: Mapping[str, Any],
    parameter_counts: Mapping[str, int],
    encoder: Encoder,
    decoder: Decoder,
    optimizer: Adam,
    scheduler: ReduceLROnPlateau,
    completed_epoch: int,
    train_loss_history: Sequence[float],
    validation_loss_history: Sequence[float],
    learning_rate_history: Sequence[float],
    best_validation_loss: float,
    best_epoch: int,
    best_encoder_state: Mapping[str, torch.Tensor],
    best_decoder_state: Mapping[str, torch.Tensor],
    epochs_without_improvement: int,
    loader_generator: torch.Generator,
    stop_reason: str,
) -> dict[str, Any]:
    normalization_payload = {
        "mode": normalization["mode"],
        "kind": normalization["kind"],
        "eps": float(normalization["eps"]),
        "scale": np.array(
            normalization["scale"], dtype=np.float32, order="C", copy=True
        ),
        "offset": np.array(
            normalization["offset"], dtype=np.float32, order="C", copy=True
        ),
        "scale_sha256": normalization["scale_sha256"],
        "offset_sha256": normalization["offset_sha256"],
    }
    return {
        "schema_version": _CHECKPOINT_SCHEMA,
        "field": field,
        "run_id": run_id,
        "run_signature": dict(run_signature),
        "run_signature_sha256": run_signature_sha256,
        "dataset": dict(dataset),
        "layout": dict(layout_metadata),
        "architecture": dict(architecture),
        "normalization": normalization_payload,
        "training": dict(training_contract),
        "deterministic_settings": dict(deterministic_settings),
        "parameter_counts": dict(parameter_counts),
        "resume_state": {
            "encoder_state": _clone_state_dict(encoder),
            "decoder_state": _clone_state_dict(decoder),
            "optimizer_state": copy.deepcopy(optimizer.state_dict()),
            "scheduler_state": copy.deepcopy(scheduler.state_dict()),
            "completed_epoch": int(completed_epoch),
            "train_loss_history": [float(value) for value in train_loss_history],
            "validation_loss_history": [
                float(value) for value in validation_loss_history
            ],
            "learning_rate_history": [float(value) for value in learning_rate_history],
            "best_validation_loss": float(best_validation_loss),
            "best_epoch": int(best_epoch),
            "best_encoder_state": {
                key: value.detach().to(device="cpu").clone()
                for key, value in best_encoder_state.items()
            },
            "best_decoder_state": {
                key: value.detach().to(device="cpu").clone()
                for key, value in best_decoder_state.items()
            },
            "epochs_without_improvement": int(epochs_without_improvement),
            "rng_state": _capture_rng_state(loader_generator),
            "stop_reason": stop_reason,
        },
    }


def train_one_field(
    *,
    field: FieldName,
    encoder: Encoder,
    decoder: Decoder,
    train_tensor: torch.Tensor,
    validation_tensor: torch.Tensor,
    device: torch.device,
    args: argparse.Namespace,
    checkpoint_path: Path,
    resume_checkpoint_path: Path | None,
    run_id: str,
    run_signature: Mapping[str, Any],
    run_signature_sha256: str,
    dataset: Mapping[str, Any],
    layout_metadata: Mapping[str, Any],
    architecture: Mapping[str, Any],
    normalization: Mapping[str, Any],
    deterministic_settings: Mapping[str, Any],
    parameter_counts: Mapping[str, int],
    invocation_start: float,
    max_train_seconds: float | None,
) -> dict[str, Any]:
    """Optimize one independent field using validation-only model selection."""

    encoder.to(device)
    decoder.to(device)
    loader_generator = torch.Generator(device="cpu")
    loader_generator.manual_seed(int(args.seed))
    train_loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=int(args.batch_size),
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=loader_generator,
    )
    criterion = nn.MSELoss()
    optimizer = Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=float(args.lr),
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=int(args.lr_patience),
        min_lr=1.0e-6,
    )
    training_contract = {
        "seed": int(args.seed),
        "deterministic": bool(args.deterministic),
        "batch_size": int(args.batch_size),
        "learning_rate": float(args.lr),
        "lr_patience": int(args.lr_patience),
        "early_stop_patience": int(args.early_stop_patience),
    }

    train_history: list[float] = []
    validation_history: list[float] = []
    learning_rate_history: list[float] = []
    best_validation_loss = float("inf")
    best_epoch = 0
    best_encoder_state = _clone_state_dict(encoder)
    best_decoder_state = _clone_state_dict(decoder)
    epochs_without_improvement = 0
    completed_epoch = 0
    start_epoch = 1

    if args.resume_ckpt:
        checkpoint = _load_checkpoint(
            (
                checkpoint_path
                if resume_checkpoint_path is None
                else resume_checkpoint_path
            ),
            device=device,
            field=field,
            run_id=run_id,
            run_signature=run_signature,
            run_signature_sha256=run_signature_sha256,
            dataset=dataset,
            layout_metadata=layout_metadata,
            architecture=architecture,
            normalization=normalization,
            training_contract=training_contract,
        )
        resume_state = checkpoint["resume_state"]
        encoder.load_state_dict(resume_state["encoder_state"])
        decoder.load_state_dict(resume_state["decoder_state"])
        optimizer.load_state_dict(resume_state["optimizer_state"])
        scheduler.load_state_dict(resume_state["scheduler_state"])
        completed_epoch = int(resume_state["completed_epoch"])
        start_epoch = completed_epoch + 1
        train_history = [float(value) for value in resume_state["train_loss_history"]]
        validation_history = [
            float(value) for value in resume_state["validation_loss_history"]
        ]
        learning_rate_history = [
            float(value) for value in resume_state["learning_rate_history"]
        ]
        best_validation_loss = float(resume_state["best_validation_loss"])
        best_epoch = int(resume_state["best_epoch"])
        best_encoder_state = resume_state["best_encoder_state"]
        best_decoder_state = resume_state["best_decoder_state"]
        epochs_without_improvement = int(resume_state["epochs_without_improvement"])
        _restore_rng_state(resume_state["rng_state"], loader_generator)

    stop_reason = "num_epochs"
    time_limit_reached = False
    last_epoch_seconds: float | None = None
    if completed_epoch >= int(args.num_epochs):
        start_epoch = int(args.num_epochs) + 1
    if args.resume_ckpt and resume_state["stop_reason"] == "early_stop":
        if epochs_without_improvement < int(args.early_stop_patience):
            raise ValueError(
                "checkpoint early_stop state has an inconsistent patience counter"
            )
        stop_reason = "early_stop"
        start_epoch = int(args.num_epochs) + 1

    for epoch in range(start_epoch, int(args.num_epochs) + 1):
        if max_train_seconds is not None:
            elapsed = time.monotonic() - invocation_start
            remaining = max_train_seconds - elapsed
            if remaining <= 0.0 or (
                last_epoch_seconds is not None and remaining <= last_epoch_seconds
            ):
                stop_reason = "time_limit"
                time_limit_reached = True
                break

        epoch_start = time.monotonic()
        encoder.train()
        decoder.train()
        running_loss = 0.0
        samples_seen = 0
        for (batch,) in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstructed = decoder(encoder(batch))
            loss = criterion(reconstructed, batch)
            loss.backward()
            optimizer.step()
            batch_count = int(batch.shape[0])
            running_loss += float(loss.item()) * batch_count
            samples_seen += batch_count
        if samples_seen != int(train_tensor.shape[0]):
            raise RuntimeError("train loader did not visit every sample exactly once")
        train_loss = running_loss / samples_seen
        validation_loss = evaluate_mse(
            encoder,
            decoder,
            validation_tensor,
            batch_size=int(args.batch_size),
            device=device,
        )
        scheduler.step(validation_loss)
        current_learning_rate = float(optimizer.param_groups[0]["lr"])

        train_history.append(float(train_loss))
        validation_history.append(float(validation_loss))
        learning_rate_history.append(current_learning_rate)
        completed_epoch = epoch
        if validation_loss < best_validation_loss:
            best_validation_loss = float(validation_loss)
            best_epoch = epoch
            best_encoder_state = _clone_state_dict(encoder)
            best_decoder_state = _clone_state_dict(decoder)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % int(args.print_interval) == 0:
            print(
                f"AE {field} epoch={epoch}/{args.num_epochs} "
                f"train_mse={train_loss:.8e} "
                f"validation_mse={validation_loss:.8e} "
                f"best={best_validation_loss:.8e} lr={current_learning_rate:.3e}"
            )

        interval_stop = "in_progress"
        if epochs_without_improvement >= int(args.early_stop_patience):
            stop_reason = "early_stop"
            interval_stop = stop_reason
        if args.checkpoint_interval is not None and (
            epoch % int(args.checkpoint_interval) == 0
            or interval_stop != "in_progress"
        ):
            payload = _build_checkpoint_payload(
                field=field,
                run_id=run_id,
                run_signature=run_signature,
                run_signature_sha256=run_signature_sha256,
                dataset=dataset,
                layout_metadata=layout_metadata,
                architecture=architecture,
                normalization=normalization,
                training_contract=training_contract,
                deterministic_settings=deterministic_settings,
                parameter_counts=parameter_counts,
                encoder=encoder,
                decoder=decoder,
                optimizer=optimizer,
                scheduler=scheduler,
                completed_epoch=completed_epoch,
                train_loss_history=train_history,
                validation_loss_history=validation_history,
                learning_rate_history=learning_rate_history,
                best_validation_loss=best_validation_loss,
                best_epoch=best_epoch,
                best_encoder_state=best_encoder_state,
                best_decoder_state=best_decoder_state,
                epochs_without_improvement=epochs_without_improvement,
                loader_generator=loader_generator,
                stop_reason=interval_stop,
            )
            save_checkpoint_atomic(checkpoint_path, payload)
        last_epoch_seconds = time.monotonic() - epoch_start
        if stop_reason == "early_stop":
            break

    if max_train_seconds is not None:
        elapsed = time.monotonic() - invocation_start
        if elapsed >= max_train_seconds:
            time_limit_reached = True
            if stop_reason != "early_stop":
                stop_reason = "time_limit"
    if best_epoch == 0 and not time_limit_reached:
        raise RuntimeError("training completed without a validation-selected model")
    if completed_epoch >= int(args.num_epochs) and stop_reason not in (
        "early_stop",
        "time_limit",
    ):
        stop_reason = "num_epochs"

    if args.checkpoint_interval is not None:
        final_checkpoint = _build_checkpoint_payload(
            field=field,
            run_id=run_id,
            run_signature=run_signature,
            run_signature_sha256=run_signature_sha256,
            dataset=dataset,
            layout_metadata=layout_metadata,
            architecture=architecture,
            normalization=normalization,
            training_contract=training_contract,
            deterministic_settings=deterministic_settings,
            parameter_counts=parameter_counts,
            encoder=encoder,
            decoder=decoder,
            optimizer=optimizer,
            scheduler=scheduler,
            completed_epoch=completed_epoch,
            train_loss_history=train_history,
            validation_loss_history=validation_history,
            learning_rate_history=learning_rate_history,
            best_validation_loss=best_validation_loss,
            best_epoch=best_epoch,
            best_encoder_state=best_encoder_state,
            best_decoder_state=best_decoder_state,
            epochs_without_improvement=epochs_without_improvement,
            loader_generator=loader_generator,
            stop_reason=stop_reason,
        )
        save_checkpoint_atomic(checkpoint_path, final_checkpoint)
    # The checkpoint above preserves the latest state for exact resume.  All
    # published artifacts, including time-limited runs, use the validation-best
    # state just like the reference trainer.
    encoder.load_state_dict(best_encoder_state)
    decoder.load_state_dict(best_decoder_state)
    if time_limit_reached:
        return {
            "status": "time_limit",
            "completed_epoch": completed_epoch,
            "best_epoch": best_epoch,
            "best_validation_mse": best_validation_loss,
            "stop_reason": stop_reason,
            "train_loss_history": train_history,
            "validation_loss_history": validation_history,
            "learning_rate_history": learning_rate_history,
            "encoder": encoder,
            "decoder": decoder,
        }

    return {
        "status": "completed",
        "completed_epoch": completed_epoch,
        "best_epoch": best_epoch,
        "best_validation_mse": best_validation_loss,
        "stop_reason": stop_reason,
        "train_loss_history": train_history,
        "validation_loss_history": validation_history,
        "learning_rate_history": learning_rate_history,
        "encoder": encoder,
        "decoder": decoder,
    }


def _canonical_csr_float32(value: sp.spmatrix) -> sp.csr_matrix:
    matrix = sp.csr_matrix(value, dtype=np.float32, copy=True)
    matrix.sum_duplicates()
    matrix.sort_indices()
    if not np.all(np.isfinite(matrix.data)):
        raise ValueError("exported CSR weight contains nonfinite values")
    return matrix


def _effective_layer_weight(module: nn.Module) -> np.ndarray | sp.csr_matrix:
    if isinstance(module, SparseLinear):
        return _canonical_csr_float32(module.effective_weight_csr())
    if not isinstance(module, nn.Linear):
        raise TypeError(f"unsupported exported layer {type(module).__name__}")
    if hasattr(module, "weight_orig") and hasattr(module, "weight_mask"):
        effective = module.weight_orig.detach() * module.weight_mask.detach()
        dense = _tensor_to_array(effective, dtype=np.float32)
        return _canonical_csr_float32(sp.csr_matrix(dense, dtype=np.float32))
    dense = _tensor_to_array(module.weight, dtype=np.float32)
    dense = np.ascontiguousarray(dense, dtype=np.float32)
    if not np.all(np.isfinite(dense)):
        raise ValueError("exported dense weight contains nonfinite values")
    return dense


def _effective_layer_bias(module: nn.Module, output_size: int) -> np.ndarray:
    bias = getattr(module, "bias", None)
    if bias is None:
        result = np.zeros(output_size, dtype=np.float32)
    else:
        result = _tensor_to_array(bias, dtype=np.float32).reshape(-1)
    if result.shape != (output_size,) or not np.all(np.isfinite(result)):
        raise ValueError("exported layer bias has invalid shape or values")
    return np.ascontiguousarray(result, dtype=np.float32)


def _absorb_encoder_normalization(
    weight: np.ndarray | sp.csr_matrix,
    bias: np.ndarray,
    scale: np.ndarray,
    offset: np.ndarray,
) -> tuple[np.ndarray | sp.csr_matrix, np.ndarray]:
    inverse_scale = np.asarray(1.0 / scale, dtype=np.float32)
    if sp.issparse(weight):
        physical_weight = weight @ sp.diags(
            inverse_scale, offsets=0, format="csr", dtype=np.float32
        )
        physical_weight = _canonical_csr_float32(physical_weight)
        correction = np.asarray(physical_weight @ offset, dtype=np.float32).reshape(-1)
    else:
        physical_weight = np.asarray(
            weight / scale[np.newaxis, :], dtype=np.float32, order="C"
        )
        correction = np.asarray(physical_weight @ offset, dtype=np.float32).reshape(-1)
    physical_bias = np.ascontiguousarray(bias - correction, dtype=np.float32)
    return physical_weight, physical_bias


def _absorb_decoder_normalization(
    weight: np.ndarray | sp.csr_matrix,
    bias: np.ndarray,
    scale: np.ndarray,
    offset: np.ndarray,
) -> tuple[np.ndarray | sp.csr_matrix, np.ndarray]:
    if sp.issparse(weight):
        physical_weight = (
            sp.diags(scale, offsets=0, format="csr", dtype=np.float32) @ weight
        )
        physical_weight = _canonical_csr_float32(physical_weight)
    else:
        physical_weight = np.asarray(
            scale[:, np.newaxis] * weight, dtype=np.float32, order="C"
        )
    physical_bias = np.ascontiguousarray(scale * bias + offset, dtype=np.float32)
    return physical_weight, physical_bias


def _maximum_differences(
    actual: npt.ArrayLike, reference: npt.ArrayLike
) -> tuple[float, float]:
    actual_array = np.asarray(actual, dtype=np.float64)
    reference_array = np.asarray(reference, dtype=np.float64)
    if actual_array.shape != reference_array.shape:
        raise ValueError(
            f"verification shape mismatch {actual_array.shape} != "
            f"{reference_array.shape}"
        )
    absolute = np.abs(actual_array - reference_array)
    denominator = np.maximum(np.abs(reference_array), 1.0e-15)
    relative = absolute / denominator
    return float(np.max(absolute)), float(np.max(relative))


def _verification_states(
    consistency_samples: Mapping[str, np.ndarray] | None,
    *,
    scale: np.ndarray,
    offset: np.ndarray,
) -> list[np.ndarray]:
    states: list[np.ndarray] = []
    if consistency_samples is not None:
        for role in ("train", "validation", "test"):
            if role not in consistency_samples:
                raise ValueError(f"consistency samples are missing {role!r}")
            values = _real_sample_matrix_view(
                consistency_samples[role], name=f"{role} consistency samples"
            )
            indices = sorted({0, values.shape[0] // 2, values.shape[0] - 1})
            for index in indices:
                states.append(np.array(values[index], dtype=np.float64, copy=True))
        train_values = _real_sample_matrix_view(
            consistency_samples["train"], name="train consistency samples"
        )
        minimum = np.min(train_values, axis=0)
        maximum = np.max(train_values, axis=0)
        states.append(
            np.asarray(minimum + 0.371 * (maximum - minimum), dtype=np.float64)
        )
    else:
        states.extend(
            [
                np.asarray(offset, dtype=np.float64),
                np.asarray(offset + 0.25 * scale, dtype=np.float64),
                np.asarray(offset - 0.4 * scale, dtype=np.float64),
            ]
        )
    return states


def _verify_exported_manifold(
    *,
    manifold: Any,
    encoder: Encoder,
    decoder: Decoder,
    consistency_samples: Mapping[str, np.ndarray] | None,
    scale: np.ndarray,
    offset: np.ndarray,
) -> dict[str, float]:
    encoder.eval()
    decoder.eval()
    try:
        device = next(encoder.parameters()).device
    except StopIteration as exc:
        raise RuntimeError("encoder unexpectedly has no parameters") from exc
    states = _verification_states(consistency_samples, scale=scale, offset=offset)
    encode_abs = 0.0
    encode_rel = 0.0
    decode_abs = 0.0
    decode_rel = 0.0
    latent_vectors: list[np.ndarray] = []
    with torch.no_grad():
        for state in states:
            state_tensor = _torch_from_array(
                np.asarray(state, dtype=np.float32),
                dtype=torch.float32,
                device=device,
            )
            torch_latent_tensor = encoder(state_tensor)
            torch_latent = _tensor_to_array(
                torch_latent_tensor, dtype=np.float64
            ).reshape(-1)
            numpy_latent = manifold.encode(np.asarray(state, dtype=np.float64))
            absolute, relative = _maximum_differences(numpy_latent, torch_latent)
            encode_abs = max(encode_abs, absolute)
            encode_rel = max(encode_rel, relative)
            if not np.allclose(
                numpy_latent,
                torch_latent,
                rtol=_CONSISTENCY_RTOL,
                atol=_CONSISTENCY_ATOL,
            ):
                raise ValueError(
                    "exported physical encoder mismatch: "
                    f"max_abs={absolute:.8e}, max_rel={relative:.8e}"
                )
            torch_decoded = _tensor_to_array(
                decoder(torch_latent_tensor), dtype=np.float64
            ).reshape(-1)
            numpy_decoded = manifold.decode(torch_latent)
            absolute, relative = _maximum_differences(numpy_decoded, torch_decoded)
            decode_abs = max(decode_abs, absolute)
            decode_rel = max(decode_rel, relative)
            if not np.allclose(
                numpy_decoded,
                torch_decoded,
                rtol=_CONSISTENCY_RTOL,
                atol=_CONSISTENCY_ATOL,
            ):
                raise ValueError(
                    "exported physical decoder mismatch: "
                    f"max_abs={absolute:.8e}, max_rel={relative:.8e}"
                )
            latent_vectors.append(torch_latent)

    z = np.array(latent_vectors[0], dtype=np.float64, copy=True)
    z_tensor = _torch_from_array(
        np.asarray(z, dtype=np.float32), dtype=torch.float32, device=device
    )
    z_tensor.requires_grad_(True)
    torch_jacobian_tensor = _decoder_autograd_jacobian(decoder, z_tensor)
    torch_jacobian = _tensor_to_array(torch_jacobian_tensor, dtype=np.float64)
    values = np.empty(manifold.input_size, dtype=np.float64)
    analytic_jacobian = np.empty(
        (manifold.input_size, manifold.latent_size),
        dtype=np.float64,
        order="C",
    )
    hidden_work = np.empty(manifold.hidden_size, dtype=np.float64)
    derivative_work = np.empty(manifold.hidden_size, dtype=np.float64)
    manifold.decode_and_jacobian_into(
        z,
        values,
        analytic_jacobian,
        hidden_work,
        derivative_work,
    )
    torch_values = _tensor_to_array(decoder(z_tensor), dtype=np.float64).reshape(-1)
    values_abs, values_rel = _maximum_differences(values, torch_values)
    if not np.allclose(
        values,
        torch_values,
        rtol=_CONSISTENCY_RTOL,
        atol=_CONSISTENCY_ATOL,
    ):
        raise ValueError("decode_and_jacobian values do not match decoder")

    autograd_abs, autograd_rel = _maximum_differences(analytic_jacobian, torch_jacobian)
    if not np.allclose(
        analytic_jacobian,
        torch_jacobian,
        rtol=_JACOBIAN_RTOL,
        atol=_JACOBIAN_ATOL,
    ):
        raise ValueError(
            "analytic Jacobian disagrees with PyTorch autograd: "
            f"max_abs={autograd_abs:.8e}, max_rel={autograd_rel:.8e}"
        )

    finite_difference = np.empty_like(analytic_jacobian, dtype=np.float64)
    for latent_index in range(z.size):
        perturbation = np.zeros_like(z)
        perturbation[latent_index] = _FD_STEP
        finite_difference[:, latent_index] = (
            manifold.decode(z + perturbation) - manifold.decode(z - perturbation)
        ) / (2.0 * _FD_STEP)
    finite_abs, finite_rel = _maximum_differences(analytic_jacobian, finite_difference)
    if not np.allclose(
        analytic_jacobian,
        finite_difference,
        rtol=_JACOBIAN_RTOL,
        atol=_JACOBIAN_ATOL,
    ):
        raise ValueError(
            "analytic Jacobian disagrees with central finite difference: "
            f"max_abs={finite_abs:.8e}, max_rel={finite_rel:.8e}"
        )
    return {
        "encode_max_absolute_difference": encode_abs,
        "encode_max_relative_difference": encode_rel,
        "decode_max_absolute_difference": decode_abs,
        "decode_max_relative_difference": decode_rel,
        "jacobian_value_max_absolute_difference": values_abs,
        "jacobian_value_max_relative_difference": values_rel,
        "jacobian_autograd_max_absolute_difference": autograd_abs,
        "jacobian_autograd_max_relative_difference": autograd_rel,
        "jacobian_finite_difference_max_absolute_difference": finite_abs,
        "jacobian_finite_difference_max_relative_difference": finite_rel,
        "consistency_rtol": _CONSISTENCY_RTOL,
        "consistency_atol": _CONSISTENCY_ATOL,
        "jacobian_rtol": _JACOBIAN_RTOL,
        "jacobian_atol": _JACOBIAN_ATOL,
        "finite_difference_step": _FD_STEP,
    }


def _decoder_autograd_jacobian(
    decoder: Decoder,
    latent: torch.Tensor,
) -> torch.Tensor:
    """Evaluate the decoder Jacobian with one JVP per latent coordinate."""

    if latent.ndim != 1 or int(latent.numel()) != decoder.latent_size:
        raise ValueError("decoder Jacobian requires one flat latent vector")
    basis = torch.eye(
        decoder.latent_size,
        dtype=latent.dtype,
        device=latent.device,
    )
    columns: list[torch.Tensor] = []
    for direction in basis:
        _, derivative = torch.autograd.functional.jvp(
            decoder,
            latent,
            direction,
            create_graph=False,
            strict=True,
        )
        columns.append(derivative)
    jacobian = torch.stack(columns, dim=-1)
    expected_shape = (decoder.output_size, decoder.latent_size)
    if tuple(jacobian.shape) != expected_shape:
        raise RuntimeError(
            f"decoder Jacobian shape {tuple(jacobian.shape)} != {expected_shape}"
        )
    return jacobian


def _write_pickle(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())


def _json_compatible_mapping(
    value: Mapping[str, Any], *, location: str
) -> dict[str, Any]:
    converted = to_jsonable(value)
    if not isinstance(converted, dict):
        raise TypeError(f"{location} must be a JSON-compatible mapping")
    return converted


def _reject_absolute_metadata_paths(value: Any, *, location: str) -> None:
    if isinstance(value, str):
        if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
            raise ValueError(f"{location} must not contain absolute paths")
        return
    if isinstance(value, Mapping):
        for key, child in value.items():
            _reject_absolute_metadata_paths(child, location=f"{location}.{key}")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _reject_absolute_metadata_paths(child, location=f"{location}[{index}]")


def export_scaled_ae_artifact(
    *,
    encoder: Encoder,
    decoder: Decoder,
    field: FieldName,
    layout: TrainingLayout,
    dataset_metadata: Mapping[str, Any],
    normalization: Mapping[str, Any],
    training_metadata: Mapping[str, Any],
    output_path: Path,
    verify_export: bool = False,
    consistency_samples: Mapping[str, np.ndarray] | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Extract, scale, stage, optionally verify, and publish one AE artifact."""

    if field not in ("u", "v"):
        raise ValueError("artifact field must be 'u' or 'v'")
    if not isinstance(verify_export, bool):
        raise TypeError("verify_export must be bool")
    if encoder.input_size != layout.subdomains.N_local:
        raise ValueError("encoder input size does not match training layout")
    if decoder.output_size != encoder.input_size:
        raise ValueError("decoder output size does not match encoder input size")
    if decoder.latent_size != encoder.latent_size:
        raise ValueError("encoder and decoder latent sizes differ")
    checked_deadline: float | None = None
    if deadline is not None:
        if isinstance(deadline, bool) or not isinstance(deadline, numbers.Real):
            raise TypeError("artifact deadline must be a real scalar")
        checked_deadline = float(deadline)
        if not math.isfinite(checked_deadline):
            raise ValueError("artifact deadline must be finite")
        if time.monotonic() >= checked_deadline:
            raise _InvocationTimeLimit(
                "invocation deadline reached before artifact staging"
            )
    normalization_mode = normalization.get("mode")
    normalization_kind = normalization.get("kind")
    if normalization_mode not in _NORMALIZATION_MODES:
        raise ValueError(f"normalization mode must be one of {_NORMALIZATION_MODES}")
    if normalization_kind not in _NORMALIZATION_KINDS:
        raise ValueError(f"normalization kind must be one of {_NORMALIZATION_KINDS}")
    if (normalization_mode == "none") != (normalization_kind == "none"):
        raise ValueError("normalization mode and kind must both be 'none' or neither")
    scale = np.ascontiguousarray(normalization["scale"], dtype=np.float32)
    offset = np.ascontiguousarray(normalization["offset"], dtype=np.float32)
    if scale.shape != (encoder.input_size,) or offset.shape != (encoder.input_size,):
        raise ValueError("normalization arrays do not match artifact input size")
    if normalization.get("scale_sha256") != sha256_array(scale):
        raise ValueError("normalization scale_sha256 does not match scale")
    if normalization.get("offset_sha256") != sha256_array(offset):
        raise ValueError("normalization offset_sha256 does not match offset")
    for module_name, module in (("encoder", encoder), ("decoder", decoder)):
        module_scale = _tensor_to_array(module.scale, dtype=np.float32).reshape(-1)
        module_offset = _tensor_to_array(module.offset, dtype=np.float32).reshape(-1)
        if not np.array_equal(module_scale, scale):
            raise ValueError(f"{module_name} normalization scale mismatch")
        if not np.array_equal(module_offset, offset):
            raise ValueError(f"{module_name} normalization offset mismatch")
    if encoder.activation_name != decoder.activation_name:
        raise ValueError("encoder and decoder activations differ")
    dataset_payload = _json_compatible_mapping(
        dataset_metadata, location="dataset_metadata"
    )
    training_payload = _json_compatible_mapping(
        training_metadata, location="training_metadata"
    )
    required_training_keys = (
        "checkpoint_schema_version",
        "run_id",
        "run_signature_sha256",
        "seed",
        "deterministic",
        "best_epoch",
        "completed_epoch",
        "stop_reason",
        "best_validation_mse",
        "train_mse",
        "validation_mse",
        "test_mse",
        "reconstruction_error_metric",
        "train_reconstruction_error",
        "validation_reconstruction_error",
        "test_reconstruction_error",
        "training_sample_count",
        "validation_sample_count",
        "test_sample_count",
        "active_encoder_parameters",
        "active_decoder_parameters",
        "active_total_parameters",
    )
    missing_training_keys = [
        key for key in required_training_keys if key not in training_payload
    ]
    if missing_training_keys:
        raise ValueError(
            "training_metadata is missing required keys: " f"{missing_training_keys}"
        )
    if training_payload["checkpoint_schema_version"] != _CHECKPOINT_SCHEMA:
        raise ValueError("training_metadata checkpoint schema mismatch")
    _reject_absolute_metadata_paths(dataset_payload, location="dataset_metadata")
    _reject_absolute_metadata_paths(training_payload, location="training_metadata")

    encoder_weights: list[np.ndarray | sp.csr_matrix] = []
    encoder_biases: list[np.ndarray] = []
    for layer_index, module in enumerate(encoder.linear_layers):
        weight = _effective_layer_weight(module)
        bias = _effective_layer_bias(module, encoder.layer_dimensions[layer_index + 1])
        if layer_index == 0:
            weight, bias = _absorb_encoder_normalization(weight, bias, scale, offset)
        encoder_weights.append(weight)
        encoder_biases.append(bias)

    decoder_weights: list[np.ndarray | sp.csr_matrix] = []
    decoder_biases: list[np.ndarray] = []
    final_decoder_index = len(decoder.linear_layers) - 1
    for layer_index, module in enumerate(decoder.linear_layers):
        weight = _effective_layer_weight(module)
        bias = _effective_layer_bias(module, decoder.layer_dimensions[layer_index + 1])
        if layer_index == final_decoder_index:
            weight, bias = _absorb_decoder_normalization(weight, bias, scale, offset)
        decoder_weights.append(weight)
        decoder_biases.append(bias)

    payload: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "kind": "ae",
        "field": field,
        "input_size": encoder.input_size,
        "latent_size": encoder.latent_size,
        "grid": layout.grid.to_canonical_dict(),
        "decomposition": layout.subdomains.to_canonical_dict(),
        "local_shape": [
            layout.subdomains.Ny_local,
            layout.subdomains.Nx_local,
        ],
        "state_ordering": STATE_ORDERING,
        "scalar_ordering": SCALAR_ORDERING,
        "shared_across_subdomains": True,
        "dataset": dataset_payload,
        "activation": encoder.activation_name,
        "en_hidden_sizes": list(encoder.hidden_sizes),
        "encoder_layer_dimensions": encoder.layer_dimensions,
        "decoder_layer_dimensions": decoder.layer_dimensions,
        "normalization": {
            "mode": str(normalization["mode"]),
            "kind": str(normalization["kind"]),
            "absorbed_into_weights": True,
            "scale_sha256": str(normalization["scale_sha256"]),
            "offset_sha256": str(normalization["offset_sha256"]),
        },
        "stored_dtype": "float32",
        "runtime_dtype": "float64",
        "training": training_payload,
    }
    if not verify_export:
        payload["verification"] = {
            "status": "skipped",
            "reason": "not_requested",
        }
    for layer_number, (weight, bias) in enumerate(
        zip(encoder_weights, encoder_biases, strict=True), start=1
    ):
        payload[f"en_W{layer_number}"] = weight
        payload[f"en_b{layer_number}"] = bias
    for layer_number, (weight, bias) in enumerate(
        zip(decoder_weights, decoder_biases, strict=True), start=1
    ):
        payload[f"de_W{layer_number}"] = weight
        payload[f"de_b{layer_number}"] = bias

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not target.is_file():
        raise ValueError(f"artifact target must be a regular file: {target}")
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)
    try:
        _write_pickle(temporary, payload)
        manifold = load_nonlinear_decoder_manifold(
            temporary,
            field,
            layout.grid,
            layout.subdomains,
        )
        if (
            manifold.input_size != encoder.input_size
            or manifold.latent_size != encoder.latent_size
        ):
            raise RuntimeError("staged artifact dimension round-trip failed")
        if verify_export:
            verification = _verify_exported_manifold(
                manifold=manifold,
                encoder=encoder,
                decoder=decoder,
                consistency_samples=consistency_samples,
                scale=scale,
                offset=offset,
            )
            payload["verification"] = {
                "status": "passed",
                **verification,
            }
            _write_pickle(temporary, payload)
            load_nonlinear_decoder_manifold(
                temporary,
                field,
                layout.grid,
                layout.subdomains,
            )
        if checked_deadline is not None and time.monotonic() >= checked_deadline:
            raise _InvocationTimeLimit(
                "invocation deadline reached before artifact publication"
            )
        backup: Path | None = None
        published = False
        try:
            if target.exists():
                backup_descriptor, backup_name = tempfile.mkstemp(
                    prefix=f".{target.name}.", suffix=".backup", dir=target.parent
                )
                os.close(backup_descriptor)
                backup_candidate = Path(backup_name)
                backup_candidate.unlink()
                try:
                    shutil.copyfile(target, backup_candidate)
                except BaseException:
                    backup_candidate.unlink(missing_ok=True)
                    raise
                backup = backup_candidate
            os.replace(temporary, target)
            published = True
            final_manifold = load_nonlinear_decoder_manifold(
                target,
                field,
                layout.grid,
                layout.subdomains,
            )
            if (
                final_manifold.input_size != encoder.input_size
                or final_manifold.latent_size != encoder.latent_size
            ):
                raise RuntimeError("published artifact dimension round-trip failed")
        except BaseException:
            if backup is not None and backup.exists():
                os.replace(backup, target)
            elif published:
                target.unlink(missing_ok=True)
            raise
        else:
            if backup is not None:
                backup.unlink(missing_ok=True)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return payload


def _plot_history(
    path: Path,
    train_history: Sequence[float],
    validation_history: Sequence[float],
    learning_rate_history: Sequence[float],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(train_history) + 1)
    figure, loss_axis = plt.subplots(figsize=(6.4, 4.2))
    loss_axis.plot(epochs, train_history, label="train MSE")
    loss_axis.plot(epochs, validation_history, label="validation MSE")
    loss_axis.set_xlabel("epoch")
    loss_axis.set_ylabel("MSE")
    if (
        train_history
        and validation_history
        and all(value > 0.0 for value in [*train_history, *validation_history])
    ):
        loss_axis.set_yscale("log")
    loss_axis.grid(True, alpha=0.3)
    learning_rate_axis = loss_axis.twinx()
    learning_rate_axis.plot(
        epochs,
        learning_rate_history,
        color="black",
        linestyle="--",
        label="learning rate",
    )
    learning_rate_axis.set_ylabel("learning rate")
    if learning_rate_history and all(value > 0.0 for value in learning_rate_history):
        learning_rate_axis.set_yscale("log")
    loss_lines, loss_labels = loss_axis.get_legend_handles_labels()
    rate_lines, rate_labels = learning_rate_axis.get_legend_handles_labels()
    loss_axis.legend(loss_lines + rate_lines, loss_labels + rate_labels)
    figure.tight_layout()
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".png", dir=target.parent
    )
    os.close(file_descriptor)
    temporary = Path(temporary_name)
    try:
        figure.savefig(temporary, dpi=150)
        if temporary.stat().st_size == 0:
            raise RuntimeError("history plot staging produced an empty file")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    finally:
        plt.close(figure)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Run independent u/v AE training with configured evaluation data."""

    invocation_start = time.monotonic()
    fields = _validate_training_arguments(args)
    device = _resolve_device(args.device)
    selected_paths = _select_case_directories(args)
    validation_uses_train = args.val_mode == "train"
    test_uses_train = args.test_mode == "train"
    prepared = _prepare_training_data(
        selected_paths,
        fields=fields,
        norm_mode=args.norm_mode,
        norm_kind=args.norm_kind,
        norm_eps=float(args.norm_eps),
        validation_uses_train=validation_uses_train,
        test_uses_train=test_uses_train,
    )
    provenance_layout = prepared.layout
    records_by_role = prepared.records_by_role
    split_names = {
        "train": args.train_split,
        "validation": args.train_split if validation_uses_train else args.val_split,
        "test": args.train_split if test_uses_train else args.test_split,
    }
    results_root = Path(args.results_root).expanduser().resolve()
    dataset = build_dataset_metadata(
        results_root,
        args.dataset_identifier,
        provenance_layout,
        split_names,
        records_by_role,
    )
    expected_counts = {
        role: sum(int(record["sample_count"]) for record in records_by_role[role])
        for role in ("train", "validation", "test")
    }
    if validation_uses_train:
        train_ratio = 1.0
    else:
        train_validation_count = (
            expected_counts["train"] + expected_counts["validation"]
        )
        if train_validation_count <= 0:
            raise RuntimeError("train and validation sample counts must be positive")
        train_ratio = expected_counts["train"] / train_validation_count
    subdomains = provenance_layout.subdomains
    output_directory = (
        Path(args.model_root).expanduser().resolve()
        / f"nsub_{subdomains.nsub_x:02d}x{subdomains.nsub_y:02d}"
        / args.tag
    )
    output_directory.mkdir(parents=True, exist_ok=True)
    max_train_seconds = (
        None if args.max_train_hours is None else float(args.max_train_hours) * 3600.0
    )
    deadline = (
        None if max_train_seconds is None else invocation_start + max_train_seconds
    )
    summary: dict[str, Any] = {
        "schema_version": _SUMMARY_SCHEMA,
        "status": "in_progress",
        "dataset": dataset,
        "requested_fields": list(fields),
        "validation_mode": args.val_mode,
        "test_mode": args.test_mode,
        "output_directory": (
            f"nsub_{subdomains.nsub_x:02d}x{subdomains.nsub_y:02d}/{args.tag}"
        ),
        "reconstruction_error_metric": _RECONSTRUCTION_ERROR_METRIC,
        "device": str(device),
        "seed": int(args.seed),
        "deterministic": bool(args.deterministic),
        "sample_counts": dict(expected_counts),
        "fields": {},
        "pair_validation": False,
    }
    completed_fields: list[FieldName] = []
    artifact_paths: dict[FieldName, Path] = {}
    run_ids: dict[FieldName, str] = {}
    run_stems: dict[FieldName, str] = {}

    for field_index, field in enumerate(fields):
        if field_index > 0 and max_train_seconds is not None:
            elapsed = time.monotonic() - invocation_start
            if elapsed >= max_train_seconds:
                summary["status"] = "time_limit"
                summary["unprocessed_fields"] = list(fields[field_index:])
                break

        layout = provenance_layout
        field_tensors = prepared.tensors_by_field.pop(field)
        train_tensor = field_tensors["train"]
        validation_tensor = field_tensors["validation"]
        test_tensor = field_tensors["test"]
        normalization = prepared.normalization_by_field.pop(field)
        consistency_samples = prepared.consistency_by_field.pop(field)
        print(
            f"AE {field} case counts: train={dataset['train_case_count']} "
            f"validation={dataset['validation_case_count']} "
            f"test={dataset['test_case_count']}"
        )
        print(
            f"AE {field} samples: train={tuple(train_tensor.shape)} "
            f"validation={tuple(validation_tensor.shape)} "
            f"test={tuple(test_tensor.shape)}"
        )
        scale = normalization["scale"]
        offset = normalization["offset"]
        mask, connectivity = build_mask(
            layout.subdomains.local_shape,
            args.mask_type,
            int(args.mask_k),
            int(args.mask_b),
            int(args.mask_db),
        )
        if args.en_layer_type == "sparse" and not np.all(np.any(mask, axis=0)):
            unused_columns = np.flatnonzero(~np.any(mask, axis=0)).tolist()
            raise ValueError(
                "sparse encoder requires every decoder hidden column to have "
                f"connectivity; unused columns: {unused_columns}"
            )
        decoder_hidden_size = int(mask.shape[1])
        if args.en_layer_type == "dense":
            effective_encoder_hidden_sizes = (
                []
                if list(args.en_hidden_sizes) == [0]
                else [int(value) for value in args.en_hidden_sizes]
            )
        else:
            effective_encoder_hidden_sizes = [decoder_hidden_size]
        architecture = _architecture_metadata(
            args=args,
            effective_encoder_hidden_sizes=effective_encoder_hidden_sizes,
            decoder_hidden_size=decoder_hidden_size,
            mask=mask,
            connectivity=connectivity,
        )
        run_signature = _run_signature(
            dataset_fingerprint=str(dataset["fingerprint"]),
            field=field,
            layout=layout,
            normalization=normalization,
            architecture=architecture,
            args=args,
        )
        run_signature_sha256 = stable_json_hash(run_signature)
        run_id = run_signature_sha256[:16]
        stem = _training_file_stem(
            args=args,
            field_token=field,
            train_ratio=train_ratio,
            run_id=run_id,
        )
        run_ids[field] = run_id
        run_stems[field] = stem
        checkpoint_path = output_directory / f"{stem}.pth"
        artifact_path = output_directory / f"{stem}_AE_scaled.pkl"
        history_path = output_directory / f"{stem}_history.png"
        resume_checkpoint_path = (
            _resume_checkpoint_path(
                requested_path=checkpoint_path,
                output_directory=output_directory,
                field=field,
                run_id=run_id,
                latent_size=int(args.latent_size),
                num_epochs=int(args.num_epochs),
            )
            if args.resume_ckpt
            else None
        )

        deterministic_settings = set_reproducibility(
            int(args.seed), bool(args.deterministic)
        )
        encoder_connectivity = np.vstack([connectivity[1], connectivity[0]]).astype(
            np.int64, copy=False
        )
        encoder = Encoder(
            layout.subdomains.N_local,
            effective_encoder_hidden_sizes,
            int(args.latent_size),
            args.activation,
            scale,
            offset,
            layer_type=args.en_layer_type,
            mask=mask.T if args.en_layer_type == "prune" else None,
            connectivity=(
                encoder_connectivity if args.en_layer_type == "sparse" else None
            ),
            bias=bool(args.bias),
        )
        decoder = Decoder(
            int(args.latent_size),
            decoder_hidden_size,
            layout.subdomains.N_local,
            args.activation,
            scale,
            offset,
            layer_type=args.de_layer_type,
            mask=mask if args.de_layer_type == "prune" else None,
            connectivity=connectivity if args.de_layer_type == "sparse" else None,
            bias=bool(args.bias),
        )
        parameter_counts = {
            "encoder": count_active_parameters(encoder),
            "decoder": count_active_parameters(decoder),
        }
        parameter_counts["total"] = (
            parameter_counts["encoder"] + parameter_counts["decoder"]
        )
        training_result = train_one_field(
            field=field,
            encoder=encoder,
            decoder=decoder,
            train_tensor=train_tensor,
            validation_tensor=validation_tensor,
            device=device,
            args=args,
            checkpoint_path=checkpoint_path,
            resume_checkpoint_path=resume_checkpoint_path,
            run_id=run_id,
            run_signature=run_signature,
            run_signature_sha256=run_signature_sha256,
            dataset=dataset,
            layout_metadata={
                **_layout_metadata(layout),
                "local_shape": list(layout.subdomains.local_shape),
                "input_size": layout.subdomains.N_local,
            },
            architecture=architecture,
            normalization=normalization,
            deterministic_settings=deterministic_settings,
            parameter_counts=parameter_counts,
            invocation_start=invocation_start,
            max_train_seconds=max_train_seconds,
        )
        training_time_limited = training_result["status"] == "time_limit"
        encoder = training_result["encoder"]
        decoder = training_result["decoder"]
        train_metrics = evaluate_autoencoder(
            encoder,
            decoder,
            train_tensor,
            batch_size=int(args.batch_size),
            device=device,
        )
        validation_metrics = evaluate_autoencoder(
            encoder,
            decoder,
            validation_tensor,
            batch_size=int(args.batch_size),
            device=device,
        )
        test_metrics = evaluate_autoencoder(
            encoder,
            decoder,
            test_tensor,
            batch_size=int(args.batch_size),
            device=device,
        )
        best_validation_mse = float(training_result["best_validation_mse"])
        if not math.isfinite(best_validation_mse):
            if int(training_result["completed_epoch"]) != 0:
                raise RuntimeError(
                    "trained model has a nonfinite best validation metric"
                )
            best_validation_mse = float(validation_metrics["mse"])
        training_metadata = {
            "checkpoint_schema_version": _CHECKPOINT_SCHEMA,
            "run_id": run_id,
            "run_signature_sha256": run_signature_sha256,
            "seed": int(args.seed),
            "deterministic": bool(args.deterministic),
            "best_epoch": int(training_result["best_epoch"]),
            "completed_epoch": int(training_result["completed_epoch"]),
            "stop_reason": str(training_result["stop_reason"]),
            "best_validation_mse": best_validation_mse,
            "train_mse": float(train_metrics["mse"]),
            "validation_mse": float(validation_metrics["mse"]),
            "test_mse": float(test_metrics["mse"]),
            "reconstruction_error_metric": _RECONSTRUCTION_ERROR_METRIC,
            "train_reconstruction_error": float(train_metrics["reconstruction_error"]),
            "validation_reconstruction_error": float(
                validation_metrics["reconstruction_error"]
            ),
            "test_reconstruction_error": float(test_metrics["reconstruction_error"]),
            "training_sample_count": expected_counts["train"],
            "validation_sample_count": expected_counts["validation"],
            "test_sample_count": expected_counts["test"],
            "active_encoder_parameters": parameter_counts["encoder"],
            "active_decoder_parameters": parameter_counts["decoder"],
            "active_total_parameters": parameter_counts["total"],
        }
        if (
            not training_time_limited
            and training_result["stop_reason"] != "early_stop"
            and deadline is not None
            and time.monotonic() >= deadline
        ):
            if args.checkpoint_interval is not None:
                _mark_checkpoint_time_limit(checkpoint_path)
            training_time_limited = True
            training_result["status"] = "time_limit"
            training_result["stop_reason"] = "time_limit"
            training_metadata["stop_reason"] = "time_limit"
        try:
            artifact_payload = export_scaled_ae_artifact(
                encoder=encoder,
                decoder=decoder,
                field=field,
                layout=layout,
                dataset_metadata=dataset,
                normalization=normalization,
                training_metadata=training_metadata,
                output_path=artifact_path,
                verify_export=bool(args.verify_export),
                consistency_samples=consistency_samples,
                deadline=(
                    None
                    if training_time_limited
                    or training_result["stop_reason"] == "early_stop"
                    else deadline
                ),
            )
        except _InvocationTimeLimit:
            if args.checkpoint_interval is not None:
                _mark_checkpoint_time_limit(checkpoint_path)
            training_time_limited = True
            training_result["status"] = "time_limit"
            training_result["stop_reason"] = "time_limit"
            training_metadata["stop_reason"] = "time_limit"
            artifact_payload = export_scaled_ae_artifact(
                encoder=encoder,
                decoder=decoder,
                field=field,
                layout=layout,
                dataset_metadata=dataset,
                normalization=normalization,
                training_metadata=training_metadata,
                output_path=artifact_path,
                verify_export=bool(args.verify_export),
                consistency_samples=consistency_samples,
                deadline=None,
            )
        artifact_sha256 = sha256_file(artifact_path)
        history_filename: str | None = None
        if args.plot_history:
            _plot_history(
                history_path,
                training_result["train_loss_history"],
                training_result["validation_loss_history"],
                training_result["learning_rate_history"],
            )
            history_filename = history_path.name
        field_summary = {
            "run_id": run_id,
            "run_signature_sha256": run_signature_sha256,
            "checkpoint_filename": (
                checkpoint_path.name
                if args.checkpoint_interval is not None
                else None
            ),
            "artifact_filename": artifact_path.name,
            "artifact_sha256": artifact_sha256,
            "history_plot_filename": history_filename,
            "input_size": layout.subdomains.N_local,
            "latent_size": int(args.latent_size),
            "encoder_layer_dimensions": encoder.layer_dimensions,
            "decoder_layer_dimensions": decoder.layer_dimensions,
            "architecture": architecture,
            "normalization": {
                "mode": args.norm_mode,
                "kind": args.norm_kind,
                "eps": float(args.norm_eps),
                "scale_shape": list(scale.shape),
                "offset_shape": list(offset.shape),
                "scale_sha256": normalization["scale_sha256"],
                "offset_sha256": normalization["offset_sha256"],
                "absorbed_into_weights": True,
            },
            "training_sample_count": expected_counts["train"],
            "validation_sample_count": expected_counts["validation"],
            "test_sample_count": expected_counts["test"],
            "completed_epoch": int(training_result["completed_epoch"]),
            "best_epoch": int(training_result["best_epoch"]),
            "stop_reason": str(training_result["stop_reason"]),
            "best_validation_mse": best_validation_mse,
            "train_mse": float(train_metrics["mse"]),
            "validation_mse": float(validation_metrics["mse"]),
            "test_mse": float(test_metrics["mse"]),
            "reconstruction_error_metric": _RECONSTRUCTION_ERROR_METRIC,
            "train_reconstruction_error": float(train_metrics["reconstruction_error"]),
            "validation_reconstruction_error": float(
                validation_metrics["reconstruction_error"]
            ),
            "test_reconstruction_error": float(test_metrics["reconstruction_error"]),
            "active_encoder_parameters": parameter_counts["encoder"],
            "active_decoder_parameters": parameter_counts["decoder"],
            "active_total_parameters": parameter_counts["total"],
            "verification": dict(artifact_payload["verification"]),
            "deterministic_settings": deterministic_settings,
        }
        summary["fields"][field] = field_summary
        artifact_paths[field] = artifact_path
        completed_fields.append(field)
        # The next field already has its own prepared tensor storage.  Release
        # this field's full datasets and trained modules before advancing so
        # they cannot overlap with the next model's optimizer state.
        del field_tensors
        del train_tensor, validation_tensor, test_tensor
        del consistency_samples, artifact_payload
        del training_result, encoder, decoder
        del mask, connectivity, encoder_connectivity
        if training_time_limited:
            summary["status"] = "time_limit"
            summary["unprocessed_fields"] = list(fields[field_index + 1 :])
            break

    if len(completed_fields) == len(fields):
        if summary["status"] != "time_limit" and set(fields) == {"u", "v"}:
            load_manifold_pair(
                {
                    "kind": "ae",
                    "u_artifact": artifact_paths["u"],
                    "v_artifact": artifact_paths["v"],
                },
                provenance_layout.grid,
                provenance_layout.subdomains,
            )
            summary["pair_validation"] = True
        if summary["status"] != "time_limit":
            summary["status"] = "completed"
    elif summary["status"] == "in_progress":
        summary["status"] = "time_limit"
    summary["completed_fields"] = list(completed_fields)
    if args.save_summary:
        if len(fields) == 1 and fields[0] in run_stems:
            summary_stem = run_stems[fields[0]]
        else:
            summary_run_id = stable_json_hash(
                {
                    "requested_fields": list(fields),
                    "field_run_ids": {
                        field: run_ids[field] for field in sorted(run_ids)
                    },
                }
            )[:16]
            summary_stem = _training_file_stem(
                args=args,
                field_token="".join(fields),
                train_ratio=train_ratio,
                run_id=summary_run_id,
            )
        summary_filename = f"train_summary_{summary_stem}.json"
        summary["summary_filename"] = summary_filename
        write_json_atomic(output_directory / summary_filename, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train independent Burgers u/v autoencoders with case-level "
            "validation, optional train-data reuse for overfitting checks, "
            "and canonical physical-I/O artifact export."
        )
    )
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--train_split", default="train")
    parser.add_argument(
        "--val_mode",
        choices=("separate", "train"),
        default="separate",
        help="use the validation split or reuse the selected train cases",
    )
    parser.add_argument("--val_split", default="validation")
    parser.add_argument(
        "--test_mode",
        choices=("separate", "train"),
        default="separate",
        help="use the test split or reuse the selected train cases",
    )
    parser.add_argument("--test_split", default="test")

    parser.add_argument("--train_case_start", type=int)
    parser.add_argument("--train_case_end", type=int)
    parser.add_argument("--train_case_ids", nargs="+", type=int)
    parser.add_argument("--val_case_start", type=int)
    parser.add_argument("--val_case_end", type=int)
    parser.add_argument("--val_case_ids", nargs="+", type=int)
    parser.add_argument("--test_case_start", type=int)
    parser.add_argument("--test_case_end", type=int)
    parser.add_argument("--test_case_ids", nargs="+", type=int)
    parser.add_argument("--fields", nargs="+", default=["u", "v"])
    parser.add_argument("--dataset_identifier")

    parser.add_argument("--latent_size", type=int, default=5)
    parser.add_argument("--activation", choices=_ACTIVATIONS, default="silu")
    parser.add_argument("--bias", type=_strict_bool, default=False)
    parser.add_argument("--en_layer_type", choices=_LAYER_TYPES, default="dense")
    parser.add_argument("--de_layer_type", choices=_LAYER_TYPES, default="prune")
    parser.add_argument("--en_hidden_sizes", nargs="+", type=int, default=[128])
    parser.add_argument("--mask_type", choices=_MASK_TYPES, default="old")
    parser.add_argument("--mask_k", "--k", dest="mask_k", type=int, default=0)
    parser.add_argument("--mask_b", "--b", dest="mask_b", type=int, default=100)
    parser.add_argument("--mask_db", "--db", dest="mask_db", type=int, default=10)

    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--num_epochs", type=int, default=10000)
    parser.add_argument("--print_interval", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--lr_patience", type=int, default=300)
    parser.add_argument("--early_stop_patience", type=int, default=600)
    parser.add_argument(
        "--checkpoint_interval",
        type=int,
        help=(
            "enable resumable .pth checkpoints and save every N epochs; "
            "omit this option to disable checkpoint writing"
        ),
    )
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--deterministic", type=_strict_bool, default=True)
    parser.add_argument(
        "--resume_ckpt",
        action="store_true",
        help="resume from the matching .pth checkpoint; requires --checkpoint_interval",
    )
    parser.add_argument("--max_train_hours", type=float)
    parser.add_argument("--device", default="auto")

    parser.add_argument("--norm_mode", choices=_NORMALIZATION_MODES, default="global")
    parser.add_argument("--norm_kind", choices=_NORMALIZATION_KINDS, default="standardize")
    parser.add_argument("--norm_eps", type=float, default=1.0e-12)
    parser.add_argument("--model_root", default="basis/models")
    parser.add_argument("--tag", default="ae")
    parser.add_argument(
        "--verify_export",
        action="store_true",
        help="verify exported Torch/NumPy encode, decode, and Jacobian consistency",
    )
    parser.add_argument("--save_summary", action="store_true")
    parser.add_argument("--plot_history", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        summary = run_training(args)
    except (
        ImportError,
        json.JSONDecodeError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for field in summary.get("completed_fields", []):
        field_summary = summary["fields"][field]
        verification = field_summary["verification"]
        print(
            f"AE {field}: artifact={field_summary['artifact_filename']} "
            f"best_epoch={field_summary['best_epoch']} "
            f"train_mse={field_summary['train_mse']:.8e} "
            f"validation_mse={field_summary['validation_mse']:.8e} "
            f"test_mse={field_summary['test_mse']:.8e} "
            f"sha256={field_summary['artifact_sha256']}"
        )
        print(
            f"AE {field} relative_frobenius: "
            f"train={field_summary['train_reconstruction_error']:.8e} "
            f"validation={field_summary['validation_reconstruction_error']:.8e} "
            f"test={field_summary['test_reconstruction_error']:.8e}"
        )
        if verification["status"] == "passed":
            print(
                f"AE {field} verification: "
                f"encode_abs={verification['encode_max_absolute_difference']:.3e} "
                f"decode_abs={verification['decode_max_absolute_difference']:.3e} "
                f"jac_autograd_abs="
                f"{verification['jacobian_autograd_max_absolute_difference']:.3e} "
                f"jac_fd_abs="
                f"{verification['jacobian_finite_difference_max_absolute_difference']:.3e}"
            )
        else:
            print(f"AE {field} verification: skipped (--verify_export not set)")
    if summary["status"] != "completed":
        print("error: AE training stopped at the global time limit", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

'''
Example: reuse train case 0 for validation and test overfitting checks.

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate myenv

python basis/train/train_ae.py \
  --results_root datasets/burgers_small_v1 \
  --model_root basis/models \
  --train_case_start 0 \
  --train_case_end 1 \
  --val_mode train \
  --test_mode train \
  --fields u v \
  --batch_size 459 \
  --num_epochs 10000 \
  --tag ae_train0 \
  --norm_mode none \
  --norm_kind none \
  --latent_size 10 \
  --bias false \
  --en_layer_type dense \
  --en_hidden_sizes 320 160 80 \
  --de_layer_type prune \
  --activation silu \
  --mask_type knn \
  --mask_k 5 \
  --mask_b 100 \
  --mask_db 10 \
  --print_interval 100 \
  --lr 1e-3 \
  --lr_patience 100 \
  --early_stop_patience 1000 \
  --save_summary \
  --plot_history \
  --device mps
'''
