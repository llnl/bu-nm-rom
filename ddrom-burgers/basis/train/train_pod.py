#!/usr/bin/env python3
"""Train shared local POD bases from Burgers FOM train/test trajectories.

Direct entry point: ``basis/train/train_pod.py``.
Use ``--energy_tol ... --extra_r_fixed ...`` to evaluate energy-selected and
additional fixed ranks in one sweep while retaining both selection criteria.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import numbers
import os
from pathlib import Path, PureWindowsPath
import pickle
import sys
import tempfile
from typing import Any, Literal

import numpy as np
import numpy.typing as npt


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from ddom_burgers.ddrom.artifacts import (
    ARTIFACT_SCHEMA_VERSION,
    SCALAR_ORDERING,
    STATE_ORDERING,
    load_manifold_pair,
    load_pod_manifold,
)
from ddom_burgers.metadata import (
    read_json,
    sha256_file,
    stable_json_hash,
    write_json_atomic,
)
from ddom_burgers.training_data import (
    FOMCaseData,
    TrainingLayout,
    collect_case_field_samples,
    list_case_dirs,
    load_fom_case,
)


Float64Vector = npt.NDArray[np.float64]
Float64Matrix = npt.NDArray[np.float64]
FieldName = Literal["u", "v"]
RankMode = Literal["energy_tol", "r_fixed", "r_fixed_by_field", "mixed"]
ArtifactKey = tuple[FieldName, int]

_FOM_MANIFEST_SCHEMA = "ddom_burgers.fom_dataset_manifest.v1"
_FINGERPRINT_SCHEMA = "ddom_burgers.pod_dataset_fingerprint.v1"
_DATASET_METADATA_SCHEMA = "ddom_burgers.pod_dataset_metadata.v1"
_SUMMARY_SCHEMA = "ddom_burgers.pod_training_summary.v2"
_RECONSTRUCTION_ERROR_METRIC = "relative_frobenius"
_ORTHONORMAL_TOLERANCE = 1.0e-10


def _real_sample_matrix(
    samples: npt.ArrayLike,
    *,
    name: str,
) -> Float64Matrix:
    """Validate and copy one finite real sample matrix into C-order float64."""

    try:
        source = np.asarray(samples)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real numeric matrix") from exc
    if source.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got {source.shape}")
    if source.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample")
    if source.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature")
    if source.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            f"{name} must have a real numeric dtype, got {source.dtype}"
        )
    result = np.array(source, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains nonfinite values")
    return result


def _real_sample_matrix_view(
    samples: npt.ArrayLike,
    *,
    name: str,
) -> Float64Matrix:
    """Validate a sample matrix, copying only when dtype or order requires it."""

    try:
        source = np.asarray(samples)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real numeric matrix") from exc
    if source.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional, got {source.shape}")
    if source.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one sample")
    if source.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature")
    if source.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            f"{name} must have a real numeric dtype, got {source.dtype}"
        )
    result = np.asarray(source, dtype=np.float64, order="C")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains nonfinite values")
    return result


class _CovarianceStatistics:
    __slots__ = (
        "sample_count",
        "mean",
        "covariance",
        "reference_frobenius_norm",
    )

    def __init__(
        self,
        *,
        sample_count: int,
        mean: Float64Vector,
        covariance: Float64Matrix,
        reference_frobenius_norm: float,
    ) -> None:
        self.sample_count = sample_count
        self.mean = mean
        self.covariance = covariance
        self.reference_frobenius_norm = reference_frobenius_norm


class _CenteredCovarianceAccumulator:
    """Merge centered case batches without materializing a whole split."""

    def __init__(self, feature_count: int) -> None:
        if isinstance(feature_count, bool) or not isinstance(
            feature_count, numbers.Integral
        ):
            raise TypeError("feature_count must be an integer")
        checked_feature_count = int(feature_count)
        if checked_feature_count <= 0:
            raise ValueError("feature_count must be positive")
        self.feature_count = checked_feature_count
        self.sample_count = 0
        self._mean = np.zeros(checked_feature_count, dtype=np.float64)
        self._scatter = np.zeros(
            (checked_feature_count, checked_feature_count), dtype=np.float64
        )
        self._reference_frobenius_norm = 0.0

    def update(self, samples: npt.ArrayLike) -> None:
        matrix = _real_sample_matrix_view(samples, name="samples")
        if matrix.shape[1] != self.feature_count:
            raise ValueError(
                "samples feature count does not match accumulator: "
                f"expected {self.feature_count}, got {matrix.shape[1]}"
            )

        batch_count = int(matrix.shape[0])
        batch_mean = np.mean(matrix, axis=0, dtype=np.float64)
        centered = matrix - batch_mean
        batch_scatter = centered.T @ centered
        if not np.all(np.isfinite(batch_mean)) or not np.all(
            np.isfinite(batch_scatter)
        ):
            raise ValueError("sample covariance accumulation produced nonfinite values")

        batch_reference_norm = float(np.linalg.norm(matrix))
        if not math.isfinite(batch_reference_norm):
            raise ValueError("sample Frobenius norm is nonfinite")
        self._reference_frobenius_norm = math.hypot(
            self._reference_frobenius_norm, batch_reference_norm
        )

        if self.sample_count == 0:
            self._mean[...] = batch_mean
            self._scatter[...] = batch_scatter
            self.sample_count = batch_count
            return

        previous_count = self.sample_count
        combined_count = previous_count + batch_count
        delta = batch_mean - self._mean
        batch_weight = float(batch_count) / float(combined_count)
        cross_weight = float(previous_count) * batch_weight

        self._scatter += batch_scatter
        cross = np.multiply.outer(delta, delta)
        cross *= cross_weight
        self._scatter += cross
        self._mean += batch_weight * delta
        self.sample_count = combined_count
        if not np.all(np.isfinite(self._mean)) or not np.all(
            np.isfinite(self._scatter)
        ):
            raise ValueError("merged covariance statistics are nonfinite")

    def finalize(self) -> _CovarianceStatistics:
        if self.sample_count <= 0:
            raise ValueError("cannot finalize covariance without samples")
        covariance = self._scatter / float(self.sample_count)
        covariance = 0.5 * (covariance + covariance.T)
        if not np.all(np.isfinite(covariance)):
            raise ValueError("centered covariance is nonfinite in float64")
        return _CovarianceStatistics(
            sample_count=self.sample_count,
            mean=np.array(self._mean, dtype=np.float64, order="C", copy=True),
            covariance=np.ascontiguousarray(covariance, dtype=np.float64),
            reference_frobenius_norm=self._reference_frobenius_norm,
        )


def _eigendecompose_covariance(
    covariance: npt.ArrayLike,
) -> tuple[Float64Vector, Float64Matrix]:
    source = np.asarray(covariance)
    if source.ndim != 2 or source.shape[0] == 0 or source.shape[0] != source.shape[1]:
        raise ValueError(
            f"covariance must be a nonempty square matrix, got {source.shape}"
        )
    if source.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            f"covariance must have a real numeric dtype, got {source.dtype}"
        )
    matrix = np.asarray(source, dtype=np.float64, order="C")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("covariance contains nonfinite values")
    feature_count = int(matrix.shape[0])

    evals_ascending, evecs_ascending = np.linalg.eigh(matrix)
    descending = np.argsort(evals_ascending, kind="stable")[::-1]
    evals = np.array(
        evals_ascending[descending], dtype=np.float64, order="C", copy=True
    )
    Phi_full = np.array(
        evecs_ascending[:, descending], dtype=np.float64, order="C", copy=True
    )
    if not np.all(np.isfinite(evals)) or not np.all(np.isfinite(Phi_full)):
        raise ValueError("POD eigendecomposition produced nonfinite values")

    eigenvalue_scale = max(
        float(np.max(np.abs(evals))),
        float(np.max(np.abs(matrix))),
    )
    negative_tolerance = (
        100.0
        * np.finfo(np.float64).eps
        * max(1, feature_count)
        * eigenvalue_scale
    )
    if float(np.min(evals)) < -negative_tolerance:
        raise ValueError(
            "centered covariance is materially non-PSD: "
            f"minimum eigenvalue {float(np.min(evals)):.17g} is below "
            f"-{negative_tolerance:.17g}"
        )

    gram = Phi_full.T @ Phi_full
    identity = np.eye(feature_count, dtype=np.float64)
    if not np.allclose(
        gram,
        identity,
        rtol=0.0,
        atol=_ORTHONORMAL_TOLERANCE,
    ):
        maximum_error = float(np.max(np.abs(gram - identity)))
        raise RuntimeError(
            "POD eigenvectors are not orthonormal within "
            f"{_ORTHONORMAL_TOLERANCE:.1e}; maximum error "
            f"{maximum_error:.17g}"
        )
    return evals, Phi_full


def train_pod_cov(
    X_train: npt.ArrayLike,
) -> tuple[Float64Vector, Float64Matrix, Float64Vector, Float64Matrix]:
    """Return centered mean, covariance, descending eigenvalues, and basis.

    The covariance is the population covariance ``Xc.T @ Xc / M``.  This
    function intentionally uses ``numpy.linalg.eigh`` rather than an SVD.
    """

    samples = _real_sample_matrix(X_train, name="X_train")
    sample_count, _ = samples.shape
    mu = np.mean(samples, axis=0, dtype=np.float64)
    if not np.all(np.isfinite(mu)):
        raise ValueError("X_train mean is nonfinite in float64")
    centered = samples - mu
    covariance = (centered.T @ centered) / float(sample_count)
    covariance = 0.5 * (covariance + covariance.T)
    if not np.all(np.isfinite(covariance)):
        raise ValueError("X_train covariance is nonfinite in float64")

    evals, Phi_full = _eigendecompose_covariance(covariance)
    return (
        np.ascontiguousarray(mu, dtype=np.float64),
        np.ascontiguousarray(covariance, dtype=np.float64),
        evals,
        Phi_full,
    )


def pod_reconstruction_error(
    X: npt.ArrayLike,
    mu: npt.ArrayLike,
    Phi: npt.ArrayLike,
) -> float:
    """Compute relative Frobenius POD reconstruction error."""

    samples = _real_sample_matrix(X, name="X")
    mean_source = np.asarray(mu)
    basis_source = np.asarray(Phi)
    if mean_source.dtype.kind not in ("i", "u", "f"):
        raise TypeError(f"mu must have a real numeric dtype, got {mean_source.dtype}")
    if basis_source.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            f"Phi must have a real numeric dtype, got {basis_source.dtype}"
        )
    mean = np.array(mean_source, dtype=np.float64, order="C", copy=True)
    basis = np.array(basis_source, dtype=np.float64, order="C", copy=True)
    feature_count = samples.shape[1]
    if mean.shape != (feature_count,):
        raise ValueError(
            f"mu must have shape ({feature_count},), got {mean.shape}"
        )
    if basis.ndim != 2 or basis.shape[0] != feature_count:
        raise ValueError(
            "Phi must have shape (N_local, r) with "
            f"N_local={feature_count}, got {basis.shape}"
        )
    if basis.shape[1] == 0:
        raise ValueError("Phi must contain at least one basis vector")
    if basis.shape[1] > feature_count:
        raise ValueError(
            f"Phi rank {basis.shape[1]} exceeds N_local={feature_count}"
        )
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(basis)):
        raise ValueError("mu and Phi must contain only finite values")

    centered = samples - mean
    latent = centered @ basis
    reconstructed = mean + latent @ basis.T
    numerator = float(np.linalg.norm(reconstructed - samples))
    denominator = float(np.linalg.norm(samples))
    if denominator == 0.0:
        raise ValueError("reconstruction error is undefined for zero-norm samples")
    result = numerator / denominator
    if not math.isfinite(result):
        raise ValueError("reconstruction error is nonfinite")
    return result


def _training_errors_from_spectrum(
    evals: npt.ArrayLike,
    *,
    sample_count: int,
    reference_frobenius_norm: float,
    ranks: Sequence[int],
) -> dict[int, float]:
    """Derive train-set POD errors from covariance tail energies."""

    if isinstance(sample_count, bool) or not isinstance(
        sample_count, numbers.Integral
    ):
        raise TypeError("sample_count must be an integer")
    checked_sample_count = int(sample_count)
    if checked_sample_count <= 0:
        raise ValueError("sample_count must be positive")
    reference_norm = float(reference_frobenius_norm)
    if not math.isfinite(reference_norm) or reference_norm < 0.0:
        raise ValueError("reference_frobenius_norm must be finite and nonnegative")
    if reference_norm == 0.0:
        raise ValueError("reconstruction error is undefined for zero-norm samples")

    energies = _nonnegative_eigenvalues(evals)
    checked_ranks = validate_requested_ranks(ranks, int(energies.size))
    # Centering M samples limits their covariance rank to M - 1.  Eigensolvers
    # may return tiny positive roundoff values in the structural null-space;
    # retaining those values can turn an O(eps) reconstruction residual into
    # an O(sqrt(eps)) reported error when M < N_local.  Do not threshold the
    # in-range spectrum: Burgers has meaningful, very small tail eigenvalues.
    structural_rank = min(int(energies.size), checked_sample_count - 1)
    if structural_rank < energies.size:
        energies[structural_rank:] = 0.0
    tail_energy = np.zeros(energies.size + 1, dtype=np.float64)
    tail_energy[:-1] = np.cumsum(energies[::-1], dtype=np.float64)[::-1]
    errors: dict[int, float] = {}
    for rank in checked_ranks:
        residual_norm = math.sqrt(float(checked_sample_count)) * math.sqrt(
            float(tail_energy[rank])
        )
        error = residual_norm / reference_norm
        if not math.isfinite(error):
            raise ValueError("train reconstruction error is nonfinite")
        errors[rank] = error
    return errors


class _MultiRankFrobeniusAccumulator:
    """Accumulate split-wide reconstruction errors one case batch at a time."""

    def __init__(
        self,
        mean: npt.ArrayLike,
        basis: npt.ArrayLike,
        ranks: Sequence[int],
    ) -> None:
        mean_source = np.asarray(mean)
        basis_source = np.asarray(basis)
        if mean_source.dtype.kind not in ("i", "u", "f"):
            raise TypeError(
                f"mean must have a real numeric dtype, got {mean_source.dtype}"
            )
        if basis_source.dtype.kind not in ("i", "u", "f"):
            raise TypeError(
                f"basis must have a real numeric dtype, got {basis_source.dtype}"
            )
        if mean_source.ndim != 1 or mean_source.size == 0:
            raise ValueError(f"mean must be a nonempty vector, got {mean_source.shape}")
        feature_count = int(mean_source.size)
        if basis_source.ndim != 2 or basis_source.shape[0] != feature_count:
            raise ValueError(
                "basis must have shape (feature_count, basis_rank), got "
                f"{basis_source.shape}"
            )
        checked_ranks = validate_requested_ranks(ranks, feature_count)
        maximum_rank = max(checked_ranks)
        if basis_source.shape[1] < maximum_rank:
            raise ValueError(
                f"basis has {basis_source.shape[1]} columns but rank "
                f"{maximum_rank} was requested"
            )
        self.mean = np.array(
            mean_source, dtype=np.float64, order="C", copy=True
        )
        self.basis = np.array(
            basis_source[:, :maximum_rank],
            dtype=np.float64,
            order="C",
            copy=True,
        )
        if not np.all(np.isfinite(self.mean)) or not np.all(
            np.isfinite(self.basis)
        ):
            raise ValueError("mean and basis must contain only finite values")
        self.ranks = checked_ranks
        self.sample_count = 0
        self._reference_frobenius_norm = 0.0
        self._residual_frobenius_norms = {
            rank: 0.0 for rank in checked_ranks
        }

    def update(self, samples: npt.ArrayLike) -> None:
        matrix = _real_sample_matrix_view(samples, name="samples")
        if matrix.shape[1] != self.mean.size:
            raise ValueError(
                "samples feature count does not match reconstruction basis: "
                f"expected {self.mean.size}, got {matrix.shape[1]}"
            )
        reference_norm = float(np.linalg.norm(matrix))
        if not math.isfinite(reference_norm):
            raise ValueError("sample Frobenius norm is nonfinite")
        self._reference_frobenius_norm = math.hypot(
            self._reference_frobenius_norm, reference_norm
        )

        residual = matrix - self.mean
        scores = residual @ self.basis
        if not np.all(np.isfinite(scores)):
            raise ValueError("POD projection produced nonfinite values")
        previous_rank = 0
        for rank in self.ranks:
            residual -= (
                scores[:, previous_rank:rank]
                @ self.basis[:, previous_rank:rank].T
            )
            residual_norm = float(np.linalg.norm(residual))
            if not math.isfinite(residual_norm):
                raise ValueError("POD residual norm is nonfinite")
            self._residual_frobenius_norms[rank] = math.hypot(
                self._residual_frobenius_norms[rank], residual_norm
            )
            previous_rank = rank
        self.sample_count += int(matrix.shape[0])

    def finalize(self) -> dict[int, float]:
        if self.sample_count <= 0:
            raise ValueError("cannot finalize reconstruction error without samples")
        if self._reference_frobenius_norm == 0.0:
            raise ValueError("reconstruction error is undefined for zero-norm samples")
        errors = {
            rank: residual_norm / self._reference_frobenius_norm
            for rank, residual_norm in self._residual_frobenius_norms.items()
        }
        if not all(math.isfinite(value) for value in errors.values()):
            raise ValueError("reconstruction error is nonfinite")
        return errors


def validate_requested_ranks(
    ranks: Sequence[object],
    N_local: int,
) -> tuple[int, ...]:
    """Validate a distinct positive rank list and return numerical order."""

    if isinstance(N_local, bool) or not isinstance(N_local, numbers.Integral):
        raise TypeError("N_local must be an integer")
    feature_count = int(N_local)
    if feature_count <= 0:
        raise ValueError("N_local must be positive")
    if isinstance(ranks, (str, bytes)) or not isinstance(ranks, Sequence):
        raise TypeError("requested ranks must be a sequence")
    if len(ranks) == 0:
        raise ValueError("requested ranks must not be empty")

    checked: list[int] = []
    for index, value in enumerate(ranks):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise TypeError(f"requested rank {index} must be an integer")
        rank = int(value)
        if rank <= 0:
            raise ValueError(f"requested rank must be positive, got {rank}")
        if rank > feature_count:
            raise ValueError(
                f"requested rank {rank} exceeds N_local={feature_count}"
            )
        checked.append(rank)
    if len(checked) != len(set(checked)):
        duplicates = sorted(
            rank for rank in set(checked) if checked.count(rank) > 1
        )
        raise ValueError(f"requested ranks contain duplicates: {duplicates}")
    return tuple(sorted(checked))


def validate_energy_tolerances(
    tolerances: Sequence[object],
) -> tuple[float, ...]:
    """Validate distinct finite POD energy fractions."""

    if isinstance(tolerances, (str, bytes)) or not isinstance(
        tolerances, Sequence
    ):
        raise TypeError("energy tolerances must be a sequence")
    if len(tolerances) == 0:
        raise ValueError("energy tolerances must not be empty")
    checked: list[float] = []
    for index, value in enumerate(tolerances):
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(f"energy tolerance {index} must be a real number")
        tolerance = float(value)
        if not math.isfinite(tolerance) or tolerance <= 0.0 or tolerance > 1.0:
            raise ValueError(
                "energy tolerance must be finite and lie in (0, 1], "
                f"got {tolerance!r}"
            )
        checked.append(tolerance)
    if len(checked) != len(set(checked)):
        duplicates = sorted(
            tolerance
            for tolerance in set(checked)
            if checked.count(tolerance) > 1
        )
        raise ValueError(f"energy tolerances contain duplicates: {duplicates}")
    return tuple(checked)


def _nonnegative_eigenvalues(evals: npt.ArrayLike) -> Float64Vector:
    source = np.asarray(evals)
    if source.ndim != 1 or source.size == 0:
        raise ValueError("evals must be a nonempty vector")
    if source.dtype.kind not in ("i", "u", "f"):
        raise TypeError(f"evals must have a real numeric dtype, got {source.dtype}")
    values = np.array(source, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(values)):
        raise ValueError("evals contains nonfinite values")
    eigenvalue_scale = float(np.max(np.abs(values)))
    numerical_tolerance = (
        100.0
        * np.finfo(np.float64).eps
        * max(1, int(values.size))
        * eigenvalue_scale
    )
    if np.any(values[1:] - values[:-1] > numerical_tolerance):
        raise ValueError("evals must be sorted in descending order")
    if float(np.min(values)) < -numerical_tolerance:
        raise ValueError(
            "evals contains a materially negative covariance eigenvalue: "
            f"{float(np.min(values)):.17g}"
        )
    return np.maximum(values, 0.0)


def captured_energy(evals: npt.ArrayLike, rank: object) -> float:
    """Return the nonnegative train-spectrum energy captured by one rank."""

    energies = _nonnegative_eigenvalues(evals)
    checked_rank = validate_requested_ranks([rank], energies.size)[0]
    energy_scale = float(np.max(energies))
    if energy_scale <= 0.0:
        return 1.0
    scaled = energies / energy_scale
    total = float(np.sum(scaled, dtype=np.float64))
    fraction = float(
        np.sum(scaled[:checked_rank], dtype=np.float64) / total
    )
    if not math.isfinite(fraction):
        raise ValueError("captured energy is nonfinite")
    return min(1.0, max(0.0, fraction))


def energy_rank(evals: npt.ArrayLike, energy_tol: object) -> int:
    """Return the smallest positive rank meeting an energy tolerance.

    A numerically zero spectrum explicitly maps every valid tolerance to rank 1.
    """

    tolerance = validate_energy_tolerances([energy_tol])[0]
    energies = _nonnegative_eigenvalues(evals)
    energy_scale = float(np.max(energies))
    if energy_scale <= 0.0:
        return 1
    scaled = energies / energy_scale
    total = float(np.sum(scaled, dtype=np.float64))
    cumulative = np.cumsum(scaled, dtype=np.float64) / total
    rank = int(np.searchsorted(cumulative, tolerance, side="left")) + 1
    return min(max(rank, 1), int(energies.size))


def parse_r_fixed_by_field(
    tokens: Sequence[str],
    fields: Sequence[str],
) -> dict[FieldName, tuple[int, ...]]:
    """Parse exact ``field=r1,r2`` sweep specifications."""

    requested_fields = _validate_fields(fields)
    if isinstance(tokens, (str, bytes)) or not isinstance(tokens, Sequence):
        raise TypeError("r_fixed_by_field must be a sequence of tokens")
    parsed: dict[FieldName, tuple[int, ...]] = {}
    for token in tokens:
        if not isinstance(token, str):
            raise TypeError("r_fixed_by_field tokens must be strings")
        if token.count("=") != 1:
            raise ValueError(
                f"invalid r_fixed_by_field token {token!r}; expected field=r1,r2"
            )
        field_text, rank_text = token.split("=", maxsplit=1)
        if field_text not in ("u", "v"):
            raise ValueError(
                f"r_fixed_by_field field must be 'u' or 'v', got {field_text!r}"
            )
        field: FieldName = field_text  # type: ignore[assignment]
        if field not in requested_fields:
            raise ValueError(
                f"r_fixed_by_field specifies unrequested field {field!r}"
            )
        if field in parsed:
            raise ValueError(
                f"r_fixed_by_field contains duplicate field token {field!r}"
            )
        pieces = rank_text.split(",")
        if not rank_text or any(not piece for piece in pieces):
            raise ValueError(
                f"r_fixed_by_field token {token!r} has an empty rank"
            )
        ranks: list[int] = []
        for piece in pieces:
            if not piece.isdecimal():
                raise ValueError(
                    f"r_fixed_by_field rank {piece!r} must be a positive integer"
                )
            rank = int(piece)
            if rank <= 0:
                raise ValueError(
                    f"r_fixed_by_field rank must be positive, got {rank}"
                )
            ranks.append(rank)
        if len(ranks) != len(set(ranks)):
            raise ValueError(
                f"r_fixed_by_field field {field!r} contains duplicate ranks"
            )
        parsed[field] = tuple(ranks)
    missing = [field for field in requested_fields if field not in parsed]
    if missing:
        raise ValueError(
            f"r_fixed_by_field is missing requested fields: {missing}"
        )
    return parsed


def _validate_fields(fields: Sequence[str]) -> tuple[FieldName, ...]:
    if isinstance(fields, (str, bytes)) or not isinstance(fields, Sequence):
        raise TypeError("fields must be a sequence")
    if len(fields) == 0:
        raise ValueError("fields must not be empty")
    checked: list[FieldName] = []
    for field in fields:
        if field not in ("u", "v"):
            raise ValueError(
                f"fields may contain only 'u' and 'v', got {field!r}"
            )
        checked.append(field)  # type: ignore[arg-type]
    if len(checked) != len(set(checked)):
        raise ValueError("fields must not contain duplicates")
    return tuple(checked)


def _layout_metadata(layout: TrainingLayout) -> dict[str, Any]:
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


class _StreamingCaseProvenance:
    """Validate case identity/layout while retaining only compact metadata."""

    def __init__(self) -> None:
        self.layout: TrainingLayout | None = None
        self._paths: dict[Path, str] = {}
        self._case_ids: dict[str, str] = {}

    def add(self, case: FOMCaseData, role: str) -> dict[str, Any]:
        if role not in ("train", "test"):
            raise ValueError(f"unsupported case role {role!r}")
        if case.case_dir in self._paths:
            raise ValueError(
                "train/test resolved case path overlap: "
                f"{case.case_dir} appears in {self._paths[case.case_dir]} "
                f"and {role}"
            )
        if case.case_id in self._case_ids:
            raise ValueError(
                "train/test case ID overlap: "
                f"{case.case_id!r} appears in {self._case_ids[case.case_id]} "
                f"and {role}"
            )
        self._paths[case.case_dir] = role
        self._case_ids[case.case_id] = role
        if self.layout is None:
            self.layout = case.layout
        else:
            _require_matching_layout(
                self.layout,
                case.layout,
                location=f"{role} case {case.case_id!r}",
            )
        return _case_record(case)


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
    split = _json_mapping(
        splits[split_name], location=f"manifest.splits.{split_name}"
    )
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
                f"manifest split {split_name!r} contains duplicate case ID "
                f"{case_id!r}"
            )
        entries_by_id[case_id] = entry
    for record in selected_records:
        case_id = str(record["case_id"])
        if case_id not in entries_by_id:
            raise ValueError(
                f"selected case ID {case_id!r} is absent from manifest split "
                f"{split_name!r}"
            )
        manifest_hash = entries_by_id[case_id].get("config_sha256")
        actual_hash = record["config_sha256"]
        if manifest_hash != actual_hash:
            raise ValueError(
                f"manifest config_sha256 mismatch for case {case_id!r}: "
                f"expected {actual_hash!r}, got {manifest_hash!r}"
            )


def _portable_identifier(value: object, *, location: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{location} must be a string")
    if not value or not value.strip():
        raise ValueError(f"{location} must be nonempty")
    if value != value.strip():
        raise ValueError(f"{location} must not have leading or trailing whitespace")
    if Path(value).is_absolute() or PureWindowsPath(value).is_absolute():
        raise ValueError(f"{location} must be a portable identifier, not a path")
    return value


def build_dataset_metadata(
    results_root: Path,
    dataset_identifier: str | None,
    layout: TrainingLayout,
    split_names: Mapping[str, str],
    case_records_by_role: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Return compact metadata that commits to the selected ordered cases."""

    manifest_path = results_root / "manifest.json"
    manifest_sha256: str | None = None
    if manifest_path.exists():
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
                    "dataset_identifier does not match manifest.dataset_name: "
                    f"{explicit_identifier!r} != {manifest_identifier!r}"
                )
        identifier = manifest_identifier
        for role in ("train", "test"):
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
        for role in ("train", "test")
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
        "validation_split": None,
        "test_split": split_names["test"],
    }
    for role in ("train", "test"):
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


def build_pod_artifact(
    *,
    field: FieldName,
    layout: TrainingLayout,
    dataset: Mapping[str, Any],
    mu: Float64Vector,
    Phi: Float64Matrix,
    evals_r: Float64Vector,
    rank_request: Mapping[str, Any],
    sample_counts: Mapping[str, int],
    captured_energy_value: float,
    train_error: float,
    test_error: float,
) -> dict[str, Any]:
    """Assemble one canonical Phase-3-compatible POD payload."""

    rank = int(Phi.shape[1])
    if rank_request["mode"] in ("energy_tol", "mixed"):
        source_tolerances = list(rank_request["source_energy_tolerances"])
        energy_tol: float | None = min(source_tolerances)
    else:
        energy_tol = None
    r_fixed: int | None = (
        None if rank_request["mode"] == "energy_tol" else rank
    )
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "kind": "pod",
        "model": "pod",
        "field": field,
        "input_size": layout.subdomains.N_local,
        "latent_size": rank,
        "grid": layout.grid.to_canonical_dict(),
        "decomposition": layout.subdomains.to_canonical_dict(),
        "local_shape": [
            layout.subdomains.Ny_local,
            layout.subdomains.Nx_local,
        ],
        "state_ordering": STATE_ORDERING,
        "scalar_ordering": SCALAR_ORDERING,
        "shared_across_subdomains": True,
        "stored_dtype": "float64",
        "runtime_dtype": "float64",
        "dataset": dict(dataset),
        "mu": np.array(mu, dtype=np.float64, order="C", copy=True),
        "Phi": np.array(Phi, dtype=np.float64, order="C", copy=True),
        "r": rank,
        "evals_r": np.array(evals_r, dtype=np.float64, order="C", copy=True),
        "n_samples": int(sample_counts["train"]),
        "energy_tol": energy_tol,
        "r_fixed": r_fixed,
        "captured_energy": float(captured_energy_value),
        "training_sample_count": int(sample_counts["train"]),
        "test_sample_count": int(sample_counts["test"]),
        "reconstruction_error_metric": _RECONSTRUCTION_ERROR_METRIC,
        "train_reconstruction_error": float(train_error),
        "test_reconstruction_error": float(test_error),
        "rank_request": dict(rank_request),
    }


def _resolve_rank_requests(
    *,
    field: FieldName,
    rank_mode: RankMode,
    evals: Float64Vector,
    N_local: int,
    energy_tolerances: Sequence[float] | None,
    fixed_ranks: Sequence[int] | None,
    fixed_ranks_by_field: Mapping[FieldName, Sequence[int]] | None,
    extra_fixed_ranks: Sequence[int] | None = None,
) -> dict[int, dict[str, Any]]:
    """Resolve a sorted rank union, preserving overlapping selection criteria."""

    if rank_mode in ("energy_tol", "mixed"):
        if energy_tolerances is None:
            raise RuntimeError("missing validated energy tolerances")
        source_tolerances: dict[int, list[float]] = {}
        for tolerance in energy_tolerances:
            rank = energy_rank(evals, tolerance)
            source_tolerances.setdefault(rank, []).append(float(tolerance))
        requests = {
            rank: {
                "mode": "energy_tol",
                "resolved_rank": rank,
                "requested_fixed_rank": None,
                "source_energy_tolerances": sorted(source_tolerances[rank]),
            }
            for rank in sorted(source_tolerances)
        }
        if rank_mode == "mixed":
            if extra_fixed_ranks is None:
                raise RuntimeError("missing supplemental fixed ranks")
            for rank in validate_requested_ranks(extra_fixed_ranks, N_local):
                if rank in requests:
                    requests[rank]["mode"] = "mixed"
                    requests[rank]["requested_fixed_rank"] = rank
                else:
                    requests[rank] = {
                        "mode": "r_fixed",
                        "resolved_rank": rank,
                        "requested_fixed_rank": rank,
                        "source_energy_tolerances": [],
                    }
        return {rank: requests[rank] for rank in sorted(requests)}
    if rank_mode == "r_fixed":
        if fixed_ranks is None:
            raise RuntimeError("missing validated fixed ranks")
        ranks = validate_requested_ranks(fixed_ranks, N_local)
    else:
        if fixed_ranks_by_field is None:
            raise RuntimeError("missing validated per-field fixed ranks")
        ranks = validate_requested_ranks(fixed_ranks_by_field[field], N_local)
    return {
        rank: {
            "mode": rank_mode,
            "resolved_rank": rank,
            "requested_fixed_rank": rank,
            "source_energy_tolerances": [],
        }
        for rank in ranks
    }


def _write_pickle(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("wb") as stream:
        pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())


def _publish_artifacts(
    output_directory: Path,
    artifact_order: Sequence[ArtifactKey],
    payloads: Mapping[ArtifactKey, Mapping[str, Any]],
    layout: TrainingLayout,
) -> tuple[dict[ArtifactKey, Path], dict[ArtifactKey, str]]:
    """Publish a validated artifact sweep with all-or-nothing rollback."""

    output_directory.mkdir(parents=True, exist_ok=True)
    artifact_paths: dict[ArtifactKey, Path] = {}
    artifact_hashes: dict[ArtifactKey, str] = {}
    with tempfile.TemporaryDirectory(
        prefix=".train_pod.", dir=output_directory
    ) as temporary_name:
        staging_directory = Path(temporary_name)
        staged_paths: dict[ArtifactKey, Path] = {}
        for key in artifact_order:
            field, rank = key
            filename = f"pod_{field}_r{rank}.pkl"
            staged_path = staging_directory / filename
            _write_pickle(staged_path, payloads[key])
            staged_paths[key] = staged_path

        for key in artifact_order:
            field, rank = key
            manifold = load_pod_manifold(
                staged_paths[key],
                field,
                layout.grid,
                layout.subdomains,
            )
            if manifold.input_size != layout.subdomains.N_local:
                raise RuntimeError(
                    f"staged {field} artifact input_size round-trip failed"
                )
            if manifold.latent_size != rank:
                raise RuntimeError(
                    f"staged {field} artifact latent_size round-trip failed"
                )

        requested_fields = {field for field, _ in artifact_order}
        representative_keys: dict[FieldName, ArtifactKey] = {}
        for key in artifact_order:
            field, _ = key
            representative_keys.setdefault(field, key)
        if requested_fields == {"u", "v"}:
            u_key = representative_keys["u"]
            v_key = representative_keys["v"]
            u_manifold, v_manifold, _ = load_manifold_pair(
                {
                    "kind": "pod",
                    "u_artifact": staged_paths[u_key],
                    "v_artifact": staged_paths[v_key],
                },
                layout.grid,
                layout.subdomains,
            )
            if u_manifold.latent_size != u_key[1]:
                raise RuntimeError("staged u/v pair has the wrong u rank")
            if v_manifold.latent_size != v_key[1]:
                raise RuntimeError("staged u/v pair has the wrong v rank")

        final_paths = {
            key: output_directory / staged_paths[key].name
            for key in artifact_order
        }
        for final_path in final_paths.values():
            if final_path.exists() and not final_path.is_file():
                raise ValueError(
                    f"artifact target must be a regular file: {final_path}"
                )

        backups: dict[ArtifactKey, Path] = {}
        published: list[ArtifactKey] = []
        try:
            for key in artifact_order:
                final_path = final_paths[key]
                if not final_path.exists():
                    continue
                backup_path = staging_directory / f".backup-{final_path.name}"
                os.replace(final_path, backup_path)
                backups[key] = backup_path
            for key in artifact_order:
                published.append(key)
                os.replace(staged_paths[key], final_paths[key])

            for key in artifact_order:
                field, rank = key
                manifold = load_pod_manifold(
                    final_paths[key],
                    field,
                    layout.grid,
                    layout.subdomains,
                )
                if (
                    manifold.input_size != layout.subdomains.N_local
                    or manifold.latent_size != rank
                ):
                    raise RuntimeError(
                        f"published {field} artifact round-trip failed"
                    )
                artifact_hashes[key] = sha256_file(final_paths[key])
            if requested_fields == {"u", "v"}:
                load_manifold_pair(
                    {
                        "kind": "pod",
                        "u_artifact": final_paths[representative_keys["u"]],
                        "v_artifact": final_paths[representative_keys["v"]],
                    },
                    layout.grid,
                    layout.subdomains,
                )
        except BaseException as exc:
            rollback_errors: list[str] = []
            for key in reversed(published):
                try:
                    final_paths[key].unlink(missing_ok=True)
                except OSError as rollback_error:
                    rollback_errors.append(str(rollback_error))
            for key, backup_path in backups.items():
                try:
                    os.replace(backup_path, final_paths[key])
                except OSError as rollback_error:
                    rollback_errors.append(str(rollback_error))
            if rollback_errors:
                joined_errors = "; ".join(rollback_errors)
                raise RuntimeError(
                    "artifact publication failed and rollback was incomplete: "
                    f"{joined_errors}"
                ) from exc
            raise
        artifact_paths.update(final_paths)
    return artifact_paths, artifact_hashes


def _plot_cumulative_energy(
    path: Path,
    evals_by_field: Mapping[FieldName, Float64Vector],
    plot_max_k: int,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots()
    for field, evals in evals_by_field.items():
        energies = _nonnegative_eigenvalues(evals)
        count = min(plot_max_k, int(energies.size))
        energy_scale = float(np.max(energies))
        if energy_scale <= 0.0:
            fractions = np.ones(count, dtype=np.float64)
        else:
            scaled = energies / energy_scale
            total = float(np.sum(scaled, dtype=np.float64))
            fractions = np.cumsum(scaled[:count], dtype=np.float64) / total
        axes.plot(np.arange(1, count + 1), fractions, label=field)
    axes.set_xlabel("POD rank")
    axes.set_ylabel("cumulative train energy")
    axes.set_ylim(0.0, 1.01)
    axes.grid(True, alpha=0.3)
    axes.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _select_case_directories(args: argparse.Namespace) -> dict[str, tuple[Path, ...]]:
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


def _rank_mode_from_args(args: argparse.Namespace) -> RankMode:
    provided: list[RankMode] = []
    if args.energy_tol is not None:
        provided.append("energy_tol")
    if args.r_fixed is not None:
        provided.append("r_fixed")
    if args.r_fixed_by_field is not None:
        provided.append("r_fixed_by_field")
    if len(provided) != 1:
        raise ValueError(
            "exactly one rank mode is required: energy_tol, r_fixed, "
            "or r_fixed_by_field"
        )
    if getattr(args, "extra_r_fixed", None) is not None:
        if provided[0] != "energy_tol":
            raise ValueError("--extra_r_fixed requires --energy_tol")
        return "mixed"
    return provided[0]


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute a bounded-memory POD sweep with configured test data."""

    fields = _validate_fields(args.fields)
    rank_mode = _rank_mode_from_args(args)
    if args.test_mode not in ("separate", "train"):
        raise ValueError("test_mode must be 'separate' or 'train'")
    if args.test_mode == "train" and any(
        value is not None
        for value in (args.test_case_start, args.test_case_end, args.test_case_ids)
    ):
        raise ValueError("test case selectors must be omitted with --test_mode train")
    if (
        isinstance(args.plot_max_k, bool)
        or not isinstance(args.plot_max_k, numbers.Integral)
        or args.plot_max_k <= 0
    ):
        raise ValueError("plot_max_k must be a positive integer")
    if not isinstance(args.tag, str) or not args.tag or args.tag in (".", ".."):
        raise ValueError("tag must be a nonempty directory name")
    if "/" in args.tag or "\\" in args.tag or "\x00" in args.tag:
        raise ValueError("tag must be one portable directory name")

    energy_tolerances: tuple[float, ...] | None = None
    fixed_ranks: tuple[int, ...] | None = None
    fixed_ranks_by_field: dict[FieldName, tuple[int, ...]] | None = None
    extra_fixed_ranks: tuple[int, ...] | None = None
    if rank_mode in ("energy_tol", "mixed"):
        energy_tolerances = validate_energy_tolerances(args.energy_tol)
        if rank_mode == "mixed":
            extra_fixed_ranks = tuple(args.extra_r_fixed)
    elif rank_mode == "r_fixed":
        fixed_ranks = tuple(args.r_fixed)
    else:
        fixed_ranks_by_field = parse_r_fixed_by_field(
            args.r_fixed_by_field, fields
        )

    selected_paths = _select_case_directories(args)
    test_uses_train = args.test_mode == "train"
    if not test_uses_train:
        overlapping_paths = sorted(
            set(selected_paths["train"]).intersection(selected_paths["test"])
        )
        if overlapping_paths:
            raise ValueError(
                "train/test resolved case path overlap: "
                f"{overlapping_paths[0]} appears in train and test"
            )

    provenance = _StreamingCaseProvenance()
    records_by_role: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "test": [],
    }
    accumulators: dict[FieldName, _CenteredCovarianceAccumulator] | None = None
    for path in selected_paths["train"]:
        case = load_fom_case(path)
        records_by_role["train"].append(provenance.add(case, "train"))
        if accumulators is None:
            feature_count = case.layout.subdomains.N_local
            if extra_fixed_ranks is not None:
                extra_fixed_ranks = validate_requested_ranks(
                    extra_fixed_ranks, feature_count
                )
            accumulators = {
                field: _CenteredCovarianceAccumulator(feature_count)
                for field in fields
            }
        for field in fields:
            samples = collect_case_field_samples(case, field)
            accumulators[field].update(samples)
            del samples
        del case

    if accumulators is None or provenance.layout is None:
        raise RuntimeError("nonempty train selection produced no layout")
    authoritative_layout = provenance.layout

    training_by_field: dict[FieldName, dict[str, Any]] = {}
    evals_by_field: dict[FieldName, Float64Vector] = {}
    expected_train_count = sum(
        int(record["sample_count"]) for record in records_by_role["train"]
    )
    for field in fields:
        accumulator = accumulators.pop(field)
        statistics = accumulator.finalize()
        if statistics.sample_count != expected_train_count:
            raise RuntimeError(
                f"{field} accumulated {statistics.sample_count} train samples, "
                f"expected {expected_train_count} from case provenance"
            )
        evals, Phi_full = _eigendecompose_covariance(statistics.covariance)
        rank_requests = _resolve_rank_requests(
            field=field,
            rank_mode=rank_mode,
            evals=evals,
            N_local=authoritative_layout.subdomains.N_local,
            energy_tolerances=energy_tolerances,
            fixed_ranks=fixed_ranks,
            fixed_ranks_by_field=fixed_ranks_by_field,
            extra_fixed_ranks=extra_fixed_ranks,
        )
        requested_ranks = tuple(rank_requests)
        train_errors = _training_errors_from_spectrum(
            evals,
            sample_count=statistics.sample_count,
            reference_frobenius_norm=statistics.reference_frobenius_norm,
            ranks=requested_ranks,
        )
        maximum_rank = max(requested_ranks)
        training_by_field[field] = {
            "mean": statistics.mean,
            "evals": evals,
            "basis": np.array(
                Phi_full[:, :maximum_rank],
                dtype=np.float64,
                order="C",
                copy=True,
            ),
            "rank_requests": rank_requests,
            "train_errors": train_errors,
            "test_errors": None,
            "sample_count": statistics.sample_count,
            "test_sample_count": None,
        }
        evals_by_field[field] = evals
        del accumulator, statistics, Phi_full

    if accumulators:
        raise RuntimeError("unconsumed field covariance accumulators remain")

    if test_uses_train:
        if tuple(selected_paths["test"]) != tuple(selected_paths["train"]):
            raise RuntimeError("test train-reuse paths do not match train paths")
        records_by_role["test"] = list(records_by_role["train"])
        for field in fields:
            field_training = training_by_field[field]
            field_training["test_errors"] = dict(field_training["train_errors"])
            field_training["test_sample_count"] = field_training["sample_count"]
    else:
        evaluators = {
            field: _MultiRankFrobeniusAccumulator(
                training_by_field[field]["mean"],
                training_by_field[field]["basis"],
                tuple(training_by_field[field]["rank_requests"]),
            )
            for field in fields
        }
        for path in selected_paths["test"]:
            case = load_fom_case(path)
            records_by_role["test"].append(provenance.add(case, "test"))
            for field in fields:
                samples = collect_case_field_samples(case, field)
                evaluators[field].update(samples)
                del samples
            del case
        expected_test_count = sum(
            int(record["sample_count"])
            for record in records_by_role["test"]
        )
        for field in fields:
            evaluator = evaluators.pop(field)
            if evaluator.sample_count != expected_test_count:
                raise RuntimeError(
                    f"{field} accumulated {evaluator.sample_count} test samples, "
                    f"expected {expected_test_count} from case provenance"
                )
            training_by_field[field]["test_errors"] = evaluator.finalize()
            training_by_field[field]["test_sample_count"] = evaluator.sample_count
        if evaluators:
            raise RuntimeError("unconsumed field reconstruction evaluators remain")

    split_names = {
        "train": args.train_split,
        "test": args.train_split if test_uses_train else args.test_split,
    }
    results_root = Path(args.results_root).expanduser().resolve()
    dataset = build_dataset_metadata(
        results_root,
        args.dataset_identifier,
        authoritative_layout,
        split_names,
        records_by_role,
    )

    payloads: dict[ArtifactKey, dict[str, Any]] = {}
    artifact_order: list[ArtifactKey] = []
    field_summaries: dict[FieldName, dict[str, Any]] = {}
    for field in fields:
        field_training = training_by_field[field]
        sample_counts = {
            "train": int(field_training["sample_count"]),
            "test": int(field_training["test_sample_count"]),
        }
        expected_counts = {
            role: sum(
                int(record["sample_count"]) for record in records_by_role[role]
            )
            for role in ("train", "test")
        }
        if sample_counts != expected_counts:
            raise RuntimeError(
                f"{field} streamed sample counts {sample_counts} do not match "
                f"case provenance {expected_counts}"
            )

        mu = field_training["mean"]
        evals = field_training["evals"]
        basis = field_training["basis"]
        rank_requests = field_training["rank_requests"]
        train_errors = field_training["train_errors"]
        test_errors = field_training["test_errors"]
        if not isinstance(test_errors, Mapping):
            raise RuntimeError(f"{field} test errors were not finalized")
        artifact_summaries: list[dict[str, Any]] = []
        for rank, rank_request in rank_requests.items():
            Phi = np.array(
                basis[:, :rank],
                dtype=np.float64,
                order="C",
                copy=True,
            )
            evals_r = np.array(
                evals[:rank], dtype=np.float64, order="C", copy=True
            )
            train_error = float(train_errors[rank])
            test_error = float(test_errors[rank])
            captured_energy_value = captured_energy(evals, rank)
            key = (field, rank)
            payloads[key] = build_pod_artifact(
                field=field,
                layout=authoritative_layout,
                dataset=dataset,
                mu=mu,
                Phi=Phi,
                evals_r=evals_r,
                rank_request=rank_request,
                sample_counts=sample_counts,
                captured_energy_value=captured_energy_value,
                train_error=train_error,
                test_error=test_error,
            )
            artifact_order.append(key)
            artifact_summaries.append(
                {
                    "rank": rank,
                    "rank_request": dict(rank_request),
                    "captured_energy": captured_energy_value,
                    "reconstruction_error_metric": _RECONSTRUCTION_ERROR_METRIC,
                    "train_reconstruction_error": train_error,
                    "test_reconstruction_error": test_error,
                }
            )
        field_summaries[field] = {
            "training_sample_count": sample_counts["train"],
            "test_sample_count": sample_counts["test"],
            "artifacts": artifact_summaries,
        }

    subdomains = authoritative_layout.subdomains
    output_directory = (
        Path(args.model_root).expanduser().resolve()
        / f"nsub_{subdomains.nsub_x:02d}x{subdomains.nsub_y:02d}"
        / args.tag
    )
    artifact_paths, artifact_hashes = _publish_artifacts(
        output_directory,
        artifact_order,
        payloads,
        authoritative_layout,
    )
    for field in fields:
        for artifact_summary in field_summaries[field]["artifacts"]:
            rank = int(artifact_summary["rank"])
            key = (field, rank)
            artifact_summary["artifact_filename"] = artifact_paths[key].name
            artifact_summary["artifact_sha256"] = artifact_hashes[key]

    summary: dict[str, Any] = {
        "schema_version": _SUMMARY_SCHEMA,
        "dataset": dataset,
        "grid": authoritative_layout.grid.to_canonical_dict(),
        "decomposition": authoritative_layout.subdomains.to_canonical_dict(),
        "state_layout": authoritative_layout.state_layout.to_canonical_dict(),
        "local_shape": list(authoritative_layout.subdomains.local_shape),
        "requested_fields": list(fields),
        "test_mode": args.test_mode,
        "rank_mode": rank_mode,
        "reconstruction_error_metric": _RECONSTRUCTION_ERROR_METRIC,
        "fields": field_summaries,
    }
    if args.save_eval:
        write_json_atomic(output_directory / "eval_pod_latest.json", summary)
    if args.plot_cumsum:
        plot_name = f"cumsum_{'-'.join(fields)}.png"
        _plot_cumulative_energy(
            output_directory / plot_name,
            evals_by_field,
            args.plot_max_k,
        )
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train fieldwise shared POD bases using train-only covariance, "
            "explicit rank sweeps, and separate or train-reused test evaluation."
        )
    )
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--train_split", default="train")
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
    parser.add_argument("--test_case_start", type=int)
    parser.add_argument("--test_case_end", type=int)
    parser.add_argument("--test_case_ids", nargs="+", type=int)

    parser.add_argument("--fields", nargs="+", default=["u", "v"])
    rank_group = parser.add_mutually_exclusive_group(required=True)
    rank_group.add_argument("--energy_tol", nargs="+", type=float)
    rank_group.add_argument("--r_fixed", nargs="+", type=int)
    rank_group.add_argument("--r_fixed_by_field", nargs="+")
    parser.add_argument(
        "--extra_r_fixed",
        nargs="+",
        type=int,
        help=(
            "additional fixed ranks to evaluate alongside --energy_tol; "
            "overlapping ranks retain both selection criteria"
        ),
    )
    parser.add_argument("--dataset_identifier")

    parser.add_argument("--model_root", default="basis/models")
    parser.add_argument("--tag", default="pod")
    parser.add_argument(
        "--save_eval",
        action="store_true",
        help="replace eval_pod_latest.json with all ranks evaluated in this run",
    )
    parser.add_argument("--plot_cumsum", action="store_true")
    parser.add_argument("--plot_max_k", type=int, default=300)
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

    for field in summary["requested_fields"]:
        field_summary = summary["fields"][field]
        for artifact in field_summary["artifacts"]:
            print(
                f"POD {field}: {artifact['artifact_filename']} "
                f"rank={artifact['rank']} "
                f"train_error="
                f"{artifact['train_reconstruction_error']:.17g} "
                f"test_error={artifact['test_reconstruction_error']:.17g} "
                f"sha256={artifact['artifact_sha256']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

'''
Example: use train case 0 for both POD training and verification.

python basis/train/train_pod.py \
  --results_root datasets/burgers_small_v1 \
  --train_case_start 0 \
  --train_case_end 1 \
  --test_mode train \
  --fields u v \
  --energy_tol 0.99 0.999 0.9999 \
  --model_root basis/models_small_v1 \
  --tag pod_train0 \
  --save_eval \
  --plot_cumsum \
  --plot_max_k 40

python basis/train/train_pod.py \
  --results_root datasets/burgers_v2 \
  --fields u v \
  --energy_tol 0.99 0.995 0.999 0.9995 0.9999 \
  --extra_r_fixed 53 61 \
  --model_root basis/models_v2 \
  --tag pod \
  --save_eval \
  --plot_cumsum \
  --plot_max_k 120
'''
