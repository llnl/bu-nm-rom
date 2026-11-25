"""Local manifold implementations for the DD-ROM path."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import numbers
from typing import Any

from numba import njit
import numpy as np
import scipy.sparse as sp

from ..api import Float64Matrix, Float64Vector
from ..metadata import freeze_mapping


_POD_ORTHONORMAL_TOLERANCE = 1.0e-10
_MAX_POD_ORTHONORMAL_TOLERANCE = 1.0e-6
_SUPPORTED_ACTIVATIONS = ("silu", "sigmoid", "tanh")

DenseOrCSRMatrix = np.ndarray | sp.csr_matrix


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _real_dense_array(
    manifold_type: str,
    name: str,
    value: object,
    *,
    expected_ndim: int,
) -> np.ndarray:
    """Copy a real numeric array-like value into finite contiguous float64."""

    try:
        source = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{manifold_type} {name} expected a real numeric "
            f"{expected_ndim}D array, got {type(value).__name__}"
        ) from exc

    if source.ndim != expected_ndim:
        raise ValueError(
            f"{manifold_type} {name} expected {expected_ndim} dimensions, "
            f"got shape {source.shape} with {source.ndim} dimensions"
        )
    if source.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            f"{manifold_type} {name} expected a real numeric dtype, "
            f"got dtype {source.dtype} and shape {source.shape}"
        )

    array = np.array(source, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(array)):
        raise ValueError(
            f"{manifold_type} {name} expected finite values with shape "
            f"{array.shape}, got nonfinite values"
        )
    array.setflags(write=False)
    return array


def _orthonormal_tolerance(value: object) -> float:
    manifold_type = "AffinePODManifold"
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{manifold_type} orthonormal_tolerance expected a real scalar, "
            f"got {type(value).__name__}"
        )
    tolerance = float(value)
    if (
        not np.isfinite(tolerance)
        or tolerance <= 0.0
        or tolerance > _MAX_POD_ORTHONORMAL_TOLERANCE
    ):
        raise ValueError(
            f"{manifold_type} orthonormal_tolerance expected a finite value in "
            f"(0, {_MAX_POD_ORTHONORMAL_TOLERANCE}], got {tolerance}"
        )
    return tolerance


def _layer_sequence(
    name: str,
    value: object,
) -> tuple[object, ...]:
    manifold_type = "NonlinearDecoderManifold"
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"{manifold_type} {name} expected a sequence of layers, "
            f"got {type(value).__name__}"
        )
    try:
        layers = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise TypeError(
            f"{manifold_type} {name} expected a sequence of layers, "
            f"got {type(value).__name__}"
        ) from exc
    if not layers:
        raise ValueError(
            f"{manifold_type} {name} expected at least one layer, got 0 layers"
        )
    return layers


def _readonly_csr_copy(
    name: str,
    value: object,
    *,
    eliminate_zeros: bool,
) -> sp.csr_matrix:
    manifold_type = "NonlinearDecoderManifold"
    if not isinstance(value, sp.csr_matrix):
        shape = getattr(value, "shape", None)
        raise TypeError(
            f"{manifold_type} {name} expected a CSR matrix, got "
            f"{type(value).__name__} with shape {shape}"
        )
    if value.ndim != 2:
        raise ValueError(
            f"{manifold_type} {name} expected 2 dimensions, got shape "
            f"{value.shape} with {value.ndim} dimensions"
        )
    if value.dtype.kind not in ("i", "u", "f"):
        raise TypeError(
            f"{manifold_type} {name} expected a real numeric dtype, "
            f"got dtype {value.dtype} and shape {value.shape}"
        )
    if value.indices.dtype.kind not in ("i", "u"):
        raise TypeError(
            f"{manifold_type} {name} expected integer CSR column "
            f"indices, got dtype {value.indices.dtype}"
        )
    if value.indptr.dtype.kind not in ("i", "u"):
        raise TypeError(
            f"{manifold_type} {name} expected integer CSR row pointers, "
            f"got dtype {value.indptr.dtype}"
        )

    matrix = sp.csr_matrix(value, dtype=np.float64, copy=True)
    try:
        matrix.check_format(full_check=True)
    except ValueError as exc:
        raise ValueError(
            f"{manifold_type} {name} expected a valid CSR structure "
            f"with shape {matrix.shape}, got malformed indices or pointers"
        ) from exc
    matrix.sum_duplicates()
    if eliminate_zeros:
        matrix.eliminate_zeros()
    matrix.sort_indices()
    if not np.all(np.isfinite(matrix.data)):
        raise ValueError(
            f"{manifold_type} {name} expected finite values with shape "
            f"{matrix.shape}, got nonfinite values"
        )
    matrix.data = np.ascontiguousarray(matrix.data, dtype=np.float64)
    matrix.indices = np.ascontiguousarray(matrix.indices)
    matrix.indptr = np.ascontiguousarray(matrix.indptr)
    matrix.data.setflags(write=False)
    matrix.indices.setflags(write=False)
    matrix.indptr.setflags(write=False)
    return matrix


def _readonly_layer_weight(name: str, value: object) -> DenseOrCSRMatrix:
    manifold_type = "NonlinearDecoderManifold"
    if sp.issparse(value):
        if not isinstance(value, sp.csr_matrix):
            raise TypeError(
                f"{manifold_type} {name} expected a dense matrix or CSR "
                f"matrix, got {type(value).__name__} with shape {value.shape}"
            )
        return _readonly_csr_copy(name, value, eliminate_zeros=False)

    return _real_dense_array(
        manifold_type,
        name,
        value,
        expected_ndim=2,
    )


def _normalized_layers(
    network_name: str,
    weights_value: object,
    biases_value: object,
) -> tuple[tuple[DenseOrCSRMatrix, ...], tuple[Float64Vector, ...]]:
    manifold_type = "NonlinearDecoderManifold"
    weight_values = _layer_sequence(f"{network_name}_weights", weights_value)
    bias_values = _layer_sequence(f"{network_name}_biases", biases_value)
    if len(bias_values) != len(weight_values):
        raise ValueError(
            f"{manifold_type} {network_name}_biases expected {len(weight_values)} "
            f"layers, got {len(bias_values)} layers"
        )

    weights: list[DenseOrCSRMatrix] = []
    biases: list[Float64Vector] = []
    previous_output_size: int | None = None
    for layer_index, (weight_value, bias_value) in enumerate(
        zip(weight_values, bias_values, strict=True)
    ):
        weight_name = f"{network_name}_weights[{layer_index}]"
        weight = _readonly_layer_weight(weight_name, weight_value)
        output_size, input_size = weight.shape
        if output_size <= 0 or input_size <= 0:
            raise ValueError(
                f"{manifold_type} {weight_name} expected a nonempty shape "
                f"(output_size, input_size), got shape {weight.shape}"
            )
        if previous_output_size is not None and input_size != previous_output_size:
            raise ValueError(
                f"{manifold_type} {weight_name} expected input dimension "
                f"{previous_output_size}, got shape {weight.shape} with input "
                f"dimension {input_size}"
            )

        bias_name = f"{network_name}_biases[{layer_index}]"
        bias = _real_dense_array(
            manifold_type,
            bias_name,
            bias_value,
            expected_ndim=1,
        )
        if bias.shape != (output_size,):
            raise ValueError(
                f"{manifold_type} {bias_name} expected shape ({output_size},), "
                f"got shape {bias.shape}"
            )

        weights.append(weight)
        biases.append(bias)
        previous_output_size = output_size

    return tuple(weights), tuple(biases)


def _normalized_decoder_layers(
    weights_value: object,
    biases_value: object,
) -> tuple[
    tuple[np.ndarray, sp.csr_matrix],
    tuple[Float64Vector, Float64Vector],
]:
    manifold_type = "NonlinearDecoderManifold"
    weight_values = _layer_sequence("decoder_weights", weights_value)
    bias_values = _layer_sequence("decoder_biases", biases_value)
    if len(weight_values) != 2:
        raise ValueError(
            f"{manifold_type} decoder_weights expected exactly 2 affine "
            f"layers, got {len(weight_values)} layers"
        )
    if len(bias_values) != 2:
        raise ValueError(
            f"{manifold_type} decoder_biases expected exactly 2 affine "
            f"layers, got {len(bias_values)} layers"
        )

    hidden_weight_value = weight_values[0]
    if sp.issparse(hidden_weight_value):
        raise TypeError(
            f"{manifold_type} decoder_weights[0] expected a dense matrix, "
            f"got {type(hidden_weight_value).__name__} with shape "
            f"{hidden_weight_value.shape}"
        )
    hidden_weight = _real_dense_array(
        manifold_type,
        "decoder_weights[0]",
        hidden_weight_value,
        expected_ndim=2,
    )
    hidden_size, latent_size = hidden_weight.shape
    if hidden_size <= 0 or latent_size <= 0:
        raise ValueError(
            f"{manifold_type} decoder_weights[0] expected a nonempty shape "
            f"(hidden_size, latent_size), got shape {hidden_weight.shape}"
        )
    hidden_bias = _real_dense_array(
        manifold_type,
        "decoder_biases[0]",
        bias_values[0],
        expected_ndim=1,
    )
    if hidden_bias.shape != (hidden_size,):
        raise ValueError(
            f"{manifold_type} decoder_biases[0] expected shape "
            f"({hidden_size},), got shape {hidden_bias.shape}"
        )

    output_weight_value = weight_values[1]
    if sp.issparse(output_weight_value):
        if not isinstance(output_weight_value, sp.csr_matrix):
            raise TypeError(
                f"{manifold_type} decoder_weights[1] expected a dense matrix "
                f"or CSR matrix, got {type(output_weight_value).__name__} "
                f"with shape {output_weight_value.shape}"
            )
        output_weight = _readonly_csr_copy(
            "decoder_weights[1]",
            output_weight_value,
            eliminate_zeros=True,
        )
    else:
        dense_output_weight = _real_dense_array(
            manifold_type,
            "decoder_weights[1]",
            output_weight_value,
            expected_ndim=2,
        )
        output_weight = _readonly_csr_copy(
            "decoder_weights[1]",
            sp.csr_matrix(dense_output_weight),
            eliminate_zeros=True,
        )
    output_size, output_hidden_size = output_weight.shape
    if output_size <= 0 or output_hidden_size <= 0:
        raise ValueError(
            f"{manifold_type} decoder_weights[1] expected a nonempty shape "
            f"(input_size, hidden_size), got shape {output_weight.shape}"
        )
    if output_hidden_size != hidden_size:
        raise ValueError(
            f"{manifold_type} decoder_weights[1] expected input dimension "
            f"{hidden_size}, got shape {output_weight.shape} with input "
            f"dimension {output_hidden_size}"
        )
    output_bias = _real_dense_array(
        manifold_type,
        "decoder_biases[1]",
        bias_values[1],
        expected_ndim=1,
    )
    if output_bias.shape != (output_size,):
        raise ValueError(
            f"{manifold_type} decoder_biases[1] expected shape "
            f"({output_size},), got shape {output_bias.shape}"
        )

    return (hidden_weight, output_weight), (hidden_bias, output_bias)


def _canonical_activation(value: object) -> str:
    manifold_type = "NonlinearDecoderManifold"
    if not isinstance(value, str):
        raise TypeError(
            f"{manifold_type} activation expected one of "
            f"{_SUPPORTED_ACTIVATIONS}, got {type(value).__name__}"
        )
    activation = value.strip().lower()
    if activation not in _SUPPORTED_ACTIVATIONS:
        raise ValueError(
            f"{manifold_type} activation expected one of "
            f"{_SUPPORTED_ACTIVATIONS}, got {activation!r}"
        )
    return activation


def _sigmoid(value: np.ndarray) -> np.ndarray:
    """Evaluate sigmoid without overflow for large negative arguments."""

    result = np.empty_like(value, dtype=np.float64)
    nonnegative = value >= 0.0
    result[nonnegative] = 1.0 / (1.0 + np.exp(-value[nonnegative]))
    negative_exponential = np.exp(value[~nonnegative])
    result[~nonnegative] = negative_exponential / (1.0 + negative_exponential)
    return result


def _activation(value: np.ndarray, activation: str) -> np.ndarray:
    if activation == "silu":
        return value * _sigmoid(value)
    if activation == "sigmoid":
        return _sigmoid(value)
    if activation == "tanh":
        return np.tanh(value)
    raise AssertionError(f"unvalidated activation {activation!r}")


@njit(cache=False, fastmath=False, parallel=False)
def _silu_activation_into(hidden: Float64Vector) -> None:
    """Replace preactivations by SiLU values."""

    for hidden_index in range(hidden.size):
        preactivation = hidden[hidden_index]
        if preactivation >= 0.0:
            sigmoid = 1.0 / (1.0 + np.exp(-preactivation))
        else:
            exponential = np.exp(preactivation)
            sigmoid = exponential / (1.0 + exponential)
        hidden[hidden_index] = preactivation * sigmoid


@njit(cache=False, fastmath=False, parallel=False)
def _sigmoid_activation_into(hidden: Float64Vector) -> None:
    """Replace preactivations by sigmoid values."""

    for hidden_index in range(hidden.size):
        preactivation = hidden[hidden_index]
        if preactivation >= 0.0:
            activated = 1.0 / (1.0 + np.exp(-preactivation))
        else:
            exponential = np.exp(preactivation)
            activated = exponential / (1.0 + exponential)
        hidden[hidden_index] = activated


@njit(cache=False, fastmath=False, parallel=False)
def _tanh_activation_into(hidden: Float64Vector) -> None:
    """Replace preactivations by tanh values."""

    for hidden_index in range(hidden.size):
        hidden[hidden_index] = np.tanh(hidden[hidden_index])


@njit(cache=False, fastmath=False, parallel=False)
def _silu_activation_and_derivative_into(
    hidden: Float64Vector,
    derivative_out: Float64Vector,
) -> None:
    """Replace preactivations by SiLU and write its derivative."""

    for hidden_index in range(hidden.size):
        preactivation = hidden[hidden_index]
        if preactivation >= 0.0:
            sigmoid = 1.0 / (1.0 + np.exp(-preactivation))
        else:
            exponential = np.exp(preactivation)
            sigmoid = exponential / (1.0 + exponential)
        activated = preactivation * sigmoid
        hidden[hidden_index] = activated
        derivative_out[hidden_index] = (
            sigmoid + activated * (1.0 - sigmoid)
        )


@njit(cache=False, fastmath=False, parallel=False)
def _sigmoid_activation_and_derivative_into(
    hidden: Float64Vector,
    derivative_out: Float64Vector,
) -> None:
    """Replace preactivations by sigmoid and write its derivative."""

    for hidden_index in range(hidden.size):
        preactivation = hidden[hidden_index]
        if preactivation >= 0.0:
            activated = 1.0 / (1.0 + np.exp(-preactivation))
        else:
            exponential = np.exp(preactivation)
            activated = exponential / (1.0 + exponential)
        hidden[hidden_index] = activated
        derivative_out[hidden_index] = activated * (1.0 - activated)


@njit(cache=False, fastmath=False, parallel=False)
def _tanh_activation_and_derivative_into(
    hidden: Float64Vector,
    derivative_out: Float64Vector,
) -> None:
    """Replace preactivations by tanh and write its derivative."""

    for hidden_index in range(hidden.size):
        activated = np.tanh(hidden[hidden_index])
        hidden[hidden_index] = activated
        derivative_out[hidden_index] = 1.0 - activated * activated


@njit(cache=False, fastmath=False, parallel=False)
def _silu_activation_and_derivative_batch_into(
    hidden: Float64Matrix,
    derivative_out: Float64Matrix,
    active_source_count: int,
) -> None:
    """Activate the leading source columns and write SiLU derivatives."""

    for hidden_index in range(hidden.shape[0]):
        for source_index in range(active_source_count):
            preactivation = hidden[hidden_index, source_index]
            if preactivation >= 0.0:
                sigmoid = 1.0 / (1.0 + np.exp(-preactivation))
            else:
                exponential = np.exp(preactivation)
                sigmoid = exponential / (1.0 + exponential)
            activated = preactivation * sigmoid
            hidden[hidden_index, source_index] = activated
            derivative_out[hidden_index, source_index] = (
                sigmoid + activated * (1.0 - sigmoid)
            )


@njit(cache=False, fastmath=False, parallel=False)
def _sigmoid_activation_and_derivative_batch_into(
    hidden: Float64Matrix,
    derivative_out: Float64Matrix,
    active_source_count: int,
) -> None:
    """Activate the leading source columns and write sigmoid derivatives."""

    for hidden_index in range(hidden.shape[0]):
        for source_index in range(active_source_count):
            preactivation = hidden[hidden_index, source_index]
            if preactivation >= 0.0:
                activated = 1.0 / (1.0 + np.exp(-preactivation))
            else:
                exponential = np.exp(preactivation)
                activated = exponential / (1.0 + exponential)
            hidden[hidden_index, source_index] = activated
            derivative_out[hidden_index, source_index] = (
                activated * (1.0 - activated)
            )


@njit(cache=False, fastmath=False, parallel=False)
def _tanh_activation_and_derivative_batch_into(
    hidden: Float64Matrix,
    derivative_out: Float64Matrix,
    active_source_count: int,
) -> None:
    """Activate the leading source columns and write tanh derivatives."""

    for hidden_index in range(hidden.shape[0]):
        for source_index in range(active_source_count):
            activated = np.tanh(hidden[hidden_index, source_index])
            hidden[hidden_index, source_index] = activated
            derivative_out[hidden_index, source_index] = (
                1.0 - activated * activated
            )


@njit(cache=False, fastmath=False, parallel=False)
def _csr_decoder_into(
    output_indptr: np.ndarray,
    output_indices: np.ndarray,
    output_data: Float64Vector,
    output_bias: Float64Vector,
    hidden: Float64Vector,
    decoded_out: Float64Vector,
) -> None:
    """Write a CSR affine decoder without dispatching to SciPy."""

    for output_index in range(output_bias.size):
        row_start = output_indptr[output_index]
        row_stop = output_indptr[output_index + 1]
        if row_start == row_stop:
            decoded_out[output_index] = output_bias[output_index]
            continue

        first_edge = row_start
        hidden_index = output_indices[first_edge]
        decoded_accumulator = (
            output_data[first_edge] * hidden[hidden_index]
        )
        for edge_index in range(row_start + 1, row_stop):
            hidden_index = output_indices[edge_index]
            decoded_accumulator += (
                output_data[edge_index] * hidden[hidden_index]
            )
        decoded_out[output_index] = (
            decoded_accumulator + output_bias[output_index]
        )


@njit(cache=False, fastmath=False, parallel=False)
def _fused_csr_decoder_jacobian_into(
    hidden_weight: Float64Matrix,
    output_indptr: np.ndarray,
    output_indices: np.ndarray,
    output_data: Float64Vector,
    output_bias: Float64Vector,
    hidden: Float64Vector,
    derivative: Float64Vector,
    decoded_out: Float64Vector,
    jacobian_out: Float64Matrix,
) -> None:
    """Write decoder output and Jacobian in one CSR row traversal."""

    latent_size = hidden_weight.shape[1]
    for output_index in range(output_bias.size):
        row_start = output_indptr[output_index]
        row_stop = output_indptr[output_index + 1]
        if row_start == row_stop:
            decoded_out[output_index] = output_bias[output_index]
            for latent_index in range(latent_size):
                jacobian_out[output_index, latent_index] = 0.0
            continue

        first_edge = row_start
        hidden_index = output_indices[first_edge]
        weight_value = output_data[first_edge]
        decoded_accumulator = weight_value * hidden[hidden_index]
        jacobian_scale = weight_value * derivative[hidden_index]
        for latent_index in range(latent_size):
            jacobian_out[output_index, latent_index] = (
                jacobian_scale
                * hidden_weight[hidden_index, latent_index]
            )

        for edge_index in range(row_start + 1, row_stop):
            hidden_index = output_indices[edge_index]
            weight_value = output_data[edge_index]
            decoded_accumulator += weight_value * hidden[hidden_index]
            jacobian_scale = weight_value * derivative[hidden_index]
            for latent_index in range(latent_size):
                jacobian_out[output_index, latent_index] += (
                    jacobian_scale
                    * hidden_weight[hidden_index, latent_index]
                )

        decoded_out[output_index] = (
            decoded_accumulator + output_bias[output_index]
        )


@njit(cache=False, fastmath=False, parallel=False)
def _fused_csr_decoder_jacobian_batch_into(
    hidden_weight: Float64Matrix,
    output_indptr: np.ndarray,
    output_indices: np.ndarray,
    output_data: Float64Vector,
    output_bias: Float64Vector,
    hidden: Float64Matrix,
    derivative: Float64Matrix,
    decoded_out: Float64Matrix,
    jacobian_out: np.ndarray,
    decoded_row_work: Float64Vector,
    jacobian_row_work: Float64Matrix,
) -> None:
    """Write a source batch's decoder outputs and full Jacobians."""

    active_source_count = decoded_out.shape[0]
    latent_size = hidden_weight.shape[1]
    for output_index in range(output_bias.size):
        row_start = output_indptr[output_index]
        row_stop = output_indptr[output_index + 1]
        if row_start == row_stop:
            for source_index in range(active_source_count):
                decoded_out[source_index, output_index] = output_bias[
                    output_index
                ]
                for latent_index in range(latent_size):
                    jacobian_out[
                        source_index,
                        output_index,
                        latent_index,
                    ] = 0.0
            continue

        first_edge = row_start
        hidden_index = output_indices[first_edge]
        weight_value = output_data[first_edge]
        for source_index in range(active_source_count):
            decoded_row_work[source_index] = (
                weight_value * hidden[hidden_index, source_index]
            )
            jacobian_scale = (
                weight_value * derivative[hidden_index, source_index]
            )
            for latent_index in range(latent_size):
                jacobian_row_work[source_index, latent_index] = (
                    jacobian_scale
                    * hidden_weight[hidden_index, latent_index]
                )

        for edge_index in range(row_start + 1, row_stop):
            hidden_index = output_indices[edge_index]
            weight_value = output_data[edge_index]
            for source_index in range(active_source_count):
                decoded_row_work[source_index] += (
                    weight_value * hidden[hidden_index, source_index]
                )
                jacobian_scale = (
                    weight_value * derivative[hidden_index, source_index]
                )
                for latent_index in range(latent_size):
                    jacobian_row_work[source_index, latent_index] += (
                        jacobian_scale
                        * hidden_weight[hidden_index, latent_index]
                    )

        for source_index in range(active_source_count):
            decoded_out[source_index, output_index] = (
                decoded_row_work[source_index] + output_bias[output_index]
            )
            for latent_index in range(latent_size):
                jacobian_out[
                    source_index,
                    output_index,
                    latent_index,
                ] = jacobian_row_work[source_index, latent_index]


def _network_forward(
    value: Float64Vector,
    weights: Sequence[DenseOrCSRMatrix],
    biases: Sequence[Float64Vector],
    activation: str,
) -> np.ndarray:
    hidden = value
    final_layer = len(weights) - 1
    with np.errstate(over="ignore", invalid="ignore"):
        for layer_index, (weight, bias) in enumerate(
            zip(weights, biases, strict=True)
        ):
            preactivation = weight @ hidden + bias
            if layer_index == final_layer:
                hidden = preactivation
            else:
                hidden = _activation(preactivation, activation)
    return hidden


@dataclass(frozen=True)
class IdentityManifold:
    """Exact identity encoder/decoder with a sparse identity tangent."""

    input_size: int
    latent_size: int = field(init=False)
    _decoder_jacobian: sp.csr_matrix = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        input_size = _positive_int("input_size", self.input_size)
        decoder_jacobian = sp.identity(
            input_size,
            dtype=np.float64,
            format="csr",
        )
        decoder_jacobian.data.setflags(write=False)
        decoder_jacobian.indices.setflags(write=False)
        decoder_jacobian.indptr.setflags(write=False)
        object.__setattr__(self, "input_size", input_size)
        object.__setattr__(self, "latent_size", input_size)
        object.__setattr__(self, "_decoder_jacobian", decoder_jacobian)

    def encode(self, x: Float64Vector) -> Float64Vector:
        """Return a trusted identity encoding without copying ``x``."""

        return x

    def decode(self, z: Float64Vector) -> Float64Vector:
        """Return a trusted identity decoding without copying ``z``."""

        return z

    def decode_and_jacobian(
        self,
        z: Float64Vector,
    ) -> tuple[Float64Vector, sp.csr_matrix]:
        """Decode the full local state and return its CSR identity Jacobian."""

        return z, self._decoder_jacobian

    def to_canonical_dict(self) -> dict[str, object]:
        """Return the exact semantic description of the identity mapping."""

        return {
            "kind": "identity",
            "input_size": self.input_size,
            "latent_size": self.latent_size,
            "encoder": "identity",
            "decoder": "identity",
            "decoder_jacobian": "identity",
        }


@dataclass(frozen=True)
class AffinePODManifold:
    """Affine orthonormal POD encoder and decoder."""

    mu: Float64Vector
    Phi: Float64Matrix
    orthonormal_tolerance: float = field(
        default=_POD_ORTHONORMAL_TOLERANCE,
        kw_only=True,
    )
    input_size: int = field(init=False)
    latent_size: int = field(init=False)

    def __post_init__(self) -> None:
        manifold_type = type(self).__name__
        mu = _real_dense_array(
            manifold_type,
            "mu",
            self.mu,
            expected_ndim=1,
        )
        if mu.size <= 0:
            raise ValueError(
                f"{manifold_type} mu expected shape (N,) with N > 0, "
                f"got shape {mu.shape}"
            )

        basis = _real_dense_array(
            manifold_type,
            "Phi",
            self.Phi,
            expected_ndim=2,
        )
        if basis.shape[0] != mu.size:
            raise ValueError(
                f"{manifold_type} Phi expected shape ({mu.size}, r), "
                f"got shape {basis.shape}"
            )
        if basis.shape[1] <= 0:
            raise ValueError(
                f"{manifold_type} Phi expected shape ({mu.size}, r) with "
                f"r >= 1, got shape {basis.shape}"
            )

        tolerance = _orthonormal_tolerance(self.orthonormal_tolerance)
        latent_size = basis.shape[1]
        gram = basis.T @ basis
        identity = np.identity(latent_size, dtype=np.float64)
        if not np.allclose(gram, identity, rtol=0.0, atol=tolerance):
            maximum_error = float(np.max(np.abs(gram - identity)))
            raise ValueError(
                f"{manifold_type} Phi expected orthonormal columns with Gram "
                f"shape ({latent_size}, {latent_size}) within absolute "
                f"tolerance {tolerance}, got maximum error {maximum_error} "
                f"from Phi shape {basis.shape}"
            )

        object.__setattr__(self, "mu", mu)
        object.__setattr__(self, "Phi", basis)
        object.__setattr__(self, "orthonormal_tolerance", tolerance)
        object.__setattr__(self, "input_size", mu.size)
        object.__setattr__(self, "latent_size", latent_size)

    def encode(self, x: Float64Vector) -> Float64Vector:
        """Project a local physical state onto the POD coordinates."""

        return self.Phi.T @ (x - self.mu)

    def decode(self, z: Float64Vector) -> Float64Vector:
        """Map POD coordinates to a local physical state."""

        return self.mu + self.Phi @ z

    def decode_and_jacobian(
        self,
        z: Float64Vector,
    ) -> tuple[Float64Vector, Float64Matrix]:
        """Decode the full local state and return the full POD basis."""

        decoded = self.mu + self.Phi @ z
        return decoded, self.Phi


@dataclass(frozen=True)
class NonlinearDecoderManifold:
    """NumPy encoder and one-hidden-layer CSR decoder."""

    encoder_weights: Sequence[DenseOrCSRMatrix]
    encoder_biases: Sequence[Float64Vector]
    decoder_weights: Sequence[DenseOrCSRMatrix]
    decoder_biases: Sequence[Float64Vector]
    activation: str
    metadata: Mapping[str, Any] | None = None
    input_size: int = field(init=False)
    latent_size: int = field(init=False)
    hidden_size: int = field(init=False)
    decoder_hidden_weight: Float64Matrix = field(
        init=False,
        repr=False,
        compare=False,
    )
    decoder_hidden_bias: Float64Vector = field(
        init=False,
        repr=False,
        compare=False,
    )
    decoder_output_weight: sp.csr_matrix = field(
        init=False,
        repr=False,
        compare=False,
    )
    decoder_output_bias: Float64Vector = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        manifold_type = type(self).__name__
        activation = _canonical_activation(self.activation)
        encoder_weights, encoder_biases = _normalized_layers(
            "encoder",
            self.encoder_weights,
            self.encoder_biases,
        )
        decoder_weights, decoder_biases = _normalized_decoder_layers(
            self.decoder_weights,
            self.decoder_biases,
        )

        decoder_hidden_weight, decoder_output_weight = decoder_weights
        decoder_hidden_bias, decoder_output_bias = decoder_biases
        input_size = encoder_weights[0].shape[1]
        latent_size = encoder_weights[-1].shape[0]
        hidden_size = decoder_hidden_weight.shape[0]
        decoder_latent_size = decoder_hidden_weight.shape[1]
        decoder_output_size = decoder_output_weight.shape[0]
        if decoder_latent_size != latent_size:
            raise ValueError(
                f"{manifold_type} decoder input dimension expected encoder "
                f"latent dimension {latent_size}, got {decoder_latent_size} "
                f"from decoder weight shape {decoder_weights[0].shape}"
            )
        if decoder_output_size != input_size:
            raise ValueError(
                f"{manifold_type} decoder output dimension expected encoder "
                f"input dimension {input_size}, got {decoder_output_size} "
                f"from decoder weight shape {decoder_weights[-1].shape}"
            )
        if self.metadata is not None and not isinstance(self.metadata, Mapping):
            raise TypeError(
                f"{manifold_type} metadata expected a mapping or None, "
                f"got {type(self.metadata).__name__}"
            )
        metadata = freeze_mapping(self.metadata)

        object.__setattr__(self, "encoder_weights", encoder_weights)
        object.__setattr__(self, "encoder_biases", encoder_biases)
        object.__setattr__(self, "decoder_weights", decoder_weights)
        object.__setattr__(self, "decoder_biases", decoder_biases)
        object.__setattr__(self, "activation", activation)
        object.__setattr__(self, "metadata", metadata)
        object.__setattr__(self, "input_size", input_size)
        object.__setattr__(self, "latent_size", latent_size)
        object.__setattr__(self, "hidden_size", hidden_size)
        object.__setattr__(
            self,
            "decoder_hidden_weight",
            decoder_hidden_weight,
        )
        object.__setattr__(
            self,
            "decoder_hidden_bias",
            decoder_hidden_bias,
        )
        object.__setattr__(
            self,
            "decoder_output_weight",
            decoder_output_weight,
        )
        object.__setattr__(
            self,
            "decoder_output_bias",
            decoder_output_bias,
        )

    def encode(self, x: Float64Vector) -> Float64Vector:
        """Evaluate the single-vector encoder."""

        return _network_forward(
            x,
            self.encoder_weights,
            self.encoder_biases,
            self.activation,
        )

    def decode(self, z: Float64Vector) -> Float64Vector:
        """Evaluate the one-hidden-layer decoder."""

        with np.errstate(over="ignore", invalid="ignore"):
            hidden = np.empty(self.hidden_size, dtype=np.float64)
            np.matmul(
                self.decoder_hidden_weight,
                z,
                out=hidden,
            )
            np.add(
                hidden,
                self.decoder_hidden_bias,
                out=hidden,
            )
            if self.activation == "silu":
                _silu_activation_into(hidden)
            elif self.activation == "sigmoid":
                _sigmoid_activation_into(hidden)
            elif self.activation == "tanh":
                _tanh_activation_into(hidden)
            else:
                raise AssertionError(
                    f"unvalidated activation {self.activation!r}"
                )

            decoded = np.empty(self.input_size, dtype=np.float64)
            output_weight = self.decoder_output_weight
            _csr_decoder_into(
                output_weight.indptr,
                output_weight.indices,
                output_weight.data,
                self.decoder_output_bias,
                hidden,
                decoded,
            )
        return decoded

    def decode_and_jacobian_into(
        self,
        z: Float64Vector,
        decoded_out: Float64Vector,
        jacobian_out: Float64Matrix,
        hidden_work: Float64Vector,
        derivative_work: Float64Vector,
    ) -> None:
        """Write the decoder output and full Jacobian into caller buffers."""

        with np.errstate(over="ignore", invalid="ignore"):
            np.matmul(
                self.decoder_hidden_weight,
                z,
                out=hidden_work,
            )
            np.add(
                hidden_work,
                self.decoder_hidden_bias,
                out=hidden_work,
            )
            if self.activation == "silu":
                _silu_activation_and_derivative_into(
                    hidden_work,
                    derivative_work,
                )
            elif self.activation == "sigmoid":
                _sigmoid_activation_and_derivative_into(
                    hidden_work,
                    derivative_work,
                )
            elif self.activation == "tanh":
                _tanh_activation_and_derivative_into(
                    hidden_work,
                    derivative_work,
                )
            else:
                raise AssertionError(
                    f"unvalidated activation {self.activation!r}"
                )

            output_weight = self.decoder_output_weight
            _fused_csr_decoder_jacobian_into(
                self.decoder_hidden_weight,
                output_weight.indptr,
                output_weight.indices,
                output_weight.data,
                self.decoder_output_bias,
                hidden_work,
                derivative_work,
                decoded_out,
                jacobian_out,
            )

    def decode_and_jacobian_batch_into(
        self,
        latent_batch: Float64Matrix,
        decoded_out: Float64Matrix,
        jacobian_out: np.ndarray,
        hidden_work: Float64Matrix,
        derivative_work: Float64Matrix,
        decoded_row_work: Float64Vector,
        jacobian_row_work: Float64Matrix,
    ) -> None:
        """Write one source batch's decoder outputs and full Jacobians."""

        if latent_batch.dtype != np.float64 or latent_batch.ndim != 2:
            raise TypeError("latent_batch must be a two-dimensional float64 array")
        if not latent_batch.flags.c_contiguous:
            raise ValueError("latent_batch must be C-contiguous")
        batch_capacity = latent_batch.shape[1]
        if latent_batch.shape[0] != self.latent_size or batch_capacity <= 0:
            raise ValueError(
                "latent_batch must have shape "
                f"({self.latent_size}, batch_capacity) with positive capacity"
            )

        if decoded_out.dtype != np.float64 or decoded_out.ndim != 2:
            raise TypeError("decoded_out must be a two-dimensional float64 array")
        if not decoded_out.flags.c_contiguous or not decoded_out.flags.writeable:
            raise ValueError("decoded_out must be writable and C-contiguous")
        active_source_count = decoded_out.shape[0]
        if (
            active_source_count <= 0
            or active_source_count > batch_capacity
            or decoded_out.shape[1] != self.input_size
        ):
            raise ValueError(
                "decoded_out must have shape "
                f"(active_source_count, {self.input_size}) with "
                "1 <= active_source_count <= batch_capacity"
            )

        if jacobian_out.dtype != np.float64 or jacobian_out.ndim != 3:
            raise TypeError("jacobian_out must be a three-dimensional float64 array")
        if not jacobian_out.flags.c_contiguous or not jacobian_out.flags.writeable:
            raise ValueError("jacobian_out must be writable and C-contiguous")
        expected_jacobian_shape = (
            active_source_count,
            self.input_size,
            self.latent_size,
        )
        if jacobian_out.shape != expected_jacobian_shape:
            raise ValueError(
                "jacobian_out must have shape "
                f"{expected_jacobian_shape}, got {jacobian_out.shape}"
            )

        expected_hidden_shape = (self.hidden_size, batch_capacity)
        if hidden_work.dtype != np.float64 or hidden_work.ndim != 2:
            raise TypeError("hidden_work must be a two-dimensional float64 array")
        if hidden_work.shape != expected_hidden_shape:
            raise ValueError(
                f"hidden_work must have shape {expected_hidden_shape}, "
                f"got {hidden_work.shape}"
            )
        if not hidden_work.flags.c_contiguous or not hidden_work.flags.writeable:
            raise ValueError("hidden_work must be writable and C-contiguous")

        if derivative_work.dtype != np.float64 or derivative_work.ndim != 2:
            raise TypeError(
                "derivative_work must be a two-dimensional float64 array"
            )
        if derivative_work.shape != expected_hidden_shape:
            raise ValueError(
                f"derivative_work must have shape {expected_hidden_shape}, "
                f"got {derivative_work.shape}"
            )
        if (
            not derivative_work.flags.c_contiguous
            or not derivative_work.flags.writeable
        ):
            raise ValueError("derivative_work must be writable and C-contiguous")

        if decoded_row_work.dtype != np.float64 or decoded_row_work.ndim != 1:
            raise TypeError("decoded_row_work must be a one-dimensional float64 array")
        if decoded_row_work.shape[0] < active_source_count:
            raise ValueError(
                "decoded_row_work must have at least active_source_count entries"
            )
        if (
            not decoded_row_work.flags.c_contiguous
            or not decoded_row_work.flags.writeable
        ):
            raise ValueError(
                "decoded_row_work must be writable and C-contiguous"
            )

        if jacobian_row_work.dtype != np.float64 or jacobian_row_work.ndim != 2:
            raise TypeError(
                "jacobian_row_work must be a two-dimensional float64 array"
            )
        if (
            jacobian_row_work.shape[0] < active_source_count
            or jacobian_row_work.shape[1] != self.latent_size
        ):
            raise ValueError(
                "jacobian_row_work must have shape "
                f"(capacity, {self.latent_size}) with capacity at least "
                "active_source_count"
            )
        if (
            not jacobian_row_work.flags.c_contiguous
            or not jacobian_row_work.flags.writeable
        ):
            raise ValueError(
                "jacobian_row_work must be writable and C-contiguous"
            )

        with np.errstate(over="ignore", invalid="ignore"):
            np.matmul(
                self.decoder_hidden_weight,
                latent_batch,
                out=hidden_work,
            )
            np.add(
                hidden_work,
                self.decoder_hidden_bias[:, None],
                out=hidden_work,
            )
            if self.activation == "silu":
                _silu_activation_and_derivative_batch_into(
                    hidden_work,
                    derivative_work,
                    active_source_count,
                )
            elif self.activation == "sigmoid":
                _sigmoid_activation_and_derivative_batch_into(
                    hidden_work,
                    derivative_work,
                    active_source_count,
                )
            elif self.activation == "tanh":
                _tanh_activation_and_derivative_batch_into(
                    hidden_work,
                    derivative_work,
                    active_source_count,
                )
            else:
                raise AssertionError(
                    f"unvalidated activation {self.activation!r}"
                )

            output_weight = self.decoder_output_weight
            _fused_csr_decoder_jacobian_batch_into(
                self.decoder_hidden_weight,
                output_weight.indptr,
                output_weight.indices,
                output_weight.data,
                self.decoder_output_bias,
                hidden_work,
                derivative_work,
                decoded_out,
                jacobian_out,
                decoded_row_work,
                jacobian_row_work,
            )
