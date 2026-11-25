"""Static global CSR assembly for the direct-index Burgers FOM.

Setup maps the four fixed cross-Jacobian templates to canonical global CSR
data slots.  Runtime assembly only signs the fixed data, reduces candidates
through the precomputed slot map, and attaches the result to the static CSR
structure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import numbers

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from ..boundary import DirectGlobalCrossPlan
from ..indexing import Int64Vector, StateLayout
from ..metadata import sha256_array, stable_json_hash
from ..operators.burgers_cross import (
    CrossJacobianStructure,
    FixedCSRPattern,
)

Float64Vector = npt.NDArray[np.float64]


class FOMJacobianBlockKind(str, Enum):
    """Fixed global FOM block order used by the static assembly plan."""

    UU = "uu"
    UV = "uv"
    VU = "vu"
    VV = "vv"


_BLOCK_ORDER: tuple[
    FOMJacobianBlockKind,
    FOMJacobianBlockKind,
    FOMJacobianBlockKind,
    FOMJacobianBlockKind,
] = (
    FOMJacobianBlockKind.UU,
    FOMJacobianBlockKind.UV,
    FOMJacobianBlockKind.VU,
    FOMJacobianBlockKind.VV,
)

_BLOCK_WIDTHS: tuple[int, int, int, int] = (5, 3, 3, 5)


def _nonnegative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _positive_int(name: str, value: int) -> int:
    result = _nonnegative_int(name, value)
    if result == 0:
        raise ValueError(f"{name} must be positive")
    return result


def _guard_global_key_range(state_size: int) -> None:
    maximum_key = state_size**2 - 1
    if maximum_key > int(np.iinfo(np.int64).max):
        raise ValueError("global matrix shape is too large for int64 keys")


def _slice_bounds(name: str, value: slice) -> tuple[int, int]:
    if not isinstance(value, slice):
        raise TypeError(f"{name} must be a slice")
    if value.step not in (None, 1):
        raise ValueError(f"{name} must have unit step")
    start = _nonnegative_int(f"{name}.start", value.start)
    stop = _nonnegative_int(f"{name}.stop", value.stop)
    if stop < start:
        raise ValueError(f"{name} must have ordered bounds")
    return start, stop


def _sha256_string(name: str, value: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    if len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(
            f"{name} must be a lowercase SHA-256 hexadecimal string"
        )
    return value


def _readonly_int64_vector(
    name: str,
    value: npt.ArrayLike,
) -> Int64Vector:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, got dtype {raw.dtype}")
    if (
        raw.dtype.kind == "u"
        and raw.size
        and int(raw.max()) > int(np.iinfo(np.int64).max)
    ):
        raise ValueError(f"{name} contains values outside int64 range")
    result = np.array(raw, dtype=np.int64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _readonly_float64_vector(
    name: str,
    value: npt.ArrayLike,
) -> Float64Vector:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "fiu":
        raise TypeError(f"{name} must contain real numbers, got dtype {raw.dtype}")
    result = np.array(raw, dtype=np.float64, order="C", copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values")
    result.setflags(write=False)
    return result


def _runtime_float64_vector(
    name: str,
    value: npt.ArrayLike,
    *,
    size: int,
) -> Float64Vector:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if value.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {value.shape}")
    if value.dtype != np.float64:
        raise TypeError(f"{name} must have dtype float64")
    if not value.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} contains nonfinite values")
    return value


def _output_vector(
    out: np.ndarray | None,
    *,
    size: int,
) -> Float64Vector | None:
    if out is None:
        return None
    if not isinstance(out, np.ndarray):
        raise TypeError("out must be a NumPy array")
    if out.shape != (size,):
        raise ValueError(f"out must have shape ({size},), got {out.shape}")
    if out.dtype != np.float64:
        raise TypeError("out must have dtype float64")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if not out.flags.writeable:
        raise ValueError("out must be writeable")
    return out


def _ordered_duplicate_reduction_plan(
    candidate_slots: Int64Vector,
    *,
    nnz: int,
) -> tuple[
    Int64Vector,
    Int64Vector,
    Int64Vector,
    Int64Vector,
    Int64Vector,
]:
    """Build a duplicate-sized plan for candidate-order sums."""

    counts = np.bincount(candidate_slots, minlength=nnz)
    if int(counts.max()) > max(_BLOCK_WIDTHS):
        raise ValueError(
            "candidate multiplicity exceeds the fixed stencil bound"
        )
    duplicate_slots = np.flatnonzero(counts > 1).astype(
        np.int64,
        copy=False,
    )
    if duplicate_slots.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return (
            _readonly_int64_vector("duplicate_data_slots", empty),
            _readonly_int64_vector(
                "duplicate_first_candidate_indices",
                empty,
            ),
            _readonly_int64_vector("duplicate_rank_data_slots", empty),
            _readonly_int64_vector(
                "duplicate_rank_candidate_indices",
                empty,
            ),
            _readonly_int64_vector(
                "duplicate_rank_offsets",
                np.array([0], dtype=np.int64),
            ),
        )

    candidate_order = np.argsort(candidate_slots, kind="stable")
    slot_starts = np.empty(nnz, dtype=np.int64)
    slot_starts[0] = 0
    np.cumsum(counts[:-1], dtype=np.int64, out=slot_starts[1:])
    duplicate_first = candidate_order[slot_starts[duplicate_slots]]

    rank_slots: list[Int64Vector] = []
    rank_candidates: list[Int64Vector] = []
    rank_offsets = [0]
    maximum_multiplicity = int(counts[duplicate_slots].max())
    for rank in range(1, maximum_multiplicity):
        active_slots = duplicate_slots[counts[duplicate_slots] > rank]
        rank_slots.append(active_slots)
        rank_candidates.append(
            candidate_order[slot_starts[active_slots] + rank]
        )
        rank_offsets.append(rank_offsets[-1] + active_slots.size)

    return (
        _readonly_int64_vector(
            "duplicate_data_slots",
            duplicate_slots,
        ),
        _readonly_int64_vector(
            "duplicate_first_candidate_indices",
            duplicate_first,
        ),
        _readonly_int64_vector(
            "duplicate_rank_data_slots",
            np.concatenate(rank_slots),
        ),
        _readonly_int64_vector(
            "duplicate_rank_candidate_indices",
            np.concatenate(rank_candidates),
        ),
        _readonly_int64_vector(
            "duplicate_rank_offsets",
            np.asarray(rank_offsets, dtype=np.int64),
        ),
    )


@dataclass(frozen=True)
class FOMBlockScatterPlan:
    """Immutable candidate segment for one fixed FOM Jacobian block."""

    kind: FOMJacobianBlockKind
    candidate_slice: slice
    template_nnz: int
    template_pattern_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, FOMJacobianBlockKind):
            raise TypeError("kind must be FOMJacobianBlockKind")
        start, stop = _slice_bounds("candidate_slice", self.candidate_slice)
        template_nnz = _positive_int("template_nnz", self.template_nnz)
        if stop - start != template_nnz:
            raise ValueError(
                "candidate_slice length must equal template_nnz"
            )
        pattern_sha256 = _sha256_string(
            "template_pattern_sha256",
            self.template_pattern_sha256,
        )
        object.__setattr__(self, "candidate_slice", slice(start, stop))
        object.__setattr__(self, "template_nnz", template_nnz)
        object.__setattr__(
            self,
            "template_pattern_sha256",
            pattern_sha256,
        )

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "candidate_slice": [
                self.candidate_slice.start,
                self.candidate_slice.stop,
            ],
            "template_nnz": self.template_nnz,
            "template_pattern_sha256": self.template_pattern_sha256,
        }

    def plan_hash(self) -> str:
        """Return a deterministic hash of this static block description."""

        return stable_json_hash(self._canonical_payload())

    def to_canonical_dict(self) -> dict[str, object]:
        result = self._canonical_payload()
        result["plan_sha256"] = self.plan_hash()
        return result


@dataclass(frozen=True)
class FOMStaticCSRAssemblyPlan:
    """Immutable fixed-template to static-global-CSR reduction plan."""

    scalar_size: int
    state_size: int
    indptr: Int64Vector
    indices: Int64Vector
    candidate_to_data_slot: Int64Vector
    candidate_multipliers: Float64Vector
    block_plans: tuple[FOMBlockScatterPlan, ...]
    candidate_count: int
    duplicate_data_slots: Int64Vector = field(init=False, repr=False)
    duplicate_first_candidate_indices: Int64Vector = field(
        init=False,
        repr=False,
    )
    duplicate_rank_data_slots: Int64Vector = field(init=False, repr=False)
    duplicate_rank_candidate_indices: Int64Vector = field(
        init=False,
        repr=False,
    )
    duplicate_rank_offsets: Int64Vector = field(init=False, repr=False)
    pattern_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        scalar_size = _positive_int("scalar_size", self.scalar_size)
        state_size = _positive_int("state_size", self.state_size)
        _guard_global_key_range(state_size)
        if state_size != 2 * scalar_size:
            raise ValueError("state_size must equal 2*scalar_size")
        candidate_count = _positive_int(
            "candidate_count",
            self.candidate_count,
        )
        if candidate_count != 16 * scalar_size:
            raise ValueError("candidate_count must equal 16*scalar_size")

        indptr = _readonly_int64_vector("indptr", self.indptr)
        indices = _readonly_int64_vector("indices", self.indices)
        candidate_slots = _readonly_int64_vector(
            "candidate_to_data_slot",
            self.candidate_to_data_slot,
        )
        multipliers = _readonly_float64_vector(
            "candidate_multipliers",
            self.candidate_multipliers,
        )
        block_plans = tuple(self.block_plans)

        if indptr.shape != (state_size + 1,):
            raise ValueError(
                f"indptr must have shape ({state_size + 1},), "
                f"got {indptr.shape}"
            )
        if indptr[0] != 0 or np.any(indptr[1:] < indptr[:-1]):
            raise ValueError("indptr must start at zero and be nondecreasing")
        if int(indptr[-1]) != indices.size:
            raise ValueError("indptr[-1] must equal indices size")
        if indices.size == 0:
            raise ValueError("global CSR structure must contain entries")
        if np.any(indices < 0) or np.any(indices >= state_size):
            raise ValueError("indices refer outside the global matrix")

        row_widths = np.diff(indptr)
        rows = np.repeat(
            np.arange(state_size, dtype=np.int64),
            row_widths,
        )
        keys = rows * np.int64(state_size) + indices
        if keys.size > 1 and np.any(keys[1:] <= keys[:-1]):
            raise ValueError(
                "CSR indices must be strictly increasing within every row"
            )

        if candidate_slots.shape != (candidate_count,):
            raise ValueError(
                "candidate_to_data_slot must have shape "
                f"({candidate_count},), got {candidate_slots.shape}"
            )
        if multipliers.shape != (candidate_count,):
            raise ValueError(
                "candidate_multipliers must have shape "
                f"({candidate_count},), got {multipliers.shape}"
            )
        if np.any(candidate_slots < 0) or np.any(
            candidate_slots >= indices.size
        ):
            raise ValueError(
                "candidate_to_data_slot contains invalid slots"
            )
        if not np.array_equal(
            np.unique(candidate_slots),
            np.arange(indices.size, dtype=np.int64),
        ):
            raise ValueError(
                "candidate_to_data_slot must cover every global data slot"
            )
        if not np.all((multipliers == 1.0) | (multipliers == -1.0)):
            raise ValueError(
                "candidate_multipliers must contain only +1 or -1"
            )

        if len(block_plans) != len(_BLOCK_ORDER):
            raise ValueError(
                "block_plans must contain exactly uu/uv/vu/vv"
            )
        expected_start = 0
        for block_index, block_plan in enumerate(block_plans):
            if not isinstance(block_plan, FOMBlockScatterPlan):
                raise TypeError(
                    "block_plans must contain FOMBlockScatterPlan values"
                )
            expected_kind = _BLOCK_ORDER[block_index]
            if block_plan.kind is not expected_kind:
                raise ValueError(
                    "block_plans must use exact uu/uv/vu/vv order"
                )
            if block_plan.candidate_slice.start != expected_start:
                raise ValueError(
                    "block candidate slices must be contiguous and "
                    "nonoverlapping"
                )
            expected_nnz = _BLOCK_WIDTHS[block_index] * scalar_size
            if block_plan.template_nnz != expected_nnz:
                raise ValueError(
                    f"{block_plan.kind.value} template_nnz must equal "
                    f"{expected_nnz}"
                )
            expected_start = block_plan.candidate_slice.stop
        if expected_start != candidate_count:
            raise ValueError(
                "block candidate slices must cover the candidate vector"
            )

        pattern_sha256 = stable_json_hash(
            {
                "shape": [state_size, state_size],
                "indptr_sha256": sha256_array(indptr),
                "indices_sha256": sha256_array(indices),
            }
        )
        (
            duplicate_slots,
            duplicate_first,
            duplicate_rank_slots,
            duplicate_rank_candidates,
            duplicate_rank_offsets,
        ) = _ordered_duplicate_reduction_plan(
            candidate_slots,
            nnz=indices.size,
        )
        object.__setattr__(self, "scalar_size", scalar_size)
        object.__setattr__(self, "state_size", state_size)
        object.__setattr__(self, "candidate_count", candidate_count)
        object.__setattr__(self, "indptr", indptr)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(
            self,
            "candidate_to_data_slot",
            candidate_slots,
        )
        object.__setattr__(self, "candidate_multipliers", multipliers)
        object.__setattr__(self, "block_plans", block_plans)
        object.__setattr__(
            self,
            "duplicate_data_slots",
            duplicate_slots,
        )
        object.__setattr__(
            self,
            "duplicate_first_candidate_indices",
            duplicate_first,
        )
        object.__setattr__(
            self,
            "duplicate_rank_data_slots",
            duplicate_rank_slots,
        )
        object.__setattr__(
            self,
            "duplicate_rank_candidate_indices",
            duplicate_rank_candidates,
        )
        object.__setattr__(
            self,
            "duplicate_rank_offsets",
            duplicate_rank_offsets,
        )
        object.__setattr__(self, "pattern_sha256", pattern_sha256)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.state_size, self.state_size)

    @property
    def nnz(self) -> int:
        return int(self.indices.size)

    @property
    def duplicate_count(self) -> int:
        return self.candidate_count - self.nnz

    def reduce_candidate_values(
        self,
        candidate_values: npt.ArrayLike,
        out: np.ndarray | None = None,
    ) -> Float64Vector:
        """Reduce pre-signed candidates into their fixed global data slots."""

        values = _runtime_float64_vector(
            "candidate_values",
            candidate_values,
            size=self.candidate_count,
        )
        output = _output_vector(out, size=self.nnz)
        if output is not None and np.shares_memory(output, values):
            raise ValueError("out must not share memory with candidate_values")
        reduced = (
            np.empty(self.nnz, dtype=np.float64)
            if output is None
            else output
        )
        reduced[self.candidate_to_data_slot] = values
        if self.duplicate_data_slots.size:
            reduced[self.duplicate_data_slots] = values[
                self.duplicate_first_candidate_indices
            ]
            for rank_index in range(self.duplicate_rank_offsets.size - 1):
                start = int(self.duplicate_rank_offsets[rank_index])
                stop = int(self.duplicate_rank_offsets[rank_index + 1])
                slots = self.duplicate_rank_data_slots[start:stop]
                reduced[slots] += values[
                    self.duplicate_rank_candidate_indices[start:stop]
                ]
        if not np.all(np.isfinite(reduced)):
            raise FloatingPointError(
                "candidate reduction produced nonfinite values"
            )
        return reduced

    def csr_from_data(self, data: npt.ArrayLike) -> sp.csr_matrix:
        """Attach data to the canonical structure without removing zeros."""

        values = _runtime_float64_vector(
            "data",
            data,
            size=self.nnz,
        )
        return sp.csr_matrix(
            (
                values.copy(),
                self.indices.copy(),
                self.indptr.copy(),
            ),
            shape=self.shape,
            dtype=np.float64,
        )

    def pattern_hash(self) -> str:
        """Return the deterministic global CSR structural hash."""

        return self.pattern_sha256

    def to_canonical_dict(self) -> dict[str, object]:
        block_hashes = [
            block_plan.plan_hash()
            for block_plan in self.block_plans
        ]
        setup_hashes = {
            "indptr": sha256_array(self.indptr),
            "indices": sha256_array(self.indices),
            "candidate_to_data_slot": sha256_array(
                self.candidate_to_data_slot
            ),
            "candidate_multipliers": sha256_array(
                self.candidate_multipliers
            ),
        }
        return {
            "scalar_size": self.scalar_size,
            "state_size": self.state_size,
            "shape": list(self.shape),
            "candidate_count": self.candidate_count,
            "static_nnz": self.nnz,
            "unique_global_nnz": self.nnz,
            "nnz": self.nnz,
            "duplicate_count": self.duplicate_count,
            "indptr_sha256": setup_hashes["indptr"],
            "indices_sha256": setup_hashes["indices"],
            "candidate_to_data_slot_sha256": setup_hashes[
                "candidate_to_data_slot"
            ],
            "candidate_multipliers_sha256": setup_hashes[
                "candidate_multipliers"
            ],
            "setup_array_sha256": setup_hashes,
            "block_order": [kind.value for kind in _BLOCK_ORDER],
            "block_plan_hashes": block_hashes,
            "candidate_order": (
                "[uu,uv,vu,vv]_then_fixed_CSR_data_order"
            ),
            "pattern_sha256": self.pattern_sha256,
            "assembly_mode": "static_csr_data_only",
            "local_jacobian_data": "fixed_5_3_3_5",
            "jacobian_assembly": "static_csr_data",
            "duplicate_reduction": (
                "candidate_order_rank_accumulation"
            ),
            "parallelism": "none",
        }


def _block_pattern(
    structure: CrossJacobianStructure,
    kind: FOMJacobianBlockKind,
) -> FixedCSRPattern:
    pattern = getattr(structure, kind.value)
    assert isinstance(pattern, FixedCSRPattern)
    return pattern


def _validate_builder_inputs(
    state_layout: StateLayout,
    cross_plan: DirectGlobalCrossPlan,
    jacobian_structure: CrossJacobianStructure,
) -> None:
    if not isinstance(state_layout, StateLayout):
        raise TypeError("state_layout must be StateLayout")
    if not isinstance(cross_plan, DirectGlobalCrossPlan):
        raise TypeError("cross_plan must be DirectGlobalCrossPlan")
    if not isinstance(jacobian_structure, CrossJacobianStructure):
        raise TypeError(
            "jacobian_structure must be CrossJacobianStructure"
        )

    scalar_size = state_layout.N
    if cross_plan.source_size != scalar_size:
        raise ValueError(
            "state layout scalar size must equal cross-plan source size"
        )
    expected_shape = (scalar_size, cross_plan.target_size)
    if jacobian_structure.shape != expected_shape:
        raise ValueError(
            "fixed pattern shape must equal "
            f"{expected_shape}, got {jacobian_structure.shape}"
        )
    if cross_plan.scalar_cross_to_source.shape != (
        cross_plan.target_size,
    ):
        raise ValueError(
            "cross-plan source mapping has incompatible target size"
        )
    if cross_plan.scalar_cross_multipliers.shape != (
        cross_plan.target_size,
    ):
        raise ValueError(
            "cross-plan multiplier mapping has incompatible target size"
        )

    for kind, width in zip(_BLOCK_ORDER, _BLOCK_WIDTHS, strict=True):
        pattern = _block_pattern(jacobian_structure, kind)
        if pattern.shape != expected_shape:
            raise ValueError(
                f"{kind.value} fixed pattern has incompatible shape"
            )
        if not np.all(pattern.row_widths == width):
            raise ValueError(
                f"{kind.value} fixed pattern must have width {width}"
            )


def build_fom_static_csr_assembly_plan(
    state_layout: StateLayout,
    cross_plan: DirectGlobalCrossPlan,
    jacobian_structure: CrossJacobianStructure,
) -> FOMStaticCSRAssemblyPlan:
    """Build the fixed cross-template to global-CSR mapping once."""

    _validate_builder_inputs(
        state_layout,
        cross_plan,
        jacobian_structure,
    )
    scalar_size = state_layout.N
    state_size = state_layout.state_size
    _guard_global_key_range(state_size)

    expected_count = 16 * scalar_size
    pattern_count = sum(
        _block_pattern(jacobian_structure, kind).nnz
        for kind in _BLOCK_ORDER
    )
    if pattern_count != expected_count:
        raise RuntimeError(
            "fixed block widths did not produce 16*N candidates"
        )

    candidate_keys = np.empty(expected_count, dtype=np.int64)
    candidate_multipliers = np.empty(
        expected_count,
        dtype=np.float64,
    )
    block_plans: list[FOMBlockScatterPlan] = []
    cross_sources = cross_plan.scalar_cross_to_source
    cross_multipliers = cross_plan.scalar_cross_multipliers
    cursor = 0

    for kind in _BLOCK_ORDER:
        pattern = _block_pattern(jacobian_structure, kind)
        stop = cursor + pattern.nnz
        row_offset = (
            scalar_size
            if kind in (
                FOMJacobianBlockKind.VU,
                FOMJacobianBlockKind.VV,
            )
            else 0
        )
        column_offset = (
            scalar_size
            if kind in (
                FOMJacobianBlockKind.UV,
                FOMJacobianBlockKind.VV,
            )
            else 0
        )
        global_rows = pattern.row_of_data + np.int64(row_offset)
        global_columns = (
            cross_sources[pattern.indices] + np.int64(column_offset)
        )
        if (
            np.any(global_rows < 0)
            or np.any(global_rows >= state_size)
            or np.any(global_columns < 0)
            or np.any(global_columns >= state_size)
        ):
            raise RuntimeError(
                "fixed block mapping refers outside the global matrix"
            )
        candidate_keys[cursor:stop] = (
            global_rows * np.int64(state_size) + global_columns
        )
        candidate_multipliers[cursor:stop] = cross_multipliers[
            pattern.indices
        ]
        block_plans.append(
            FOMBlockScatterPlan(
                kind=kind,
                candidate_slice=slice(cursor, stop),
                template_nnz=pattern.nnz,
                template_pattern_sha256=pattern.pattern_hash(),
            )
        )
        cursor = stop

    if cursor != expected_count:
        raise RuntimeError(
            "block candidate slices do not cover 16*N candidates"
        )
    if (
        np.any(candidate_keys < 0)
        or np.any(candidate_keys // state_size >= state_size)
    ):
        raise RuntimeError(
            "candidate mapping refers outside the global matrix"
        )

    unique_keys, inverse = np.unique(
        candidate_keys,
        return_inverse=True,
    )
    unique_rows = unique_keys // np.int64(state_size)
    unique_columns = unique_keys % np.int64(state_size)
    row_counts = np.bincount(
        unique_rows,
        minlength=state_size,
    )
    indptr = np.empty(state_size + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(row_counts, dtype=np.int64, out=indptr[1:])

    return FOMStaticCSRAssemblyPlan(
        scalar_size=scalar_size,
        state_size=state_size,
        indptr=indptr,
        indices=np.ascontiguousarray(unique_columns, dtype=np.int64),
        candidate_to_data_slot=np.ascontiguousarray(
            inverse,
            dtype=np.int64,
        ),
        candidate_multipliers=candidate_multipliers,
        block_plans=tuple(block_plans),
        candidate_count=expected_count,
    )


__all__ = [
    "FOMBlockScatterPlan",
    "FOMJacobianBlockKind",
    "FOMStaticCSRAssemblyPlan",
    "build_fom_static_csr_assembly_plan",
]
