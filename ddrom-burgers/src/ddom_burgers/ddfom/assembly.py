"""Static global CSR assembly for fixed local DD Jacobian templates.

Setup maps every local fixed-pattern value to one global CSR data position.
Runtime assembly therefore updates numerical candidate values only and reduces
duplicates into the precomputed global data slots.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import numbers

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from ..indexing import DDStateLayout, Int64Vector
from ..metadata import sha256_array, stable_json_hash
from ..operators.burgers_cross import (
    CrossJacobianStructure,
    FixedCSRPattern,
)
from .coupling import SubdomainCrossPlan

Float64Vector = npt.NDArray[np.float64]


class JacobianBlockKind(str, Enum):
    """The fixed local block order used by DD Jacobian assembly."""

    UU = "uu"
    UV = "uv"
    VU = "vu"
    VV = "vv"


_BLOCK_ORDER: tuple[
    JacobianBlockKind,
    JacobianBlockKind,
    JacobianBlockKind,
    JacobianBlockKind,
] = (
    JacobianBlockKind.UU,
    JacobianBlockKind.UV,
    JacobianBlockKind.VU,
    JacobianBlockKind.VV,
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
    if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{name} must be a lowercase SHA-256 hexadecimal string")
    return value


def _readonly_int64_vector(name: str, value: npt.ArrayLike) -> Int64Vector:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, got dtype {raw.dtype}")
    result = np.array(raw, dtype=np.int64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _readonly_float64_vector(
    name: str,
    value: npt.ArrayLike,
) -> Float64Vector:
    raw = np.asarray(value, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must contain only finite values")
    result = np.array(raw, dtype=np.float64, order="C", copy=True)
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
class LocalBlockScatterPlan:
    """Immutable description of one sid/block candidate-data segment."""

    sid: int
    kind: JacobianBlockKind
    candidate_slice: slice
    template_nnz: int
    template_pattern_sha256: str

    def __post_init__(self) -> None:
        sid = _nonnegative_int("sid", self.sid)
        if not isinstance(self.kind, JacobianBlockKind):
            raise TypeError("kind must be JacobianBlockKind")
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
        object.__setattr__(self, "sid", sid)
        object.__setattr__(
            self,
            "candidate_slice",
            slice(start, stop),
        )
        object.__setattr__(self, "template_nnz", template_nnz)
        object.__setattr__(
            self,
            "template_pattern_sha256",
            pattern_sha256,
        )

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "sid": self.sid,
            "kind": self.kind.value,
            "candidate_slice": [
                self.candidate_slice.start,
                self.candidate_slice.stop,
            ],
            "template_nnz": self.template_nnz,
            "template_pattern_sha256": self.template_pattern_sha256,
        }

    def plan_hash(self) -> str:
        """Return a deterministic hash of this block's static description."""

        return stable_json_hash(self._canonical_payload())

    def to_canonical_dict(self) -> dict[str, object]:
        result = self._canonical_payload()
        result["plan_sha256"] = self.plan_hash()
        return result


@dataclass(frozen=True)
class StaticCSRAssemblyPlan:
    """Immutable candidate-to-global-CSR reduction and reconstruction plan."""

    state_size: int
    indptr: Int64Vector
    indices: Int64Vector
    candidate_to_data_slot: Int64Vector
    candidate_multipliers: Float64Vector
    block_plans: tuple[LocalBlockScatterPlan, ...]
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
        state_size = _positive_int("state_size", self.state_size)
        if state_size * state_size - 1 > int(np.iinfo(np.int64).max):
            raise ValueError("global matrix shape is too large for int64 keys")
        candidate_count = _positive_int(
            "candidate_count",
            self.candidate_count,
        )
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
                f"indptr must have shape ({state_size + 1},), got {indptr.shape}"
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
        if np.any(candidate_slots < 0) or np.any(candidate_slots >= indices.size):
            raise ValueError("candidate_to_data_slot contains invalid slots")
        if not np.array_equal(
            np.unique(candidate_slots),
            np.arange(indices.size, dtype=np.int64),
        ):
            raise ValueError(
                "candidate_to_data_slot must cover every global data slot"
            )
        if not np.all((multipliers == 1.0) | (multipliers == -1.0)):
            raise ValueError("candidate_multipliers must contain only +1 or -1")
        if candidate_count != 8 * state_size:
            raise ValueError(
                "candidate_count must equal 8*state_size "
                "(16*global scalar DOF)"
            )

        if not block_plans or len(block_plans) % len(_BLOCK_ORDER) != 0:
            raise ValueError(
                "block_plans must contain four ordered blocks per subdomain"
            )
        expected_start = 0
        local_sizes: list[int] = []
        hashes_by_kind: dict[JacobianBlockKind, str] = {}
        for block_index, block_plan in enumerate(block_plans):
            if not isinstance(block_plan, LocalBlockScatterPlan):
                raise TypeError(
                    "block_plans must contain LocalBlockScatterPlan values"
                )
            expected_sid, kind_index = divmod(
                block_index,
                len(_BLOCK_ORDER),
            )
            expected_kind = _BLOCK_ORDER[kind_index]
            if (
                block_plan.sid != expected_sid
                or block_plan.kind is not expected_kind
            ):
                raise ValueError(
                    "block_plans must use sid-major uu/uv/vu/vv order"
                )
            if block_plan.candidate_slice.start != expected_start:
                raise ValueError(
                    "block candidate slices must be contiguous and nonoverlapping"
                )
            expected_start = block_plan.candidate_slice.stop

            width = _BLOCK_WIDTHS[kind_index]
            quotient, remainder = divmod(block_plan.template_nnz, width)
            if remainder or quotient <= 0:
                raise ValueError(
                    f"{block_plan.kind.value} template_nnz violates width {width}"
                )
            local_sizes.append(quotient)
            previous_hash = hashes_by_kind.setdefault(
                block_plan.kind,
                block_plan.template_pattern_sha256,
            )
            if previous_hash != block_plan.template_pattern_sha256:
                raise ValueError(
                    "each block kind must reuse one fixed local template"
                )
        if expected_start != candidate_count:
            raise ValueError(
                "block candidate slices must cover the full candidate vector"
            )
        if len(set(local_sizes)) != 1:
            raise ValueError("all block plans must use one local owned size")
        nsub = len(block_plans) // len(_BLOCK_ORDER)
        N_local = local_sizes[0]
        if state_size != 2 * nsub * N_local:
            raise ValueError(
                "state_size must equal 2*nsub*N_local from block plans"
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
    def nsub(self) -> int:
        return len(self.block_plans) // len(_BLOCK_ORDER)

    @property
    def duplicate_count(self) -> int:
        return self.candidate_count - self.nnz

    def reduce_candidate_values(
        self,
        candidate_values: npt.ArrayLike,
        out: np.ndarray | None = None,
    ) -> Float64Vector:
        """Reduce pre-signed candidate values into fixed global CSR slots."""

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
        """Construct a CSR matrix while preserving every static zero entry."""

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
        return {
            "state_size": self.state_size,
            "shape": list(self.shape),
            "nsub": self.nsub,
            "candidate_count": self.candidate_count,
            "unique_global_nnz": self.nnz,
            "nnz": self.nnz,
            "duplicate_count": self.duplicate_count,
            "indptr_sha256": sha256_array(self.indptr),
            "indices_sha256": sha256_array(self.indices),
            "candidate_to_data_slot_sha256": sha256_array(
                self.candidate_to_data_slot
            ),
            "candidate_multipliers_sha256": sha256_array(
                self.candidate_multipliers
            ),
            "block_order": [kind.value for kind in _BLOCK_ORDER],
            "block_plan_hashes": block_hashes,
            "block_plan_sha256": block_hashes,
            "candidate_order": (
                "sid-major_then_[uu,uv,vu,vv]_then_fixed_CSR_data_order"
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


def _validate_builder_inputs(
    dd_layout: DDStateLayout,
    cross_plans: tuple[SubdomainCrossPlan, ...],
    jacobian_structure: CrossJacobianStructure,
) -> None:
    if not isinstance(dd_layout, DDStateLayout):
        raise TypeError("dd_layout must be DDStateLayout")
    if not isinstance(cross_plans, tuple):
        raise TypeError("cross_plans must be a tuple")
    if not isinstance(jacobian_structure, CrossJacobianStructure):
        raise TypeError(
            "jacobian_structure must be CrossJacobianStructure"
        )
    if len(cross_plans) != dd_layout.nsub:
        raise ValueError("cross_plans must contain one plan per subdomain")

    expected_shape: tuple[int, int] | None = None
    for sid, cross_plan in enumerate(cross_plans):
        if not isinstance(cross_plan, SubdomainCrossPlan):
            raise TypeError(
                "cross_plans must contain SubdomainCrossPlan values"
            )
        if cross_plan.sid != sid:
            raise ValueError("cross_plans must be ordered by sid")
        if (
            cross_plan.Nx_local != dd_layout.subdomains.Nx_local
            or cross_plan.Ny_local != dd_layout.subdomains.Ny_local
            or cross_plan.N_local != dd_layout.N_local
            or cross_plan.nsub != dd_layout.nsub
            or cross_plan.state_size != dd_layout.state_size
        ):
            raise ValueError("cross plan sizes do not match dd_layout")
        if (
            cross_plan.owned_u_dd_slice != dd_layout.u_slice(sid)
            or cross_plan.owned_v_dd_slice != dd_layout.v_slice(sid)
        ):
            raise ValueError("cross plan owned slices do not match dd_layout")
        shape = (dd_layout.N_local, cross_plan.target_size)
        if expected_shape is None:
            expected_shape = shape
        elif shape != expected_shape:
            raise ValueError("cross plans must share one local target size")

    assert expected_shape is not None
    if jacobian_structure.shape != expected_shape:
        raise ValueError(
            "fixed local pattern shape must equal "
            f"{expected_shape}, got {jacobian_structure.shape}"
        )


def _block_pattern(
    structure: CrossJacobianStructure,
    kind: JacobianBlockKind,
) -> FixedCSRPattern:
    pattern = getattr(structure, kind.value)
    assert isinstance(pattern, FixedCSRPattern)
    return pattern


def build_static_csr_assembly_plan(
    dd_layout: DDStateLayout,
    cross_plans: tuple[SubdomainCrossPlan, ...],
    jacobian_structure: CrossJacobianStructure,
) -> StaticCSRAssemblyPlan:
    """Build the one-time fixed local-template to global-CSR mapping."""

    _validate_builder_inputs(
        dd_layout,
        cross_plans,
        jacobian_structure,
    )
    state_size = dd_layout.state_size
    if state_size * state_size - 1 > int(np.iinfo(np.int64).max):
        raise ValueError("global matrix shape is too large for int64 keys")

    candidate_count = 16 * dd_layout.subdomains.grid.N
    if candidate_count != 8 * state_size:
        raise RuntimeError(
            "candidate count must equal 16*global scalar DOF"
        )
    candidate_keys = np.empty(candidate_count, dtype=np.int64)
    candidate_multipliers = np.empty(
        candidate_count,
        dtype=np.float64,
    )
    block_plans: list[LocalBlockScatterPlan] = []
    cursor = 0

    for sid, cross_plan in enumerate(cross_plans):
        for kind in _BLOCK_ORDER:
            pattern = _block_pattern(jacobian_structure, kind)
            stop = cursor + pattern.nnz
            if kind in (JacobianBlockKind.UU, JacobianBlockKind.UV):
                row_start = dd_layout.u_slice(sid).start
            else:
                row_start = dd_layout.v_slice(sid).start
            if kind in (JacobianBlockKind.UU, JacobianBlockKind.VU):
                cross_to_dd = cross_plan.scalar_cross_to_u_dd
            else:
                cross_to_dd = cross_plan.scalar_cross_to_v_dd

            global_rows = row_start + pattern.row_of_data
            global_columns = cross_to_dd[pattern.indices]
            if (
                np.any(global_rows < 0)
                or np.any(global_rows >= state_size)
                or np.any(global_columns < 0)
                or np.any(global_columns >= state_size)
            ):
                raise RuntimeError(
                    "local block mapping refers outside the global matrix"
                )
            candidate_keys[cursor:stop] = (
                global_rows * np.int64(state_size) + global_columns
            )
            candidate_multipliers[cursor:stop] = (
                cross_plan.scalar_cross_multipliers[pattern.indices]
            )
            block_plans.append(
                LocalBlockScatterPlan(
                    sid=sid,
                    kind=kind,
                    candidate_slice=slice(cursor, stop),
                    template_nnz=pattern.nnz,
                    template_pattern_sha256=pattern.pattern_hash(),
                )
            )
            cursor = stop

    if cursor != candidate_count:
        raise RuntimeError(
            "fixed block widths did not produce the required candidate count"
        )
    if (
        np.any(candidate_keys < 0)
        or np.any(candidate_keys // state_size >= state_size)
    ):
        raise RuntimeError("candidate mapping refers outside the global matrix")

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

    return StaticCSRAssemblyPlan(
        state_size=state_size,
        indptr=indptr,
        indices=np.ascontiguousarray(unique_columns, dtype=np.int64),
        candidate_to_data_slot=np.ascontiguousarray(
            inverse,
            dtype=np.int64,
        ),
        candidate_multipliers=candidate_multipliers,
        block_plans=tuple(block_plans),
        candidate_count=candidate_count,
    )


__all__ = [
    "JacobianBlockKind",
    "LocalBlockScatterPlan",
    "StaticCSRAssemblyPlan",
    "build_static_csr_assembly_plan",
]
