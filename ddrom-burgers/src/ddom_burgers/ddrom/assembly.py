"""Direct local assembly helpers for reduced Burgers normal equations.

The setup-time plan stores structural ``A_st`` residual-row supports, nonempty
``A_st.T @ A_sq`` intersections, and the resulting static subdomain block
graph.  Runtime assembly accumulates the compact products directly into either
a dense matrix or the plan's upper-triangular block storage.  A global reduced
residual Jacobian is never represented here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations_with_replacement
import numbers
from typing import Literal

from numba import njit
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from ..api import Float64Matrix
from ..indexing import FieldName, Int64Vector, ReducedLayout
from ..metadata import sha256_array, stable_json_hash
from ..operators import CrossJacobianStructure, FixedCSRPattern
from .coupling import ReducedSourceCrossPlan, ReducedTargetCrossPlan


BlockPair = tuple[int, int]
Float64Vector = npt.NDArray[np.float64]
Int32Vector = npt.NDArray[np.int32]
SparseIndexVector = npt.NDArray[np.int32] | npt.NDArray[np.int64]
ProjectionBlockName = Literal["uu", "uv", "vu", "vv"]
# Internal research selector. Edit here before starting a process; this is not
# a JSON, CLI, or runtime user option.
_A_ST_ASSEMBLY_BACKEND: Literal["numba", "compact_csr"] = "numba"


def _resolve_a_st_assembly_backend() -> Literal["numba", "compact_csr"]:
    """Resolve the private research backend selected in this module."""

    backend = _A_ST_ASSEMBLY_BACKEND
    if backend == "numba":
        return "numba"
    if backend == "compact_csr":
        return "compact_csr"
    raise RuntimeError(
        "_A_ST_ASSEMBLY_BACKEND must be 'numba' or 'compact_csr', "
        f"got {backend!r}"
    )


@dataclass(frozen=True)
class NormalBlockContributionPlan:
    """One nonempty ``A_st.T @ A_sq`` contribution for a fixed target ``s``."""

    source_t_index: int
    source_q_index: int
    t_row_positions: Int64Vector | None
    q_row_positions: Int64Vector | None
    block_slot: int

    def __post_init__(self) -> None:
        source_t_index = _nonnegative_int(
            "source_t_index", self.source_t_index
        )
        source_q_index = _nonnegative_int(
            "source_q_index", self.source_q_index
        )
        if source_t_index > source_q_index:
            raise ValueError(
                "source contribution indices must follow upper order"
            )
        block_slot = _nonnegative_int("block_slot", self.block_slot)

        t_positions = _optional_row_positions(
            "t_row_positions", self.t_row_positions
        )
        q_positions = _optional_row_positions(
            "q_row_positions", self.q_row_positions
        )
        if (
            t_positions is not None
            and q_positions is not None
            and t_positions.size != q_positions.size
        ):
            raise ValueError(
                "explicit t/q row-position arrays must have equal sizes"
            )

        object.__setattr__(self, "source_t_index", source_t_index)
        object.__setattr__(self, "source_q_index", source_q_index)
        object.__setattr__(self, "t_row_positions", t_positions)
        object.__setattr__(self, "q_row_positions", q_positions)
        object.__setattr__(self, "block_slot", block_slot)


@njit(cache=False, fastmath=False, parallel=False)
def _full_dense_projection_field_is_compatible(
    base_residual_rows: Int64Vector,
    base_decoder_rows: Int64Vector,
    base_multipliers: Float64Vector,
    subset_residual_rows: Int64Vector,
    subset_decoder_rows: Int64Vector,
    subset_multipliers: Float64Vector,
    decoder_input_size: int,
    base_residual_offset: int,
    subset_residual_offset: int,
) -> bool:
    """Validate one full five/three-point field alignment at setup."""

    base_entry_index = 0
    subset_entry_index = 0
    for scalar_row in range(decoder_input_size):
        base_row = base_residual_offset + scalar_row
        base_row_start = base_entry_index
        while (
            base_entry_index < base_residual_rows.size
            and base_residual_rows[base_entry_index] == base_row
        ):
            base_entry_index += 1
        if base_entry_index - base_row_start > 5:
            return False

        subset_row = subset_residual_offset + scalar_row
        subset_row_start = subset_entry_index
        while (
            subset_entry_index < subset_residual_rows.size
            and subset_residual_rows[subset_entry_index] == subset_row
        ):
            subset_entry_index += 1
        if subset_entry_index - subset_row_start > 3:
            return False

        base_match_index = base_row_start
        for entry in range(subset_row_start, subset_entry_index):
            while base_match_index < base_entry_index and not (
                base_decoder_rows[base_match_index]
                == subset_decoder_rows[entry]
                and base_multipliers[base_match_index]
                == subset_multipliers[entry]
            ):
                base_match_index += 1
            if base_match_index == base_entry_index:
                return False
            base_match_index += 1

    return (
        base_entry_index == base_residual_rows.size
        and subset_entry_index == subset_residual_rows.size
    )


@dataclass(frozen=True)
class DirectProjectionContributionPlan:
    """Fixed-data chain-rule map for one of ``uu``, ``uv``, ``vu``, ``vv``."""

    fixed_block: ProjectionBlockName
    decoder_field: FieldName
    reduced_column_slice: slice
    fixed_data_size: int
    fixed_data_slots: Int64Vector
    full_residual_rows: Int64Vector
    compact_residual_rows: Int64Vector
    decoder_rows: Int64Vector
    multipliers: Float64Vector

    def __post_init__(self) -> None:
        if self.fixed_block not in ("uu", "uv", "vu", "vv"):
            raise ValueError("fixed_block must be 'uu', 'uv', 'vu', or 'vv'")
        if self.decoder_field not in ("u", "v"):
            raise ValueError("decoder_field must be 'u' or 'v'")
        column_slice = _canonical_slice(
            "reduced_column_slice",
            self.reduced_column_slice,
        )
        fixed_data_size = _positive_int(
            "fixed_data_size",
            self.fixed_data_size,
        )
        fixed_slots = _readonly_int64_vector(
            "fixed_data_slots",
            self.fixed_data_slots,
        )
        raw_full_residual_rows = self.full_residual_rows
        shared_full_and_compact_rows = (
            self.compact_residual_rows is raw_full_residual_rows
        )
        full_residual_rows = _readonly_int64_vector(
            "full_residual_rows",
            raw_full_residual_rows,
        )
        if shared_full_and_compact_rows:
            residual_rows = full_residual_rows
        else:
            residual_rows = _readonly_int64_vector(
                "compact_residual_rows",
                self.compact_residual_rows,
            )
        decoder_rows = _readonly_int64_vector(
            "decoder_rows",
            self.decoder_rows,
        )
        multipliers = _readonly_float64_vector(
            "multipliers",
            self.multipliers,
        )
        entry_count = fixed_slots.size
        if not (
            full_residual_rows.size
            == residual_rows.size
            == decoder_rows.size
            == multipliers.size
            == entry_count
        ):
            raise ValueError("direct-projection entry arrays must have equal sizes")
        if fixed_slots.size and int(fixed_slots.max()) >= fixed_data_size:
            raise ValueError("fixed_data_slots contains an out-of-range slot")

        object.__setattr__(self, "reduced_column_slice", column_slice)
        object.__setattr__(self, "fixed_data_size", fixed_data_size)
        object.__setattr__(self, "fixed_data_slots", fixed_slots)
        object.__setattr__(self, "full_residual_rows", full_residual_rows)
        object.__setattr__(self, "compact_residual_rows", residual_rows)
        object.__setattr__(self, "decoder_rows", decoder_rows)
        object.__setattr__(self, "multipliers", multipliers)

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "fixed_block": self.fixed_block,
            "decoder_field": self.decoder_field,
            "reduced_column_slice": [
                self.reduced_column_slice.start,
                self.reduced_column_slice.stop,
            ],
            "fixed_data_size": self.fixed_data_size,
            "fixed_data_slots_sha256": sha256_array(self.fixed_data_slots),
            "full_residual_rows_sha256": sha256_array(
                self.full_residual_rows
            ),
            "compact_residual_rows_sha256": sha256_array(
                self.compact_residual_rows
            ),
            "decoder_rows_sha256": sha256_array(self.decoder_rows),
            "multipliers_sha256": sha256_array(self.multipliers),
        }

    def pattern_hash(self) -> str:
        return stable_json_hash(self._canonical_payload())


@dataclass(frozen=True)
class DirectProjectionSourcePlan:
    """Four explicit fixed-data maps that assemble one compact ``A_st``."""

    source_sid: int
    compact_row_count: int
    decoder_input_size: int
    block_size: int
    rank_u: int
    rank_v: int
    uu: DirectProjectionContributionPlan
    uv: DirectProjectionContributionPlan
    vu: DirectProjectionContributionPlan
    vv: DirectProjectionContributionPlan
    full_dense_stencil_fusion: bool = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        source_sid = _nonnegative_int("source_sid", self.source_sid)
        compact_row_count = _positive_int(
            "compact_row_count",
            self.compact_row_count,
        )
        decoder_input_size = _positive_int(
            "decoder_input_size",
            self.decoder_input_size,
        )
        block_size = _positive_int("block_size", self.block_size)
        rank_u = _positive_int("rank_u", self.rank_u)
        rank_v = _positive_int("rank_v", self.rank_v)
        if block_size != rank_u + rank_v:
            raise ValueError("block_size must equal rank_u + rank_v")

        expected = (
            ("uu", self.uu, "u", slice(0, rank_u)),
            ("uv", self.uv, "v", slice(rank_u, block_size)),
            ("vu", self.vu, "u", slice(0, rank_u)),
            ("vv", self.vv, "v", slice(rank_u, block_size)),
        )
        for name, contribution, field_name, column_slice in expected:
            if not isinstance(contribution, DirectProjectionContributionPlan):
                raise TypeError(
                    "direct source projections must contain contribution plans"
                )
            if contribution.fixed_block != name:
                raise ValueError("direct contribution fixed-block order is invalid")
            if contribution.decoder_field != field_name:
                raise ValueError("direct contribution decoder field is invalid")
            if contribution.reduced_column_slice != column_slice:
                raise ValueError("direct contribution reduced-column slice is invalid")
            if (
                contribution.compact_residual_rows.size
                and int(contribution.compact_residual_rows.max())
                >= compact_row_count
            ):
                raise ValueError(
                    "direct contribution refers outside the compact A_st rows"
                )
            if (
                contribution.full_residual_rows.size
                and int(contribution.full_residual_rows.max())
                >= 2 * decoder_input_size
            ):
                raise ValueError(
                    "direct contribution refers outside the full residual rows"
                )
            if (
                contribution.decoder_rows.size
                and int(contribution.decoder_rows.max()) >= decoder_input_size
            ):
                raise ValueError(
                    "direct contribution refers outside the decoder output rows"
                )

        object.__setattr__(self, "source_sid", source_sid)
        object.__setattr__(self, "compact_row_count", compact_row_count)
        object.__setattr__(self, "decoder_input_size", decoder_input_size)
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "rank_u", rank_u)
        object.__setattr__(self, "rank_v", rank_v)
        full_residual_support = (
            compact_row_count == 2 * decoder_input_size
        )
        full_dense_stencil_fusion = False
        if full_residual_support:
            u_field_compatible = (
                _full_dense_projection_field_is_compatible(
                    self.uu.compact_residual_rows,
                    self.uu.decoder_rows,
                    self.uu.multipliers,
                    self.vu.compact_residual_rows,
                    self.vu.decoder_rows,
                    self.vu.multipliers,
                    decoder_input_size,
                    0,
                    decoder_input_size,
                )
            )
            v_field_compatible = (
                _full_dense_projection_field_is_compatible(
                    self.vv.compact_residual_rows,
                    self.vv.decoder_rows,
                    self.vv.multipliers,
                    self.uv.compact_residual_rows,
                    self.uv.decoder_rows,
                    self.uv.multipliers,
                    decoder_input_size,
                    decoder_input_size,
                    0,
                )
            )
            full_dense_stencil_fusion = (
                u_field_compatible and v_field_compatible
            )
        object.__setattr__(
            self,
            "full_dense_stencil_fusion",
            full_dense_stencil_fusion,
        )

    @property
    def contributions(self) -> tuple[DirectProjectionContributionPlan, ...]:
        return self.uu, self.uv, self.vu, self.vv

    def pattern_hash(self) -> str:
        return stable_json_hash(
            {
                "source_sid": self.source_sid,
                "compact_row_count": self.compact_row_count,
                "decoder_input_size": self.decoder_input_size,
                "block_size": self.block_size,
                "rank_u": self.rank_u,
                "rank_v": self.rank_v,
                "contribution_sha256": [
                    contribution.pattern_hash()
                    for contribution in self.contributions
                ],
            }
        )


@dataclass(frozen=True)
class PhysicalAdjointGroupPlan:
    """Output rows sharing one fixed-block contribution sequence."""

    fixed_block_codes: Int32Vector
    physical_adjoint_rows: Int32Vector
    fixed_data_slots: npt.NDArray[np.int32]
    full_residual_rows: npt.NDArray[np.int32]
    multipliers: Float64Matrix | None
    unit_multipliers: bool = field(init=False, repr=False)

    def __post_init__(self) -> None:
        block_codes_raw = np.asarray(self.fixed_block_codes)
        output_rows_raw = np.asarray(self.physical_adjoint_rows)
        for name, value in (
            ("fixed_block_codes", block_codes_raw),
            ("physical_adjoint_rows", output_rows_raw),
        ):
            if value.ndim != 1 or value.dtype.kind not in "iu":
                raise ValueError(f"{name} must be a one-dimensional integer array")
            if value.size and (
                int(value.min()) < 0
                or int(value.max()) > np.iinfo(np.int32).max
            ):
                raise ValueError(f"{name} contains a value outside int32 range")
        block_codes = np.array(
            block_codes_raw,
            dtype=np.int32,
            order="C",
            copy=True,
        )
        output_rows = np.array(
            output_rows_raw,
            dtype=np.int32,
            order="C",
            copy=True,
        )
        block_codes.setflags(write=False)
        output_rows.setflags(write=False)
        if not block_codes.size or not output_rows.size:
            raise ValueError("physical-adjoint groups must be nonempty")
        if int(block_codes.max()) > 3:
            raise ValueError("fixed_block_codes must contain only 0, 1, 2, 3")
        if output_rows.size > 1 and np.any(output_rows[1:] <= output_rows[:-1]):
            raise ValueError("physical_adjoint_rows must be strictly increasing")

        expected_shape = (block_codes.size, output_rows.size)
        fixed_slots = np.asarray(self.fixed_data_slots)
        residual_rows = np.asarray(self.full_residual_rows)
        for name, value in (
            ("fixed_data_slots", fixed_slots),
            ("full_residual_rows", residual_rows),
        ):
            if value.shape != expected_shape or value.dtype.kind not in "iu":
                raise ValueError(
                    f"{name} must be an integer matrix with shape "
                    f"{expected_shape}"
                )
            if value.size and int(value.min()) < 0:
                raise ValueError(f"{name} must contain nonnegative values")
            if value.size and int(value.max()) > np.iinfo(np.int32).max:
                raise ValueError(f"{name} contains a value outside int32 range")

        multipliers_copy: Float64Matrix | None
        if self.multipliers is None:
            multipliers_copy = None
            unit_multipliers = True
        else:
            multipliers = np.asarray(self.multipliers, dtype=np.float64)
            if multipliers.shape != expected_shape:
                raise ValueError(
                    f"multipliers must have shape {expected_shape}"
                )
            if not np.all(np.isfinite(multipliers)):
                raise ValueError("multipliers must contain only finite values")
            unit_multipliers = bool(np.all(multipliers == 1.0))
            if unit_multipliers:
                multipliers_copy = None
            else:
                multipliers_copy = np.array(
                    multipliers,
                    dtype=np.float64,
                    order="C",
                    copy=True,
                )
                multipliers_copy.setflags(write=False)

        fixed_slots_copy = np.array(
            fixed_slots,
            dtype=np.int32,
            order="C",
            copy=True,
        )
        residual_rows_copy = np.array(
            residual_rows,
            dtype=np.int32,
            order="C",
            copy=True,
        )
        for value in (
            fixed_slots_copy,
            residual_rows_copy,
        ):
            value.setflags(write=False)

        object.__setattr__(self, "fixed_block_codes", block_codes)
        object.__setattr__(self, "physical_adjoint_rows", output_rows)
        object.__setattr__(self, "fixed_data_slots", fixed_slots_copy)
        object.__setattr__(self, "full_residual_rows", residual_rows_copy)
        object.__setattr__(self, "multipliers", multipliers_copy)
        object.__setattr__(self, "unit_multipliers", unit_multipliers)


@dataclass(frozen=True)
class PhysicalAdjointPlan:
    """Setup-packed groups for serial SIMD-friendly ``B.T @ r`` assembly."""

    nsub: int
    local_residual_size: int
    decoder_input_size: int
    fixed_data_sizes: tuple[int, int, int, int]
    groups: tuple[PhysicalAdjointGroupPlan, ...]
    canonical_eight_term_fixed_data_slots: npt.NDArray[np.int32] | None = None
    canonical_eight_term_residual_rows: npt.NDArray[np.int32] | None = None
    max_group_size: int = field(init=False)

    def __post_init__(self) -> None:
        nsub = _positive_int("nsub", self.nsub)
        local_residual_size = _positive_int(
            "local_residual_size",
            self.local_residual_size,
        )
        decoder_input_size = _positive_int(
            "decoder_input_size",
            self.decoder_input_size,
        )
        if local_residual_size != 2 * decoder_input_size:
            raise ValueError(
                "local_residual_size must equal twice decoder_input_size"
            )
        if len(self.fixed_data_sizes) != 4:
            raise ValueError("fixed_data_sizes must contain uu, uv, vu, vv")
        fixed_data_sizes = tuple(
            _positive_int(f"fixed_data_sizes[{index}]", size)
            for index, size in enumerate(self.fixed_data_sizes)
        )
        int32_max = np.iinfo(np.int32).max
        indexed_sizes = (
            ("physical-adjoint output", 2 * nsub * decoder_input_size),
            ("full residual", nsub * local_residual_size),
            (
                "fixed uu data",
                nsub * fixed_data_sizes[0],
            ),
            (
                "fixed uv data",
                nsub * fixed_data_sizes[1],
            ),
            (
                "fixed vu data",
                nsub * fixed_data_sizes[2],
            ),
            (
                "fixed vv data",
                nsub * fixed_data_sizes[3],
            ),
            (
                "packed fixed data",
                nsub * sum(fixed_data_sizes),
            ),
        )
        for label, size in indexed_sizes:
            if size - 1 > int32_max:
                raise ValueError(f"{label} index exceeds int32 range")
        groups = tuple(self.groups)
        output_size = 2 * nsub * decoder_input_size
        residual_size = nsub * local_residual_size
        canonical_fixed_raw = self.canonical_eight_term_fixed_data_slots
        canonical_residual_raw = self.canonical_eight_term_residual_rows
        if (canonical_fixed_raw is None) != (canonical_residual_raw is None):
            raise ValueError(
                "canonical eight-term fixed and residual rows must coexist"
            )

        canonical_fixed: npt.NDArray[np.int32] | None = None
        canonical_residual: npt.NDArray[np.int32] | None = None
        if canonical_fixed_raw is not None:
            if groups:
                raise ValueError(
                    "canonical eight-term storage and groups are exclusive"
                )
            canonical_fixed_array = np.asarray(canonical_fixed_raw)
            canonical_residual_array = np.asarray(canonical_residual_raw)
            expected_shape = (8, output_size)
            for name, value in (
                ("canonical fixed-data slots", canonical_fixed_array),
                ("canonical residual rows", canonical_residual_array),
            ):
                if value.shape != expected_shape or value.dtype.kind not in "iu":
                    raise ValueError(
                        f"{name} must be an integer matrix with shape "
                        f"{expected_shape}"
                    )
                if value.size and int(value.min()) < 0:
                    raise ValueError(f"{name} must contain nonnegative values")
                if value.size and int(value.max()) > int32_max:
                    raise ValueError(f"{name} contains an out-of-range value")
            packed_fixed_size = nsub * sum(fixed_data_sizes)
            if int(canonical_fixed_array.max()) >= packed_fixed_size:
                raise ValueError("canonical fixed-data slot is invalid")
            if int(canonical_residual_array.max()) >= residual_size:
                raise ValueError("canonical residual row is invalid")
            canonical_fixed = np.array(
                canonical_fixed_array,
                dtype=np.int32,
                order="C",
                copy=True,
            )
            canonical_residual = np.array(
                canonical_residual_array,
                dtype=np.int32,
                order="C",
                copy=True,
            )
            canonical_fixed.setflags(write=False)
            canonical_residual.setflags(write=False)
            max_group_size = 1
        else:
            if not groups:
                raise ValueError(
                    "physical-adjoint plan groups must be nonempty"
                )
            seen_output_rows = np.zeros(output_size, dtype=np.bool_)
            max_group_size = 0
            for group in groups:
                if not isinstance(group, PhysicalAdjointGroupPlan):
                    raise TypeError(
                        "physical-adjoint plan groups must contain "
                        "PhysicalAdjointGroupPlan values"
                    )
                output_rows = group.physical_adjoint_rows
                if int(output_rows.max()) >= output_size:
                    raise ValueError(
                        "physical-adjoint group output row is invalid"
                    )
                if np.any(seen_output_rows[output_rows]):
                    raise ValueError(
                        "physical-adjoint groups overlap output rows"
                    )
                seen_output_rows[output_rows] = True
                if int(group.full_residual_rows.max()) >= residual_size:
                    raise ValueError(
                        "physical-adjoint residual row is invalid"
                    )
                for term, block_code_value in enumerate(
                    group.fixed_block_codes
                ):
                    block_code = int(block_code_value)
                    fixed_limit = nsub * fixed_data_sizes[block_code]
                    if int(group.fixed_data_slots[term].max()) >= fixed_limit:
                        raise ValueError(
                            "physical-adjoint fixed-data slot is invalid"
                        )
                max_group_size = max(max_group_size, output_rows.size)
            if not np.all(seen_output_rows):
                raise ValueError(
                    "physical-adjoint groups must cover every output row"
                )

        object.__setattr__(self, "nsub", nsub)
        object.__setattr__(self, "local_residual_size", local_residual_size)
        object.__setattr__(self, "decoder_input_size", decoder_input_size)
        object.__setattr__(self, "fixed_data_sizes", fixed_data_sizes)
        object.__setattr__(self, "groups", groups)
        object.__setattr__(
            self,
            "canonical_eight_term_fixed_data_slots",
            canonical_fixed,
        )
        object.__setattr__(
            self,
            "canonical_eight_term_residual_rows",
            canonical_residual,
        )
        object.__setattr__(self, "max_group_size", max_group_size)


def build_physical_adjoint_plan(
    normal_plan: NormalEquationBlockPlan,
) -> PhysicalAdjointPlan:
    """Group canonical contributions without changing each row's sum order."""

    local_residual_size = normal_plan.local_residual_size
    if local_residual_size % 2:
        raise ValueError("local_residual_size must be even")
    decoder_input_size = local_residual_size // 2
    projection_sequences = normal_plan.target_source_projection_plans
    if len(projection_sequences) != normal_plan.nsub:
        raise ValueError("normal plan target projection count is invalid")

    first_projection = projection_sequences[0][0]
    fixed_data_sizes = tuple(
        contribution.fixed_data_size
        for contribution in first_projection.contributions
    )
    field_size = normal_plan.nsub * decoder_input_size
    output_size = 2 * field_size
    residual_size = normal_plan.nsub * local_residual_size
    int32_max = np.iinfo(np.int32).max
    indexed_sizes = (
        ("physical-adjoint output", output_size),
        ("full residual", residual_size),
        ("fixed uu data", normal_plan.nsub * fixed_data_sizes[0]),
        ("fixed uv data", normal_plan.nsub * fixed_data_sizes[1]),
        ("fixed vu data", normal_plan.nsub * fixed_data_sizes[2]),
        ("fixed vv data", normal_plan.nsub * fixed_data_sizes[3]),
        ("packed fixed data", normal_plan.nsub * sum(fixed_data_sizes)),
    )
    for label, size in indexed_sizes:
        if size - 1 > int32_max:
            raise ValueError(f"{label} index exceeds int32 range")

    entry_count = 0
    all_unit_multipliers = True
    for target_projections in projection_sequences:
        for projection in target_projections:
            for block_code, contribution in enumerate(
                projection.contributions
            ):
                if contribution.fixed_data_size != fixed_data_sizes[block_code]:
                    raise ValueError(
                        "fixed-data size must be constant across targets"
                    )
                entry_count += contribution.fixed_data_slots.size
                if all_unit_multipliers and np.any(
                    contribution.multipliers != 1.0
                ):
                    all_unit_multipliers = False
    if entry_count <= 0:
        raise ValueError("physical-adjoint plan must contain contributions")

    block_code_array = np.empty(entry_count, dtype=np.int32)
    fixed_slot_array = np.empty(entry_count, dtype=np.int32)
    residual_row_array = np.empty(entry_count, dtype=np.int32)
    adjoint_row_array = np.empty(entry_count, dtype=np.int32)
    multiplier_array: Float64Vector | None
    if all_unit_multipliers:
        multiplier_array = None
    else:
        multiplier_array = np.empty(entry_count, dtype=np.float64)

    entry_cursor = 0
    for target_sid, target_projections in enumerate(projection_sequences):
        residual_offset = target_sid * local_residual_size
        for projection in target_projections:
            source_offset = projection.source_sid * decoder_input_size
            for block_code, contribution in enumerate(
                projection.contributions
            ):
                fixed_offset = target_sid * contribution.fixed_data_size
                output_offset = source_offset
                if contribution.decoder_field == "v":
                    output_offset += field_size
                contribution_size = contribution.fixed_data_slots.size
                entry_stop = entry_cursor + contribution_size
                entry_slice = slice(entry_cursor, entry_stop)
                block_code_array[entry_slice] = block_code
                fixed_slot_array[entry_slice] = (
                    fixed_offset + contribution.fixed_data_slots
                )
                residual_row_array[entry_slice] = (
                    residual_offset + contribution.full_residual_rows
                )
                adjoint_row_array[entry_slice] = (
                    output_offset + contribution.decoder_rows
                )
                if multiplier_array is not None:
                    multiplier_array[entry_slice] = contribution.multipliers
                entry_cursor = entry_stop
    if entry_cursor != entry_count:
        raise RuntimeError("physical-adjoint setup did not fill all entries")

    stable_order = np.argsort(adjoint_row_array, kind="stable")
    sorted_output_rows = adjoint_row_array[stable_order]
    unique_rows, row_starts, row_counts = np.unique(
        sorted_output_rows,
        return_index=True,
        return_counts=True,
    )
    if unique_rows.size != output_size or not np.array_equal(
        unique_rows,
        np.arange(output_size, dtype=np.int32),
    ):
        raise RuntimeError(
            "physical-adjoint contributions must cover every output row"
        )

    if all_unit_multipliers and np.all(row_counts == 8):
        fixed_block_offsets = np.empty(4, dtype=np.int64)
        fixed_block_offsets[0] = 0
        for block_code in range(1, 4):
            fixed_block_offsets[block_code] = (
                fixed_block_offsets[block_code - 1]
                + normal_plan.nsub * fixed_data_sizes[block_code - 1]
            )
        packed_fixed_slot_array = fixed_slot_array.copy()
        for block_code in range(4):
            matching_entries = block_code_array == block_code
            packed_fixed_slot_array[matching_entries] += int(
                fixed_block_offsets[block_code]
            )
        canonical_entry_indices = stable_order.reshape(output_size, 8)
        canonical_fixed_slots = np.ascontiguousarray(
            packed_fixed_slot_array[canonical_entry_indices].T,
            dtype=np.int32,
        )
        canonical_residual_rows = np.ascontiguousarray(
            residual_row_array[canonical_entry_indices].T,
            dtype=np.int32,
        )
        return PhysicalAdjointPlan(
            nsub=normal_plan.nsub,
            local_residual_size=local_residual_size,
            decoder_input_size=decoder_input_size,
            fixed_data_sizes=fixed_data_sizes,  # type: ignore[arg-type]
            groups=(),
            canonical_eight_term_fixed_data_slots=canonical_fixed_slots,
            canonical_eight_term_residual_rows=canonical_residual_rows,
        )

    max_term_count = int(row_counts.max())
    code_patterns = np.full(
        (unique_rows.size, max_term_count),
        -1,
        dtype=np.int8,
    )
    for term in range(max_term_count):
        participating_rows = row_counts > term
        sorted_positions = row_starts[participating_rows] + term
        entry_indices = stable_order[sorted_positions]
        code_patterns[participating_rows, term] = block_code_array[
            entry_indices
        ]
    unique_patterns, pattern_inverse = np.unique(
        code_patterns,
        axis=0,
        return_inverse=True,
    )

    groups: list[PhysicalAdjointGroupPlan] = []
    for pattern_index, padded_pattern in enumerate(unique_patterns):
        row_positions = np.flatnonzero(pattern_inverse == pattern_index)
        term_count = int(row_counts[row_positions[0]])
        if np.any(row_counts[row_positions] != term_count):
            raise RuntimeError(
                "one physical-adjoint code pattern has inconsistent lengths"
            )
        output_rows = unique_rows[row_positions]
        fixed_slot_matrix = np.empty(
            (term_count, row_positions.size),
            dtype=np.int32,
        )
        residual_row_matrix = np.empty_like(fixed_slot_matrix)
        group_multipliers: Float64Matrix | None
        if multiplier_array is None:
            group_multipliers = None
        else:
            group_multipliers = np.empty(
                (term_count, row_positions.size),
                dtype=np.float64,
            )
        for term in range(term_count):
            sorted_positions = row_starts[row_positions] + term
            entry_indices = stable_order[sorted_positions]
            fixed_slot_matrix[term] = fixed_slot_array[entry_indices]
            residual_row_matrix[term] = residual_row_array[entry_indices]
            if group_multipliers is not None:
                group_multipliers[term] = multiplier_array[entry_indices]
        groups.append(
            PhysicalAdjointGroupPlan(
                fixed_block_codes=padded_pattern[:term_count],
                physical_adjoint_rows=output_rows,
                fixed_data_slots=fixed_slot_matrix,
                full_residual_rows=residual_row_matrix,
                multipliers=group_multipliers,
            )
        )

    return PhysicalAdjointPlan(
        nsub=normal_plan.nsub,
        local_residual_size=local_residual_size,
        decoder_input_size=decoder_input_size,
        fixed_data_sizes=fixed_data_sizes,  # type: ignore[arg-type]
        groups=tuple(groups),
    )


@njit(cache=False, fastmath=False, parallel=False)
def _assemble_eight_term_unit_physical_adjoint_kernel(
    fixed_data: Float64Vector,
    fixed_data_slots: npt.NDArray[np.int32],
    full_residual_rows: npt.NDArray[np.int32],
    residual: Float64Vector,
    physical_adjoint_out: Float64Vector,
) -> None:
    """Evaluate canonical eight-term rows with exact left-to-right sums."""

    for row in range(physical_adjoint_out.size):
        value = (
            fixed_data[fixed_data_slots[0, row]]
            * residual[full_residual_rows[0, row]]
        )
        value += (
            fixed_data[fixed_data_slots[1, row]]
            * residual[full_residual_rows[1, row]]
        )
        value += (
            fixed_data[fixed_data_slots[2, row]]
            * residual[full_residual_rows[2, row]]
        )
        value += (
            fixed_data[fixed_data_slots[3, row]]
            * residual[full_residual_rows[3, row]]
        )
        value += (
            fixed_data[fixed_data_slots[4, row]]
            * residual[full_residual_rows[4, row]]
        )
        value += (
            fixed_data[fixed_data_slots[5, row]]
            * residual[full_residual_rows[5, row]]
        )
        value += (
            fixed_data[fixed_data_slots[6, row]]
            * residual[full_residual_rows[6, row]]
        )
        value += (
            fixed_data[fixed_data_slots[7, row]]
            * residual[full_residual_rows[7, row]]
        )
        physical_adjoint_out[row] = value


@njit(cache=False, fastmath=False, parallel=False)
def _accumulate_unit_physical_adjoint_group_kernel(
    fixed_uu: Float64Vector,
    fixed_uv: Float64Vector,
    fixed_vu: Float64Vector,
    fixed_vv: Float64Vector,
    fixed_block_codes: Int32Vector,
    physical_adjoint_rows: Int32Vector,
    fixed_data_slots: npt.NDArray[np.int32],
    full_residual_rows: npt.NDArray[np.int32],
    residual: Float64Vector,
    scratch: Float64Vector,
    physical_adjoint_out: Float64Vector,
) -> None:
    """Accumulate one unit-multiplier group in canonical per-row order."""

    row_count = physical_adjoint_rows.size
    first_code = fixed_block_codes[0]
    if first_code == 0:
        for row in range(row_count):
            scratch[row] = (
                fixed_uu[fixed_data_slots[0, row]]
                * residual[full_residual_rows[0, row]]
            )
    elif first_code == 1:
        for row in range(row_count):
            scratch[row] = (
                fixed_uv[fixed_data_slots[0, row]]
                * residual[full_residual_rows[0, row]]
            )
    elif first_code == 2:
        for row in range(row_count):
            scratch[row] = (
                fixed_vu[fixed_data_slots[0, row]]
                * residual[full_residual_rows[0, row]]
            )
    else:
        for row in range(row_count):
            scratch[row] = (
                fixed_vv[fixed_data_slots[0, row]]
                * residual[full_residual_rows[0, row]]
            )

    for term in range(1, fixed_block_codes.size):
        block_code = fixed_block_codes[term]
        if block_code == 0:
            for row in range(row_count):
                scratch[row] += (
                    fixed_uu[fixed_data_slots[term, row]]
                    * residual[full_residual_rows[term, row]]
                )
        elif block_code == 1:
            for row in range(row_count):
                scratch[row] += (
                    fixed_uv[fixed_data_slots[term, row]]
                    * residual[full_residual_rows[term, row]]
                )
        elif block_code == 2:
            for row in range(row_count):
                scratch[row] += (
                    fixed_vu[fixed_data_slots[term, row]]
                    * residual[full_residual_rows[term, row]]
                )
        else:
            for row in range(row_count):
                scratch[row] += (
                    fixed_vv[fixed_data_slots[term, row]]
                    * residual[full_residual_rows[term, row]]
                )
    for row in range(row_count):
        physical_adjoint_out[physical_adjoint_rows[row]] = scratch[row]


@njit(cache=False, fastmath=False, parallel=False)
def _accumulate_physical_adjoint_group_kernel(
    fixed_uu: Float64Vector,
    fixed_uv: Float64Vector,
    fixed_vu: Float64Vector,
    fixed_vv: Float64Vector,
    fixed_block_codes: Int32Vector,
    physical_adjoint_rows: Int32Vector,
    fixed_data_slots: npt.NDArray[np.int32],
    full_residual_rows: npt.NDArray[np.int32],
    multipliers: Float64Matrix,
    residual: Float64Vector,
    scratch: Float64Vector,
    physical_adjoint_out: Float64Vector,
) -> None:
    """Accumulate one general-multiplier group in canonical row order."""

    row_count = physical_adjoint_rows.size
    first_code = fixed_block_codes[0]
    if first_code == 0:
        for row in range(row_count):
            scratch[row] = (
                fixed_uu[fixed_data_slots[0, row]]
                * multipliers[0, row]
                * residual[full_residual_rows[0, row]]
            )
    elif first_code == 1:
        for row in range(row_count):
            scratch[row] = (
                fixed_uv[fixed_data_slots[0, row]]
                * multipliers[0, row]
                * residual[full_residual_rows[0, row]]
            )
    elif first_code == 2:
        for row in range(row_count):
            scratch[row] = (
                fixed_vu[fixed_data_slots[0, row]]
                * multipliers[0, row]
                * residual[full_residual_rows[0, row]]
            )
    else:
        for row in range(row_count):
            scratch[row] = (
                fixed_vv[fixed_data_slots[0, row]]
                * multipliers[0, row]
                * residual[full_residual_rows[0, row]]
            )

    for term in range(1, fixed_block_codes.size):
        block_code = fixed_block_codes[term]
        if block_code == 0:
            for row in range(row_count):
                scratch[row] += (
                    fixed_uu[fixed_data_slots[term, row]]
                    * multipliers[term, row]
                    * residual[full_residual_rows[term, row]]
                )
        elif block_code == 1:
            for row in range(row_count):
                scratch[row] += (
                    fixed_uv[fixed_data_slots[term, row]]
                    * multipliers[term, row]
                    * residual[full_residual_rows[term, row]]
                )
        elif block_code == 2:
            for row in range(row_count):
                scratch[row] += (
                    fixed_vu[fixed_data_slots[term, row]]
                    * multipliers[term, row]
                    * residual[full_residual_rows[term, row]]
                )
        else:
            for row in range(row_count):
                scratch[row] += (
                    fixed_vv[fixed_data_slots[term, row]]
                    * multipliers[term, row]
                    * residual[full_residual_rows[term, row]]
                )
    for row in range(row_count):
        physical_adjoint_out[physical_adjoint_rows[row]] = scratch[row]


def accumulate_packed_physical_adjoint(
    *,
    fixed_data: Float64Vector,
    plan: PhysicalAdjointPlan,
    residual: Float64Vector,
    scratch: Float64Vector,
    physical_adjoint_out: npt.NDArray[np.float64],
) -> None:
    """Execute setup-grouped physical-adjoint kernels without recomputation."""

    fixed_block_sizes = tuple(
        plan.nsub * size for size in plan.fixed_data_sizes
    )
    uu_stop = fixed_block_sizes[0]
    uv_stop = uu_stop + fixed_block_sizes[1]
    vu_stop = uv_stop + fixed_block_sizes[2]
    vv_stop = vu_stop + fixed_block_sizes[3]
    if (
        not isinstance(fixed_data, np.ndarray)
        or fixed_data.dtype != np.dtype(np.float64)
        or fixed_data.shape != (vv_stop,)
        or not fixed_data.flags.c_contiguous
    ):
        raise ValueError(
            "fixed_data must be a C-contiguous float64 vector with shape "
            f"({vv_stop},)"
        )
    expected_residual_size = plan.nsub * plan.local_residual_size
    if (
        not isinstance(residual, np.ndarray)
        or residual.dtype != np.dtype(np.float64)
        or residual.shape != (expected_residual_size,)
        or not residual.flags.c_contiguous
    ):
        raise ValueError(
            "residual must be a C-contiguous float64 vector with shape "
            f"({expected_residual_size},)"
        )
    if (
        not isinstance(scratch, np.ndarray)
        or scratch.dtype != np.dtype(np.float64)
        or scratch.ndim != 1
        or scratch.size < plan.max_group_size
        or not scratch.flags.c_contiguous
        or not scratch.flags.writeable
    ):
        raise ValueError(
            "scratch must be a writable C-contiguous float64 vector with at "
            f"least {plan.max_group_size} entries"
        )
    expected_adjoint_shape = (
        2,
        plan.nsub,
        plan.decoder_input_size,
    )
    if (
        not isinstance(physical_adjoint_out, np.ndarray)
        or physical_adjoint_out.dtype != np.dtype(np.float64)
        or physical_adjoint_out.shape != expected_adjoint_shape
        or not physical_adjoint_out.flags.c_contiguous
        or not physical_adjoint_out.flags.writeable
    ):
        raise ValueError(
            "physical_adjoint_out must be a writable C-contiguous float64 "
            f"array with shape {expected_adjoint_shape}"
        )

    adjoint_flat = physical_adjoint_out.reshape(-1)
    canonical_fixed_slots = (
        plan.canonical_eight_term_fixed_data_slots
    )
    if canonical_fixed_slots is not None:
        canonical_residual_rows = (
            plan.canonical_eight_term_residual_rows
        )
        if canonical_residual_rows is None:
            raise RuntimeError(
                "canonical physical-adjoint residual rows are missing"
            )
        _assemble_eight_term_unit_physical_adjoint_kernel(
            fixed_data,
            canonical_fixed_slots,
            canonical_residual_rows,
            residual,
            adjoint_flat,
        )
        return

    fixed_uu_flat = fixed_data[:uu_stop]
    fixed_uv_flat = fixed_data[uu_stop:uv_stop]
    fixed_vu_flat = fixed_data[uv_stop:vu_stop]
    fixed_vv_flat = fixed_data[vu_stop:vv_stop]
    for group in plan.groups:
        if group.unit_multipliers:
            _accumulate_unit_physical_adjoint_group_kernel(
                fixed_uu_flat,
                fixed_uv_flat,
                fixed_vu_flat,
                fixed_vv_flat,
                group.fixed_block_codes,
                group.physical_adjoint_rows,
                group.fixed_data_slots,
                group.full_residual_rows,
                residual,
                scratch,
                adjoint_flat,
            )
        else:
            if group.multipliers is None:
                raise RuntimeError(
                    "general physical-adjoint group requires multipliers"
                )
            _accumulate_physical_adjoint_group_kernel(
                fixed_uu_flat,
                fixed_uv_flat,
                fixed_vu_flat,
                fixed_vv_flat,
                group.fixed_block_codes,
                group.physical_adjoint_rows,
                group.fixed_data_slots,
                group.full_residual_rows,
                group.multipliers,
                residual,
                scratch,
                adjoint_flat,
            )


@njit(cache=False, fastmath=False, parallel=False)
def _accumulate_physical_adjoint_kernel(
    fixed_uu: Float64Vector,
    uu_fixed_data_slots: Int64Vector,
    uu_full_residual_rows: Int64Vector,
    uu_decoder_rows: Int64Vector,
    uu_multipliers: Float64Vector,
    fixed_uv: Float64Vector,
    uv_fixed_data_slots: Int64Vector,
    uv_full_residual_rows: Int64Vector,
    uv_decoder_rows: Int64Vector,
    uv_multipliers: Float64Vector,
    fixed_vu: Float64Vector,
    vu_fixed_data_slots: Int64Vector,
    vu_full_residual_rows: Int64Vector,
    vu_decoder_rows: Int64Vector,
    vu_multipliers: Float64Vector,
    fixed_vv: Float64Vector,
    vv_fixed_data_slots: Int64Vector,
    vv_full_residual_rows: Int64Vector,
    vv_decoder_rows: Int64Vector,
    vv_multipliers: Float64Vector,
    local_residual: Float64Vector,
    u_adjoint_out: Float64Vector,
    v_adjoint_out: Float64Vector,
) -> None:
    """Accumulate ``B_st.T @ r_s`` before applying decoder Jacobians."""

    for entry_index in range(uu_fixed_data_slots.size):
        u_adjoint_out[uu_decoder_rows[entry_index]] += (
            fixed_uu[uu_fixed_data_slots[entry_index]]
            * uu_multipliers[entry_index]
            * local_residual[uu_full_residual_rows[entry_index]]
        )
    for entry_index in range(uv_fixed_data_slots.size):
        v_adjoint_out[uv_decoder_rows[entry_index]] += (
            fixed_uv[uv_fixed_data_slots[entry_index]]
            * uv_multipliers[entry_index]
            * local_residual[uv_full_residual_rows[entry_index]]
        )
    for entry_index in range(vu_fixed_data_slots.size):
        u_adjoint_out[vu_decoder_rows[entry_index]] += (
            fixed_vu[vu_fixed_data_slots[entry_index]]
            * vu_multipliers[entry_index]
            * local_residual[vu_full_residual_rows[entry_index]]
        )
    for entry_index in range(vv_fixed_data_slots.size):
        v_adjoint_out[vv_decoder_rows[entry_index]] += (
            fixed_vv[vv_fixed_data_slots[entry_index]]
            * vv_multipliers[entry_index]
            * local_residual[vv_full_residual_rows[entry_index]]
        )


def accumulate_physical_adjoint(
    *,
    fixed_uu: Float64Vector,
    fixed_uv: Float64Vector,
    fixed_vu: Float64Vector,
    fixed_vv: Float64Vector,
    projection_plan: DirectProjectionSourcePlan,
    local_residual: Float64Vector,
    u_adjoint_out: Float64Vector,
    v_adjoint_out: Float64Vector,
) -> None:
    """Accumulate one setup-validated target/source physical adjoint."""

    uu = projection_plan.uu
    uv = projection_plan.uv
    vu = projection_plan.vu
    vv = projection_plan.vv
    _accumulate_physical_adjoint_kernel(
        fixed_uu,
        uu.fixed_data_slots,
        uu.full_residual_rows,
        uu.decoder_rows,
        uu.multipliers,
        fixed_uv,
        uv.fixed_data_slots,
        uv.full_residual_rows,
        uv.decoder_rows,
        uv.multipliers,
        fixed_vu,
        vu.fixed_data_slots,
        vu.full_residual_rows,
        vu.decoder_rows,
        vu.multipliers,
        fixed_vv,
        vv.fixed_data_slots,
        vv.full_residual_rows,
        vv.decoder_rows,
        vv.multipliers,
        local_residual,
        u_adjoint_out,
        v_adjoint_out,
    )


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


def _index(name: str, value: int, upper: int) -> int:
    result = _nonnegative_int(name, value)
    if result >= upper:
        raise ValueError(f"{name}={result} is outside [0, {upper})")
    return result


def _readonly_int64_vector(name: str, value: npt.ArrayLike) -> Int64Vector:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, got dtype {raw.dtype}")
    if raw.size:
        if int(raw.min()) < 0:
            raise ValueError(f"{name} must contain nonnegative values")
        if int(raw.max()) > np.iinfo(np.int64).max:
            raise ValueError(f"{name} contains a value outside int64 range")
    result = np.array(raw, dtype=np.int64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _readonly_int64_matrix(
    name: str,
    value: npt.ArrayLike,
) -> npt.NDArray[np.int64]:
    raw = np.asarray(value)
    if raw.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, got dtype {raw.dtype}")
    if raw.size:
        if int(raw.min()) < 0:
            raise ValueError(f"{name} must contain nonnegative values")
        if int(raw.max()) > np.iinfo(np.int64).max:
            raise ValueError(f"{name} contains a value outside int64 range")
    result = np.array(raw, dtype=np.int64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _readonly_sparse_index_vector(
    name: str,
    value: npt.ArrayLike,
    *,
    dtype: np.dtype[np.int32] | np.dtype[np.int64],
) -> SparseIndexVector:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, got dtype {raw.dtype}")
    if raw.size:
        if int(raw.min()) < 0:
            raise ValueError(f"{name} must contain nonnegative values")
        if int(raw.max()) > np.iinfo(dtype).max:
            raise ValueError(f"{name} contains a value outside {dtype} range")
    result = np.array(raw, dtype=dtype, order="C", copy=True)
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
        raise ValueError(f"{name} must contain finite values")
    result = np.array(raw, dtype=np.float64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _canonical_slice(name: str, value: slice) -> slice:
    if not isinstance(value, slice):
        raise TypeError(f"{name} must be a slice")
    if value.step not in (None, 1):
        raise ValueError(f"{name} must have unit step")
    if (
        isinstance(value.start, bool)
        or not isinstance(value.start, numbers.Integral)
        or isinstance(value.stop, bool)
        or not isinstance(value.stop, numbers.Integral)
    ):
        raise TypeError(f"{name} must have integer start and stop")
    start = int(value.start)
    stop = int(value.stop)
    if start < 0 or stop <= start:
        raise ValueError(f"{name} must have nonnegative increasing bounds")
    return slice(start, stop)


def _optional_row_positions(
    name: str,
    value: npt.ArrayLike | None,
) -> Int64Vector | None:
    if value is None:
        return None
    result = _readonly_int64_vector(name, value)
    if result.size == 0:
        raise ValueError(f"{name} must be nonempty when supplied")
    if result.size > 1 and np.any(result[1:] <= result[:-1]):
        raise ValueError(f"{name} must be strictly increasing")
    return result


def _normalized_residual_rows(
    name: str,
    value: npt.ArrayLike | None,
    *,
    local_residual_size: int,
) -> Int64Vector | None:
    if value is None:
        return None
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, got dtype {raw.dtype}")
    if raw.size and (
        int(raw.min()) < 0 or int(raw.max()) > np.iinfo(np.int64).max
    ):
        raise ValueError(f"{name} contains a value outside int64 range")
    if (
        isinstance(raw, np.ndarray)
        and raw.dtype == np.int64
        and raw.flags.c_contiguous
        and not raw.flags.writeable
    ):
        rows = raw
    else:
        rows = np.array(raw, dtype=np.int64, order="C", copy=True)
        rows.setflags(write=False)
    if rows.size == 0:
        raise ValueError(f"{name} must be nonempty")
    if int(rows[-1]) >= local_residual_size:
        raise ValueError(f"{name} contains a row outside the local residual")
    if rows.size > 1 and np.any(rows[1:] <= rows[:-1]):
        raise ValueError(f"{name} must be strictly increasing")
    if rows.size == local_residual_size and np.array_equal(
        rows,
        np.arange(local_residual_size, dtype=np.int64),
    ):
        return None
    return rows


def _block_pair(
    name: str,
    value: object,
    *,
    nsub: int,
    require_upper: bool,
) -> BlockPair:
    try:
        pair_values = tuple(value)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a two-integer pair") from error
    if len(pair_values) != 2:
        raise TypeError(f"{name} must be a two-integer pair")
    sid_a = _index(f"{name}[0]", pair_values[0], nsub)
    sid_b = _index(f"{name}[1]", pair_values[1], nsub)
    if require_upper and sid_a > sid_b:
        raise ValueError(f"{name} must be upper triangular")
    return sid_a, sid_b


def _block_pairs(
    name: str,
    values: object,
    *,
    nsub: int,
    require_upper: bool,
) -> tuple[BlockPair, ...]:
    try:
        raw_pairs = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise TypeError(f"{name} must be a sequence of block pairs") from error
    return tuple(
        _block_pair(
            f"{name}[{index}]",
            pair,
            nsub=nsub,
            require_upper=require_upper,
        )
        for index, pair in enumerate(raw_pairs)
    )


def _validated_lower_csc_structure(
    *,
    raw_indptr: SparseIndexVector,
    raw_indices: SparseIndexVector,
    raw_block_column_starts: npt.NDArray[np.int64],
    nsub: int,
    block_size: int,
    total_size: int,
    upper_pairs: tuple[BlockPair, ...],
    diagonal_slots: Int64Vector,
    upper_pair_array: npt.NDArray[np.int64],
    expected_lower_nnz: int,
    lower_index_dtype: np.dtype[np.int32] | np.dtype[np.int64],
) -> tuple[
    SparseIndexVector,
    SparseIndexVector,
    npt.NDArray[np.int64],
]:
    """Validate and freeze one complete lower-CSC structural triple."""

    lower_indptr = _readonly_sparse_index_vector(
        "lower_csc_indptr",
        raw_indptr,
        dtype=lower_index_dtype,
    )
    if lower_indptr.shape != (total_size + 1,):
        raise ValueError(
            f"lower_csc_indptr must have shape ({total_size + 1},)"
        )
    if lower_indptr[0] != 0 or np.any(
        lower_indptr[1:] <= lower_indptr[:-1]
    ):
        raise ValueError(
            "lower_csc_indptr must start at zero and be strictly increasing"
        )
    for sid in range(nsub):
        upper_start = int(diagonal_slots[sid])
        upper_stop = (
            int(diagonal_slots[sid + 1])
            if sid + 1 < nsub
            else len(upper_pairs)
        )
        upper_block_count = upper_stop - upper_start
        off_diagonal_count = upper_block_count - 1
        column_start = sid * block_size
        expected_counts = (
            np.arange(block_size, 0, -1, dtype=np.int64)
            + off_diagonal_count * block_size
        )
        actual_counts = np.diff(
            lower_indptr[column_start : column_start + block_size + 1]
        )
        if not np.array_equal(actual_counts, expected_counts):
            raise ValueError(
                "lower_csc_indptr does not match the upper block graph"
            )
    if int(lower_indptr[-1]) != expected_lower_nnz:
        raise ValueError(
            "lower_csc_indptr[-1] does not equal scalar lower nnz"
        )

    lower_indices = _readonly_sparse_index_vector(
        "lower_csc_indices",
        raw_indices,
        dtype=lower_index_dtype,
    )
    if lower_indices.shape != (expected_lower_nnz,):
        raise ValueError(
            "lower_csc_indices must contain exactly lower_csc_nnz entries"
        )
    if lower_indices.size and int(lower_indices[-1]) >= total_size:
        raise ValueError("lower CSC row index lies outside matrix shape")

    lower_block_column_starts = _readonly_int64_matrix(
        "lower_csc_block_column_starts",
        raw_block_column_starts,
    )
    expected_start_shape = (len(upper_pairs), block_size)
    if lower_block_column_starts.shape != expected_start_shape:
        raise ValueError(
            "lower_csc_block_column_starts must have shape "
            f"{expected_start_shape}"
        )
    for sid in range(nsub):
        upper_start = int(diagonal_slots[sid])
        upper_stop = (
            int(diagonal_slots[sid + 1])
            if sid + 1 < nsub
            else len(upper_pairs)
        )
        scalar_row_offset = sid * block_size
        for local_column in range(block_size):
            scalar_column = scalar_row_offset + local_column
            output_start = int(lower_indptr[scalar_column])
            if (
                int(lower_block_column_starts[upper_start, local_column])
                != output_start
            ):
                raise ValueError(
                    "diagonal lower CSC block-column start is inconsistent"
                )
            diagonal_count = block_size - local_column
            output_stop = output_start + diagonal_count
            expected_diagonal_rows = np.arange(
                scalar_row_offset + local_column,
                scalar_row_offset + block_size,
                dtype=lower_index_dtype,
            )
            if not np.array_equal(
                lower_indices[output_start:output_stop],
                expected_diagonal_rows,
            ):
                raise ValueError(
                    "lower CSC diagonal indices do not match the block graph"
                )

            for upper_slot in range(upper_start + 1, upper_stop):
                if (
                    int(
                        lower_block_column_starts[
                            upper_slot,
                            local_column,
                        ]
                    )
                    != output_stop
                ):
                    raise ValueError(
                        "off-diagonal lower CSC block-column start is "
                        "inconsistent"
                    )
                lower_block_sid = int(upper_pair_array[upper_slot, 1])
                block_output_stop = output_stop + block_size
                expected_block_rows = np.arange(
                    lower_block_sid * block_size,
                    (lower_block_sid + 1) * block_size,
                    dtype=lower_index_dtype,
                )
                if not np.array_equal(
                    lower_indices[output_stop:block_output_stop],
                    expected_block_rows,
                ):
                    raise ValueError(
                        "lower CSC off-diagonal indices do not match the "
                        "block graph"
                    )
                output_stop = block_output_stop

            if output_stop != int(lower_indptr[scalar_column + 1]):
                raise ValueError(
                    "lower CSC block-column starts do not fill the static "
                    "column"
                )

    return lower_indptr, lower_indices, lower_block_column_starts


@dataclass(frozen=True)
class NormalEquationBlockPlan:
    """Static support-aware plan for direct local normal-equation assembly."""

    nsub: int
    block_size: int
    local_residual_size: int
    upper_block_pairs: tuple[BlockPair, ...]
    target_active_source_sids: tuple[Int64Vector, ...]
    target_source_residual_rows: tuple[
        tuple[Int64Vector | None, ...], ...
    ]
    target_source_projection_plans: tuple[
        tuple[DirectProjectionSourcePlan, ...], ...
    ]
    target_normal_contributions: tuple[
        tuple[NormalBlockContributionPlan, ...], ...
    ]
    diagonal_block_slots: Int64Vector
    upper_block_pair_array: npt.NDArray[np.int64]
    lower_csc_indptr: SparseIndexVector | None
    lower_csc_indices: SparseIndexVector | None
    lower_csc_block_column_starts: npt.NDArray[np.int64] | None
    full_block_indptr: Int64Vector
    full_block_indices: Int64Vector
    upper_to_full_slots: Int64Vector
    upper_to_mirror_slots: Int64Vector
    total_size: int = field(init=False)

    def __post_init__(self) -> None:
        nsub = _positive_int("nsub", self.nsub)
        block_size = _positive_int("block_size", self.block_size)
        local_residual_size = _positive_int(
            "local_residual_size", self.local_residual_size
        )
        if nsub > np.iinfo(np.int64).max // block_size:
            raise ValueError("total reduced size is outside int64 range")
        total_size = nsub * block_size

        upper_pairs = _block_pairs(
            "upper_block_pairs",
            self.upper_block_pairs,
            nsub=nsub,
            require_upper=True,
        )
        if not upper_pairs:
            raise ValueError("upper_block_pairs must be nonempty")
        if upper_pairs != tuple(sorted(set(upper_pairs))):
            raise ValueError(
                "upper_block_pairs must be unique and lexicographically sorted"
            )
        pair_to_slot = {pair: slot for slot, pair in enumerate(upper_pairs)}
        for sid in range(nsub):
            if (sid, sid) not in pair_to_slot:
                raise ValueError("every diagonal block pair must exist")

        try:
            active_sequences = tuple(self.target_active_source_sids)
            support_sequences = tuple(self.target_source_residual_rows)
            projection_sequences = tuple(self.target_source_projection_plans)
            contribution_sequences = tuple(self.target_normal_contributions)
        except TypeError as error:
            raise TypeError("target plan fields must be sequences") from error
        if not (
            len(active_sequences)
            == len(support_sequences)
            == len(projection_sequences)
            == len(contribution_sequences)
            == nsub
        ):
            raise ValueError("target plan fields must contain one entry per target")

        active_by_target: list[Int64Vector] = []
        supports_by_target: list[tuple[Int64Vector | None, ...]] = []
        projections_by_target: list[tuple[DirectProjectionSourcePlan, ...]] = []
        contributions_by_target: list[
            tuple[NormalBlockContributionPlan, ...]
        ] = []
        contributed_pairs: set[BlockPair] = set()
        for target_sid, (
            active_raw,
            supports_raw,
            projections_raw,
            contributions_raw,
        ) in enumerate(
            zip(
                active_sequences,
                support_sequences,
                projection_sequences,
                contribution_sequences,
                strict=True,
            )
        ):
            active = _readonly_int64_vector(
                f"target_active_source_sids[{target_sid}]",
                active_raw,
            )
            if active.size == 0:
                raise ValueError("every target must have an active source")
            if int(active[-1]) >= nsub:
                raise ValueError("active source sid lies outside nsub")
            if active.size > 1 and np.any(active[1:] <= active[:-1]):
                raise ValueError(
                    "target active source sids must be strictly increasing"
                )
            if target_sid not in active:
                raise ValueError("every target must include its self source")

            try:
                raw_supports = tuple(supports_raw)
                projections = tuple(projections_raw)
                contributions = tuple(contributions_raw)
            except TypeError as error:
                raise TypeError(
                    "target support and contribution entries must be sequences"
                ) from error
            if len(raw_supports) != active.size or len(projections) != active.size:
                raise ValueError(
                    "target source support/projection counts must match active sources"
                )
            supports = tuple(
                _normalized_residual_rows(
                    f"target_source_residual_rows[{target_sid}][{source_index}]",
                    rows,
                    local_residual_size=local_residual_size,
                )
                for source_index, rows in enumerate(raw_supports)
            )
            normalized_projections: list[DirectProjectionSourcePlan] = []
            for source_index, (rows, projection) in enumerate(
                zip(supports, projections, strict=True)
            ):
                if not isinstance(projection, DirectProjectionSourcePlan):
                    raise TypeError(
                        "target source projections must contain direct plans"
                    )
                if projection.source_sid != int(active[source_index]):
                    raise ValueError(
                        "target source projection sid must match active-source order"
                    )
                expected_row_count = (
                    local_residual_size if rows is None else int(rows.size)
                )
                if projection.compact_row_count != expected_row_count:
                    raise ValueError(
                        "direct projection compact rows must match source support"
                    )
                if projection.block_size != block_size:
                    raise ValueError(
                        "direct projection block size must match normal block size"
                    )
                normalized_projections.append(projection)

            expected_index_pairs: list[tuple[int, int]] = []
            expected_alignments: list[
                tuple[Int64Vector | None, Int64Vector | None]
            ] = []
            for source_t_index, source_q_index in combinations_with_replacement(
                range(active.size),
                2,
            ):
                alignment = _intersection_positions(
                    supports[source_t_index],
                    supports[source_q_index],
                    local_residual_size=local_residual_size,
                )
                if alignment is None:
                    continue
                expected_index_pairs.append((source_t_index, source_q_index))
                expected_alignments.append(alignment)

            actual_index_pairs: list[tuple[int, int]] = []
            normalized_contributions: list[NormalBlockContributionPlan] = []
            if len(contributions) != len(expected_index_pairs):
                raise ValueError(
                    "target normal contributions must contain every and only "
                    "nonempty source-support intersection"
                )
            for contribution, expected_pair, alignment in zip(
                contributions,
                expected_index_pairs,
                expected_alignments,
                strict=True,
            ):
                if not isinstance(contribution, NormalBlockContributionPlan):
                    raise TypeError(
                        "target normal contributions must contain "
                        "NormalBlockContributionPlan values"
                    )
                actual_pair = (
                    contribution.source_t_index,
                    contribution.source_q_index,
                )
                if actual_pair != expected_pair:
                    raise ValueError(
                        "target normal contributions must follow source-index "
                        "lexicographic upper order"
                    )
                expected_t_positions, expected_q_positions = alignment
                for name, actual_positions, expected_positions in (
                    (
                        "t_row_positions",
                        contribution.t_row_positions,
                        expected_t_positions,
                    ),
                    (
                        "q_row_positions",
                        contribution.q_row_positions,
                        expected_q_positions,
                    ),
                ):
                    if (actual_positions is None) != (expected_positions is None):
                        raise ValueError(
                            f"target contribution {name} does not match support "
                            "intersection"
                        )
                    if actual_positions is not None and not np.array_equal(
                        actual_positions,
                        expected_positions,
                    ):
                        raise ValueError(
                            f"target contribution {name} does not match support "
                            "intersection"
                        )

                source_t_sid = int(active[contribution.source_t_index])
                source_q_sid = int(active[contribution.source_q_index])
                pair = (source_t_sid, source_q_sid)
                if contribution.block_slot >= len(upper_pairs):
                    raise ValueError(
                        "target contribution block slot lies outside upper storage"
                    )
                if upper_pairs[contribution.block_slot] != pair:
                    raise ValueError(
                        "target contribution block slot refers to the wrong pair"
                    )
                actual_index_pairs.append(actual_pair)
                normalized_contributions.append(contribution)
                contributed_pairs.add(pair)

            if actual_index_pairs != expected_index_pairs:
                raise ValueError(
                    "target normal contribution order does not match support plan"
                )
            active_by_target.append(active)
            supports_by_target.append(supports)
            projections_by_target.append(tuple(normalized_projections))
            contributions_by_target.append(tuple(normalized_contributions))

        if contributed_pairs != set(upper_pairs):
            raise ValueError(
                "upper_block_pairs must exactly equal the nonempty "
                "target-contributed graph"
            )

        diagonal_slots = _readonly_int64_vector(
            "diagonal_block_slots",
            self.diagonal_block_slots,
        )
        if diagonal_slots.shape != (nsub,):
            raise ValueError(
                f"diagonal_block_slots must have shape ({nsub},)"
            )
        for sid, slot in enumerate(diagonal_slots):
            if int(slot) >= len(upper_pairs) or upper_pairs[int(slot)] != (sid, sid):
                raise ValueError("diagonal block slot does not map to (sid, sid)")

        upper_pair_array = _readonly_int64_matrix(
            "upper_block_pair_array",
            self.upper_block_pair_array,
        )
        expected_upper_pair_array = np.asarray(upper_pairs, dtype=np.int64)
        if upper_pair_array.shape != (len(upper_pairs), 2):
            raise ValueError(
                "upper_block_pair_array must have shape "
                f"({len(upper_pairs)}, 2)"
            )
        if not np.array_equal(upper_pair_array, expected_upper_pair_array):
            raise ValueError(
                "upper_block_pair_array must match upper_block_pairs"
            )

        expected_lower_nnz = (
            (len(upper_pairs) - nsub) * block_size**2
            + nsub * block_size * (block_size + 1) // 2
        )
        if expected_lower_nnz > np.iinfo(np.int64).max:
            raise ValueError("scalar lower CSC nnz is outside int64 range")
        lower_index_dtype = np.dtype(
            np.int32
            if max(total_size, expected_lower_nnz) <= np.iinfo(np.int32).max
            else np.int64
        )
        raw_lower_indptr = self.lower_csc_indptr
        raw_lower_indices = self.lower_csc_indices
        raw_lower_block_column_starts = self.lower_csc_block_column_starts
        lower_field_count = sum(
            value is not None
            for value in (
                raw_lower_indptr,
                raw_lower_indices,
                raw_lower_block_column_starts,
            )
        )
        if lower_field_count == 0:
            lower_indptr: SparseIndexVector | None = None
            lower_indices: SparseIndexVector | None = None
            lower_block_column_starts: npt.NDArray[np.int64] | None = None
        elif lower_field_count != 3:
            raise ValueError(
                "lower CSC structural fields must be all present or all absent"
            )
        else:
            assert raw_lower_indptr is not None
            assert raw_lower_indices is not None
            assert raw_lower_block_column_starts is not None
            (
                lower_indptr,
                lower_indices,
                lower_block_column_starts,
            ) = _validated_lower_csc_structure(
                raw_indptr=raw_lower_indptr,
                raw_indices=raw_lower_indices,
                raw_block_column_starts=raw_lower_block_column_starts,
                nsub=nsub,
                block_size=block_size,
                total_size=total_size,
                upper_pairs=upper_pairs,
                diagonal_slots=diagonal_slots,
                upper_pair_array=upper_pair_array,
                expected_lower_nnz=expected_lower_nnz,
                lower_index_dtype=lower_index_dtype,
            )

        full_indptr = _readonly_int64_vector(
            "full_block_indptr",
            self.full_block_indptr,
        )
        full_indices = _readonly_int64_vector(
            "full_block_indices",
            self.full_block_indices,
        )
        if full_indptr.shape != (nsub + 1,):
            raise ValueError(f"full_block_indptr must have shape ({nsub + 1},)")
        if full_indptr[0] != 0 or np.any(full_indptr[1:] < full_indptr[:-1]):
            raise ValueError(
                "full_block_indptr must start at zero and be nondecreasing"
            )
        if int(full_indptr[-1]) != full_indices.size:
            raise ValueError("full_block_indptr[-1] must equal index count")
        if full_indices.size == 0 or int(full_indices.max()) >= nsub:
            raise ValueError("full block column index lies outside nsub")
        row_widths = np.diff(full_indptr)
        full_rows = np.repeat(np.arange(nsub, dtype=np.int64), row_widths)
        actual_full_pairs = tuple(
            (int(row), int(column))
            for row, column in zip(full_rows, full_indices, strict=True)
        )
        for row in range(nsub):
            columns = full_indices[full_indptr[row] : full_indptr[row + 1]]
            if columns.size > 1 and np.any(columns[1:] <= columns[:-1]):
                raise ValueError(
                    "full block columns must be strictly increasing within rows"
                )
        expected_full_pairs = tuple(
            sorted(
                set(upper_pairs)
                | {(sid_b, sid_a) for sid_a, sid_b in upper_pairs}
            )
        )
        if actual_full_pairs != expected_full_pairs:
            raise ValueError(
                "full block-row structure must be the symmetric upper-pair closure"
            )

        upper_to_full = _readonly_int64_vector(
            "upper_to_full_slots",
            self.upper_to_full_slots,
        )
        upper_to_mirror = _readonly_int64_vector(
            "upper_to_mirror_slots",
            self.upper_to_mirror_slots,
        )
        expected_mapping_shape = (len(upper_pairs),)
        if (
            upper_to_full.shape != expected_mapping_shape
            or upper_to_mirror.shape != expected_mapping_shape
        ):
            raise ValueError(
                "upper-to-full mapping arrays must match upper block count"
            )
        if (
            int(upper_to_full.max()) >= len(actual_full_pairs)
            or int(upper_to_mirror.max()) >= len(actual_full_pairs)
        ):
            raise ValueError("upper-to-full mapping contains an invalid slot")
        for upper_slot, (sid_a, sid_b) in enumerate(upper_pairs):
            if actual_full_pairs[int(upper_to_full[upper_slot])] != (sid_a, sid_b):
                raise ValueError("upper block mapping refers to the wrong full slot")
            if actual_full_pairs[int(upper_to_mirror[upper_slot])] != (sid_b, sid_a):
                raise ValueError("mirror block mapping refers to the wrong full slot")
        covered_full_slots = set(int(slot) for slot in upper_to_full)
        covered_full_slots.update(int(slot) for slot in upper_to_mirror)
        if covered_full_slots != set(range(len(actual_full_pairs))):
            raise ValueError("upper and mirror mappings must cover full block storage")

        object.__setattr__(self, "nsub", nsub)
        object.__setattr__(self, "block_size", block_size)
        object.__setattr__(self, "local_residual_size", local_residual_size)
        object.__setattr__(self, "total_size", total_size)
        object.__setattr__(self, "upper_block_pairs", upper_pairs)
        object.__setattr__(
            self,
            "target_active_source_sids",
            tuple(active_by_target),
        )
        object.__setattr__(
            self,
            "target_source_residual_rows",
            tuple(supports_by_target),
        )
        object.__setattr__(
            self,
            "target_source_projection_plans",
            tuple(projections_by_target),
        )
        object.__setattr__(
            self,
            "target_normal_contributions",
            tuple(contributions_by_target),
        )
        object.__setattr__(self, "diagonal_block_slots", diagonal_slots)
        object.__setattr__(self, "upper_block_pair_array", upper_pair_array)
        object.__setattr__(self, "lower_csc_indptr", lower_indptr)
        object.__setattr__(self, "lower_csc_indices", lower_indices)
        object.__setattr__(
            self,
            "lower_csc_block_column_starts",
            lower_block_column_starts,
        )
        object.__setattr__(self, "full_block_indptr", full_indptr)
        object.__setattr__(self, "full_block_indices", full_indices)
        object.__setattr__(self, "upper_to_full_slots", upper_to_full)
        object.__setattr__(self, "upper_to_mirror_slots", upper_to_mirror)

    @property
    def shape(self) -> tuple[int, int]:
        return self.total_size, self.total_size

    @property
    def upper_block_count(self) -> int:
        return len(self.upper_block_pairs)

    @property
    def full_block_count(self) -> int:
        return int(self.full_block_indices.size)

    @property
    def lower_csc_nnz(self) -> int:
        off_diagonal_blocks = self.upper_block_count - self.nsub
        return int(
            off_diagonal_blocks * self.block_size**2
            + self.nsub
            * self.block_size
            * (self.block_size + 1)
            // 2
        )

    @property
    def max_active_source_count(self) -> int:
        return max(int(sids.size) for sids in self.target_active_source_sids)

    @property
    def max_target_pair_count(self) -> int:
        return max(
            len(contributions)
            for contributions in self.target_normal_contributions
        )

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "nsub": self.nsub,
            "block_size": self.block_size,
            "local_residual_size": self.local_residual_size,
            "total_size": self.total_size,
            "shape": list(self.shape),
            "upper_block_pairs": [list(pair) for pair in self.upper_block_pairs],
            "upper_block_count": self.upper_block_count,
            "target_active_source_sids_sha256": [
                sha256_array(sids) for sids in self.target_active_source_sids
            ],
            "target_source_residual_rows_sha256": [
                [
                    "all" if rows is None else sha256_array(rows)
                    for rows in supports
                ]
                for supports in self.target_source_residual_rows
            ],
            "target_source_projection_plans_sha256": [
                [projection.pattern_hash() for projection in projections]
                for projections in self.target_source_projection_plans
            ],
            "target_normal_contributions": [
                [
                    {
                        "source_t_index": contribution.source_t_index,
                        "source_q_index": contribution.source_q_index,
                        "t_row_positions_sha256": (
                            "all_compact_rows"
                            if contribution.t_row_positions is None
                            else sha256_array(contribution.t_row_positions)
                        ),
                        "q_row_positions_sha256": (
                            "all_compact_rows"
                            if contribution.q_row_positions is None
                            else sha256_array(contribution.q_row_positions)
                        ),
                        "block_slot": contribution.block_slot,
                    }
                    for contribution in contributions
                ]
                for contributions in self.target_normal_contributions
            ],
            "diagonal_block_slots_sha256": sha256_array(
                self.diagonal_block_slots
            ),
            "upper_block_pair_array_sha256": sha256_array(
                self.upper_block_pair_array
            ),
            # Optional CSC materialization is derived from this block graph and
            # therefore must not change the mathematical pattern hash.
            "lower_csc_index_dtype": (
                "int32"
                if max(self.total_size, self.lower_csc_nnz)
                <= np.iinfo(np.int32).max
                else "int64"
            ),
            "lower_csc_nnz": self.lower_csc_nnz,
            "full_block_indptr_sha256": sha256_array(self.full_block_indptr),
            "full_block_indices_sha256": sha256_array(self.full_block_indices),
            "upper_to_full_slots_sha256": sha256_array(
                self.upper_to_full_slots
            ),
            "upper_to_mirror_slots_sha256": sha256_array(
                self.upper_to_mirror_slots
            ),
            "full_block_count": self.full_block_count,
            "block_graph_source": "structural_A_st_row_intersections",
            "target_order": "ascending_target_sid",
            "source_order": "ascending_source_sid",
            "upper_pair_order": "lexicographic",
            "sparse_finalization": "static_symmetric_BSR_then_requested_format",
            "lower_csc_finalization": (
                "precomputed_structure_sequential_numeric_fill"
            ),
        }

    def pattern_hash(self) -> str:
        """Return a deterministic hash of the complete static block pattern."""

        return stable_json_hash(self._canonical_payload())

    def to_canonical_dict(self) -> dict[str, object]:
        result = self._canonical_payload()
        lower_indptr = self.lower_csc_indptr
        lower_indices = self.lower_csc_indices
        lower_block_column_starts = self.lower_csc_block_column_starts
        result["lower_csc_structure_prepared"] = lower_indptr is not None
        if lower_indptr is not None:
            if lower_indices is None or lower_block_column_starts is None:
                raise RuntimeError(
                    "validated lower CSC structure is internally incomplete"
                )
            result["lower_csc_indptr_sha256"] = sha256_array(lower_indptr)
            result["lower_csc_indices_sha256"] = sha256_array(lower_indices)
            result["lower_csc_block_column_starts_sha256"] = sha256_array(
                lower_block_column_starts
            )
        else:
            result["lower_csc_indptr_sha256"] = None
            result["lower_csc_indices_sha256"] = None
            result["lower_csc_block_column_starts_sha256"] = None
        result["pattern_sha256"] = self.pattern_hash()
        return result


def build_normal_equation_block_plan(
    reduced_cross_plans: Sequence[ReducedTargetCrossPlan],
    reduced_layout: ReducedLayout,
    jacobian_structure: CrossJacobianStructure,
    *,
    prepare_lower_csc: bool = True,
) -> NormalEquationBlockPlan:
    """Build static compact ``A_st`` supports and their nonempty Gram graph."""

    if not isinstance(reduced_layout, ReducedLayout):
        raise TypeError("reduced_layout must be ReducedLayout")
    try:
        target_plans = tuple(reduced_cross_plans)
    except TypeError as error:
        raise TypeError("reduced_cross_plans must be a sequence") from error
    if not target_plans:
        raise ValueError("reduced_cross_plans must be nonempty")
    if len(target_plans) != reduced_layout.nsub:
        raise ValueError(
            "target plan count must equal reduced_layout.nsub"
        )
    if reduced_layout.local_size <= 0:
        raise ValueError("reduced_layout.local_size must be positive")
    if not isinstance(jacobian_structure, CrossJacobianStructure):
        raise TypeError("jacobian_structure must be CrossJacobianStructure")
    if not isinstance(prepare_lower_csc, bool):
        raise TypeError("prepare_lower_csc must be bool")

    active_by_target: list[Int64Vector] = []
    supports_by_target: list[tuple[Int64Vector | None, ...]] = []
    projections_by_target: list[tuple[DirectProjectionSourcePlan, ...]] = []
    raw_contributions_by_target: list[
        tuple[
            tuple[
                int,
                int,
                Int64Vector | None,
                Int64Vector | None,
            ],
            ...,
        ]
    ] = []
    all_upper_pairs: set[BlockPair] = set()
    for target_sid, target_plan in enumerate(target_plans):
        if not isinstance(target_plan, ReducedTargetCrossPlan):
            raise TypeError(
                "reduced_cross_plans must contain ReducedTargetCrossPlan values"
            )
        if target_plan.target_sid != target_sid:
            raise ValueError(
                "target plans must be ordered by ascending target sid"
            )
        active = np.asarray(target_plan.active_source_sids)
        if active.ndim != 1 or active.dtype.kind not in "iu":
            raise TypeError(
                "active source sids must be a one-dimensional integer array"
            )
        if active.size == 0:
            raise ValueError("every target plan must have an active source")
        if int(active.min()) < 0 or int(active.max()) >= reduced_layout.nsub:
            raise ValueError("active source sid lies outside reduced_layout.nsub")
        if active.size > 1 and np.any(active[1:] <= active[:-1]):
            raise ValueError("active source sids must be strictly increasing")
        normalized_active = np.ascontiguousarray(active, dtype=np.int64)
        active_source_values = tuple(int(sid) for sid in normalized_active)
        source_sids = tuple(source.source_sid for source in target_plan.sources)
        if source_sids != active_source_values:
            raise ValueError("active source sids must match the target source plans")
        for source in target_plan.sources:
            if source.source_sid >= reduced_layout.nsub:
                raise ValueError("source sid lies outside reduced_layout.nsub")
            if source.reduced_state_slice != reduced_layout.state_slice(
                source.source_sid
            ):
                raise ValueError(
                    "source reduced state slice does not match reduced_layout"
                )
            if source.reduced_u_slice != reduced_layout.u_slice(source.source_sid):
                raise ValueError(
                    "source reduced u slice does not match reduced_layout"
                )
            if source.reduced_v_slice != reduced_layout.v_slice(source.source_sid):
                raise ValueError(
                    "source reduced v slice does not match reduced_layout"
                )
        expected_jacobian_shape = (target_plan.N_local, target_plan.cross_size)
        if jacobian_structure.shape != expected_jacobian_shape:
            raise ValueError(
                "jacobian_structure shape must match every target cross plan"
            )

        source_supports_list: list[Int64Vector | None] = []
        source_projections: list[DirectProjectionSourcePlan] = []
        for source in target_plan.sources:
            support, projection = _build_direct_projection_source_plan(
                source,
                jacobian_structure,
                reduced_layout=reduced_layout,
            )
            source_supports_list.append(support)
            source_projections.append(projection)
        source_supports = tuple(source_supports_list)
        raw_contributions: list[
            tuple[
                int,
                int,
                Int64Vector | None,
                Int64Vector | None,
            ]
        ] = []
        for source_t_index, source_q_index in combinations_with_replacement(
            range(len(target_plan.sources)),
            2,
        ):
            alignment = _intersection_positions(
                source_supports[source_t_index],
                source_supports[source_q_index],
                local_residual_size=2 * target_plan.N_local,
            )
            if alignment is None:
                continue
            t_positions, q_positions = alignment
            raw_contributions.append(
                (
                    source_t_index,
                    source_q_index,
                    t_positions,
                    q_positions,
                )
            )
            all_upper_pairs.add(
                (
                    active_source_values[source_t_index],
                    active_source_values[source_q_index],
                )
            )
        active_by_target.append(normalized_active)
        supports_by_target.append(source_supports)
        projections_by_target.append(tuple(source_projections))
        raw_contributions_by_target.append(tuple(raw_contributions))

    upper_pairs = tuple(sorted(all_upper_pairs))
    pair_to_upper_slot = {
        pair: slot for slot, pair in enumerate(upper_pairs)
    }
    contributions_by_target: list[tuple[NormalBlockContributionPlan, ...]] = []
    for active, raw_contributions in zip(
        active_by_target,
        raw_contributions_by_target,
        strict=True,
    ):
        contributions: list[NormalBlockContributionPlan] = []
        for (
            source_t_index,
            source_q_index,
            t_positions,
            q_positions,
        ) in raw_contributions:
            pair = (
                int(active[source_t_index]),
                int(active[source_q_index]),
            )
            contributions.append(
                NormalBlockContributionPlan(
                    source_t_index=source_t_index,
                    source_q_index=source_q_index,
                    t_row_positions=t_positions,
                    q_row_positions=q_positions,
                    block_slot=pair_to_upper_slot[pair],
                )
            )
        contributions_by_target.append(tuple(contributions))
    diagonal_slots = np.asarray(
        [pair_to_upper_slot[(sid, sid)] for sid in range(reduced_layout.nsub)],
        dtype=np.int64,
    )

    block_size = reduced_layout.local_size
    total_size = reduced_layout.size
    upper_pair_array = np.asarray(upper_pairs, dtype=np.int64)
    lower_csc_nnz = (
        (len(upper_pairs) - reduced_layout.nsub) * block_size**2
        + reduced_layout.nsub * block_size * (block_size + 1) // 2
    )
    if lower_csc_nnz > np.iinfo(np.int64).max:
        raise ValueError("scalar lower CSC nnz is outside int64 range")
    lower_index_dtype = (
        np.int32
        if max(total_size, lower_csc_nnz) <= np.iinfo(np.int32).max
        else np.int64
    )
    lower_csc_indptr: SparseIndexVector | None = None
    lower_csc_indices: SparseIndexVector | None = None
    lower_csc_block_column_starts: npt.NDArray[np.int64] | None = None
    if prepare_lower_csc:
        lower_csc_indptr = np.empty(
            total_size + 1,
            dtype=lower_index_dtype,
        )
        lower_csc_indices = np.empty(
            lower_csc_nnz,
            dtype=lower_index_dtype,
        )
        lower_csc_block_column_starts = np.empty(
            (len(upper_pairs), block_size),
            dtype=np.int64,
        )
        local_row_offsets = np.arange(block_size, dtype=lower_index_dtype)
        lower_csc_indptr[0] = 0
        scalar_column = 0
        scalar_nnz = 0
        for sid in range(reduced_layout.nsub):
            upper_start = int(diagonal_slots[sid])
            upper_stop = (
                int(diagonal_slots[sid + 1])
                if sid + 1 < reduced_layout.nsub
                else len(upper_pairs)
            )
            scalar_row_offset = sid * block_size
            for local_column in range(block_size):
                lower_csc_block_column_starts[
                    upper_start,
                    local_column,
                ] = scalar_nnz
                diagonal_count = block_size - local_column
                diagonal_stop = scalar_nnz + diagonal_count
                lower_csc_indices[scalar_nnz:diagonal_stop] = (
                    scalar_row_offset + local_row_offsets[local_column:]
                )
                scalar_nnz = diagonal_stop

                for upper_slot in range(upper_start + 1, upper_stop):
                    lower_csc_block_column_starts[
                        upper_slot,
                        local_column,
                    ] = scalar_nnz
                    lower_block_sid = int(upper_pair_array[upper_slot, 1])
                    block_stop = scalar_nnz + block_size
                    lower_csc_indices[scalar_nnz:block_stop] = (
                        lower_block_sid * block_size + local_row_offsets
                    )
                    scalar_nnz = block_stop

                scalar_column += 1
                lower_csc_indptr[scalar_column] = scalar_nnz
        if scalar_nnz != lower_csc_nnz:
            raise RuntimeError("lower CSC setup did not fill its static structure")

    full_pairs = tuple(
        sorted(
            set(upper_pairs)
            | {(sid_b, sid_a) for sid_a, sid_b in upper_pairs}
        )
    )
    full_rows = np.asarray([pair[0] for pair in full_pairs], dtype=np.int64)
    full_columns = np.asarray([pair[1] for pair in full_pairs], dtype=np.int64)
    row_counts = np.bincount(full_rows, minlength=reduced_layout.nsub)
    full_indptr = np.empty(reduced_layout.nsub + 1, dtype=np.int64)
    full_indptr[0] = 0
    np.cumsum(row_counts, dtype=np.int64, out=full_indptr[1:])
    full_pair_to_slot = {pair: slot for slot, pair in enumerate(full_pairs)}
    upper_to_full = np.asarray(
        [full_pair_to_slot[pair] for pair in upper_pairs],
        dtype=np.int64,
    )
    upper_to_mirror = np.asarray(
        [full_pair_to_slot[(pair[1], pair[0])] for pair in upper_pairs],
        dtype=np.int64,
    )

    return NormalEquationBlockPlan(
        nsub=reduced_layout.nsub,
        block_size=reduced_layout.local_size,
        local_residual_size=2 * target_plans[0].N_local,
        upper_block_pairs=upper_pairs,
        target_active_source_sids=tuple(active_by_target),
        target_source_residual_rows=tuple(supports_by_target),
        target_source_projection_plans=tuple(projections_by_target),
        target_normal_contributions=tuple(contributions_by_target),
        diagonal_block_slots=diagonal_slots,
        upper_block_pair_array=upper_pair_array,
        lower_csc_indptr=lower_csc_indptr,
        lower_csc_indices=lower_csc_indices,
        lower_csc_block_column_starts=lower_csc_block_column_starts,
        full_block_indptr=full_indptr,
        full_block_indices=full_columns,
        upper_to_full_slots=upper_to_full,
        upper_to_mirror_slots=upper_to_mirror,
    )


def _raw_direct_projection_entries(
    pattern: FixedCSRPattern,
    source_plan: ReducedSourceCrossPlan,
    *,
    residual_row_offset: int,
) -> tuple[Int64Vector, Int64Vector, Int64Vector, Float64Vector]:
    cross_entry_for_column = np.full(pattern.shape[1], -1, dtype=np.int64)
    cross_entry_for_column[source_plan.target_cross_indices] = np.arange(
        source_plan.target_cross_indices.size,
        dtype=np.int64,
    )
    source_entries = cross_entry_for_column[pattern.indices]
    selected = source_entries >= 0
    fixed_data_slots = np.ascontiguousarray(
        np.flatnonzero(selected),
        dtype=np.int64,
    )
    selected_source_entries = source_entries[fixed_data_slots]
    full_residual_rows = np.ascontiguousarray(
        residual_row_offset + pattern.row_of_data[fixed_data_slots],
        dtype=np.int64,
    )
    decoder_rows = np.ascontiguousarray(
        source_plan.unique_source_rows[
            source_plan.source_row_inverse[selected_source_entries]
        ],
        dtype=np.int64,
    )
    multipliers = np.ascontiguousarray(
        source_plan.multipliers[selected_source_entries],
        dtype=np.float64,
    )
    return fixed_data_slots, full_residual_rows, decoder_rows, multipliers


def _direct_projection_contribution_plan(
    *,
    fixed_block: ProjectionBlockName,
    decoder_field: FieldName,
    reduced_column_slice: slice,
    pattern: FixedCSRPattern,
    raw_entries: tuple[
        Int64Vector,
        Int64Vector,
        Int64Vector,
        Float64Vector,
    ],
    residual_rows: Int64Vector | None,
) -> DirectProjectionContributionPlan:
    fixed_data_slots, full_rows, decoder_rows, multipliers = raw_entries
    if residual_rows is None:
        compact_rows = full_rows
    else:
        compact_rows = np.searchsorted(residual_rows, full_rows)
        if not np.array_equal(residual_rows[compact_rows], full_rows):
            raise RuntimeError(
                "direct projection rows must belong to structural A_st support"
            )
        compact_rows = np.ascontiguousarray(compact_rows, dtype=np.int64)

    return DirectProjectionContributionPlan(
        fixed_block=fixed_block,
        decoder_field=decoder_field,
        reduced_column_slice=reduced_column_slice,
        fixed_data_size=pattern.nnz,
        fixed_data_slots=fixed_data_slots,
        full_residual_rows=full_rows,
        compact_residual_rows=compact_rows,
        decoder_rows=decoder_rows,
        multipliers=multipliers,
    )


def _build_direct_projection_source_plan(
    source_plan: ReducedSourceCrossPlan,
    jacobian_structure: CrossJacobianStructure,
    *,
    reduced_layout: ReducedLayout,
) -> tuple[Int64Vector | None, DirectProjectionSourcePlan]:
    scalar_residual_size = jacobian_structure.shape[0]
    u_slice = slice(0, reduced_layout.r_u)
    v_slice = slice(reduced_layout.r_u, reduced_layout.local_size)
    specifications = (
        ("uu", "u", u_slice, jacobian_structure.uu, 0),
        ("uv", "v", v_slice, jacobian_structure.uv, 0),
        (
            "vu",
            "u",
            u_slice,
            jacobian_structure.vu,
            scalar_residual_size,
        ),
        (
            "vv",
            "v",
            v_slice,
            jacobian_structure.vv,
            scalar_residual_size,
        ),
    )
    raw_entries = tuple(
        _raw_direct_projection_entries(
            pattern,
            source_plan,
            residual_row_offset=residual_offset,
        )
        for _, _, _, pattern, residual_offset in specifications
    )
    all_full_rows = np.unique(
        np.concatenate([entries[1] for entries in raw_entries])
    )
    local_residual_size = 2 * scalar_residual_size
    residual_rows = _normalized_residual_rows(
        "direct projection structural residual rows",
        all_full_rows,
        local_residual_size=local_residual_size,
    )
    compact_row_count = (
        local_residual_size
        if residual_rows is None
        else int(residual_rows.size)
    )

    contribution_plans = []
    for specification, entries in zip(specifications, raw_entries, strict=True):
        fixed_block, field_name, column_slice, pattern, _ = specification
        contribution_plans.append(
            _direct_projection_contribution_plan(
                fixed_block=fixed_block,
                decoder_field=field_name,
                reduced_column_slice=column_slice,
                pattern=pattern,
                raw_entries=entries,
                residual_rows=residual_rows,
            )
        )

    return residual_rows, DirectProjectionSourcePlan(
        source_sid=source_plan.source_sid,
        compact_row_count=compact_row_count,
        decoder_input_size=scalar_residual_size,
        block_size=reduced_layout.local_size,
        rank_u=reduced_layout.r_u,
        rank_v=reduced_layout.r_v,
        uu=contribution_plans[0],
        uv=contribution_plans[1],
        vu=contribution_plans[2],
        vv=contribution_plans[3],
    )


def _intersection_positions(
    rows_t: Int64Vector | None,
    rows_q: Int64Vector | None,
    *,
    local_residual_size: int,
) -> tuple[Int64Vector | None, Int64Vector | None] | None:
    residual_size = _positive_int(
        "local_residual_size", local_residual_size
    )
    for name, rows in (("rows_t", rows_t), ("rows_q", rows_q)):
        if rows is not None and int(rows[-1]) >= residual_size:
            raise ValueError(f"{name} contains a row outside the local residual")
    if rows_t is None and rows_q is None:
        return None, None
    if rows_t is None:
        assert rows_q is not None
        return rows_q, None
    if rows_q is None:
        return None, rows_t
    if np.array_equal(rows_t, rows_q):
        return None, None

    common_rows, t_positions, q_positions = np.intersect1d(
        rows_t,
        rows_q,
        assume_unique=True,
        return_indices=True,
    )
    if common_rows.size == 0:
        return None

    if t_positions.size == rows_t.size and np.array_equal(
        t_positions,
        np.arange(rows_t.size, dtype=np.int64),
    ):
        normalized_t_positions: Int64Vector | None = None
    else:
        normalized_t_positions = np.ascontiguousarray(
            t_positions,
            dtype=np.int64,
        )
    if q_positions.size == rows_q.size and np.array_equal(
        q_positions,
        np.arange(rows_q.size, dtype=np.int64),
    ):
        normalized_q_positions: Int64Vector | None = None
    else:
        normalized_q_positions = np.ascontiguousarray(
            q_positions,
            dtype=np.int64,
        )
    return normalized_t_positions, normalized_q_positions


@njit(cache=False, fastmath=False, parallel=False)
def _accumulate_dense_decoder_rows(
    output: Float64Matrix,
    fixed_data: Float64Vector,
    fixed_data_slots: Int64Vector,
    compact_residual_rows: Int64Vector,
    decoder_rows: Int64Vector,
    multipliers: Float64Vector,
    decoder_jacobian: Float64Matrix,
    reduced_column_start: int,
) -> None:
    for entry_index in range(fixed_data_slots.size):
        coefficient = (
            fixed_data[fixed_data_slots[entry_index]]
            * multipliers[entry_index]
        )
        output_row = compact_residual_rows[entry_index]
        decoder_row = decoder_rows[entry_index]
        for latent_index in range(decoder_jacobian.shape[1]):
            output[output_row, reduced_column_start + latent_index] += (
                coefficient * decoder_jacobian[decoder_row, latent_index]
            )


@njit(cache=False, fastmath=False, parallel=False)
def _assemble_dense_reduced_jacobian_block(
    output: Float64Matrix,
    fixed_uu: Float64Vector,
    uu_fixed_data_slots: Int64Vector,
    uu_compact_residual_rows: Int64Vector,
    uu_decoder_rows: Int64Vector,
    uu_multipliers: Float64Vector,
    fixed_uv: Float64Vector,
    uv_fixed_data_slots: Int64Vector,
    uv_compact_residual_rows: Int64Vector,
    uv_decoder_rows: Int64Vector,
    uv_multipliers: Float64Vector,
    fixed_vu: Float64Vector,
    vu_fixed_data_slots: Int64Vector,
    vu_compact_residual_rows: Int64Vector,
    vu_decoder_rows: Int64Vector,
    vu_multipliers: Float64Vector,
    fixed_vv: Float64Vector,
    vv_fixed_data_slots: Int64Vector,
    vv_compact_residual_rows: Int64Vector,
    vv_decoder_rows: Int64Vector,
    vv_multipliers: Float64Vector,
    full_jacobian_u: Float64Matrix,
    full_jacobian_v: Float64Matrix,
    rank_u: int,
) -> None:
    """Assemble all four dense-decoder contributions to one ``A_st``."""

    for entry_index in range(uu_fixed_data_slots.size):
        coefficient = (
            fixed_uu[uu_fixed_data_slots[entry_index]]
            * uu_multipliers[entry_index]
        )
        output_row = uu_compact_residual_rows[entry_index]
        decoder_row = uu_decoder_rows[entry_index]
        for latent_index in range(full_jacobian_u.shape[1]):
            output[output_row, latent_index] += (
                coefficient * full_jacobian_u[decoder_row, latent_index]
            )

    for entry_index in range(uv_fixed_data_slots.size):
        coefficient = (
            fixed_uv[uv_fixed_data_slots[entry_index]]
            * uv_multipliers[entry_index]
        )
        output_row = uv_compact_residual_rows[entry_index]
        decoder_row = uv_decoder_rows[entry_index]
        for latent_index in range(full_jacobian_v.shape[1]):
            output[output_row, rank_u + latent_index] += (
                coefficient * full_jacobian_v[decoder_row, latent_index]
            )

    for entry_index in range(vu_fixed_data_slots.size):
        coefficient = (
            fixed_vu[vu_fixed_data_slots[entry_index]]
            * vu_multipliers[entry_index]
        )
        output_row = vu_compact_residual_rows[entry_index]
        decoder_row = vu_decoder_rows[entry_index]
        for latent_index in range(full_jacobian_u.shape[1]):
            output[output_row, latent_index] += (
                coefficient * full_jacobian_u[decoder_row, latent_index]
            )

    for entry_index in range(vv_fixed_data_slots.size):
        coefficient = (
            fixed_vv[vv_fixed_data_slots[entry_index]]
            * vv_multipliers[entry_index]
        )
        output_row = vv_compact_residual_rows[entry_index]
        decoder_row = vv_decoder_rows[entry_index]
        for latent_index in range(full_jacobian_v.shape[1]):
            output[output_row, rank_u + latent_index] += (
                coefficient * full_jacobian_v[decoder_row, latent_index]
            )


@njit(
    cache=False,
    fastmath=False,
    parallel=False,
    inline="always",
)
def _write_full_dense_projection_field(
    output: Float64Matrix,
    base_fixed_data: Float64Vector,
    base_fixed_data_slots: Int64Vector,
    base_residual_rows: Int64Vector,
    base_decoder_rows: Int64Vector,
    base_multipliers: Float64Vector,
    subset_fixed_data: Float64Vector,
    subset_fixed_data_slots: Int64Vector,
    subset_residual_rows: Int64Vector,
    subset_decoder_rows: Int64Vector,
    subset_multipliers: Float64Vector,
    decoder_jacobian: Float64Matrix,
    decoder_input_size: int,
    reduced_column_start: int,
    base_residual_offset: int,
    subset_residual_offset: int,
) -> None:
    """Write one dense field while sharing its five decoder-row loads."""

    base_entry_index = 0
    subset_entry_index = 0

    for scalar_row in range(decoder_input_size):
        base_row = base_residual_offset + scalar_row
        base_row_start = base_entry_index
        while (
            base_entry_index < base_fixed_data_slots.size
            and base_residual_rows[base_entry_index] == base_row
        ):
            base_entry_index += 1
        base_entry_count = base_entry_index - base_row_start
        if base_entry_count > 5:
            raise RuntimeError(
                "full direct projection base stencil exceeds width five"
            )

        base_coefficient_0 = 0.0
        base_coefficient_1 = 0.0
        base_coefficient_2 = 0.0
        base_coefficient_3 = 0.0
        base_coefficient_4 = 0.0
        base_decoder_row_0 = 0
        base_decoder_row_1 = 0
        base_decoder_row_2 = 0
        base_decoder_row_3 = 0
        base_decoder_row_4 = 0
        base_multiplier_0 = 0.0
        base_multiplier_1 = 0.0
        base_multiplier_2 = 0.0
        base_multiplier_3 = 0.0
        base_multiplier_4 = 0.0

        if base_entry_count > 0:
            entry = base_row_start
            base_multiplier_0 = base_multipliers[entry]
            base_coefficient_0 = (
                base_fixed_data[base_fixed_data_slots[entry]]
                * base_multiplier_0
            )
            base_decoder_row_0 = base_decoder_rows[entry]
        if base_entry_count > 1:
            entry = base_row_start + 1
            base_multiplier_1 = base_multipliers[entry]
            base_coefficient_1 = (
                base_fixed_data[base_fixed_data_slots[entry]]
                * base_multiplier_1
            )
            base_decoder_row_1 = base_decoder_rows[entry]
        if base_entry_count > 2:
            entry = base_row_start + 2
            base_multiplier_2 = base_multipliers[entry]
            base_coefficient_2 = (
                base_fixed_data[base_fixed_data_slots[entry]]
                * base_multiplier_2
            )
            base_decoder_row_2 = base_decoder_rows[entry]
        if base_entry_count > 3:
            entry = base_row_start + 3
            base_multiplier_3 = base_multipliers[entry]
            base_coefficient_3 = (
                base_fixed_data[base_fixed_data_slots[entry]]
                * base_multiplier_3
            )
            base_decoder_row_3 = base_decoder_rows[entry]
        if base_entry_count > 4:
            entry = base_row_start + 4
            base_multiplier_4 = base_multipliers[entry]
            base_coefficient_4 = (
                base_fixed_data[base_fixed_data_slots[entry]]
                * base_multiplier_4
            )
            base_decoder_row_4 = base_decoder_rows[entry]

        subset_row = subset_residual_offset + scalar_row
        subset_row_start = subset_entry_index
        while (
            subset_entry_index < subset_fixed_data_slots.size
            and subset_residual_rows[subset_entry_index] == subset_row
        ):
            subset_entry_index += 1
        subset_row_stop = subset_entry_index

        has_subset_0 = False
        has_subset_1 = False
        has_subset_2 = False
        has_subset_3 = False
        has_subset_4 = False
        subset_coefficient_0 = 0.0
        subset_coefficient_1 = 0.0
        subset_coefficient_2 = 0.0
        subset_coefficient_3 = 0.0
        subset_coefficient_4 = 0.0
        entry = subset_row_start

        if (
            base_entry_count > 0
            and entry < subset_row_stop
            and base_decoder_row_0 == subset_decoder_rows[entry]
            and base_multiplier_0 == subset_multipliers[entry]
        ):
            has_subset_0 = True
            subset_coefficient_0 = (
                subset_fixed_data[subset_fixed_data_slots[entry]]
                * subset_multipliers[entry]
            )
            entry += 1
        if (
            base_entry_count > 1
            and entry < subset_row_stop
            and base_decoder_row_1 == subset_decoder_rows[entry]
            and base_multiplier_1 == subset_multipliers[entry]
        ):
            has_subset_1 = True
            subset_coefficient_1 = (
                subset_fixed_data[subset_fixed_data_slots[entry]]
                * subset_multipliers[entry]
            )
            entry += 1
        if (
            base_entry_count > 2
            and entry < subset_row_stop
            and base_decoder_row_2 == subset_decoder_rows[entry]
            and base_multiplier_2 == subset_multipliers[entry]
        ):
            has_subset_2 = True
            subset_coefficient_2 = (
                subset_fixed_data[subset_fixed_data_slots[entry]]
                * subset_multipliers[entry]
            )
            entry += 1
        if (
            base_entry_count > 3
            and entry < subset_row_stop
            and base_decoder_row_3 == subset_decoder_rows[entry]
            and base_multiplier_3 == subset_multipliers[entry]
        ):
            has_subset_3 = True
            subset_coefficient_3 = (
                subset_fixed_data[subset_fixed_data_slots[entry]]
                * subset_multipliers[entry]
            )
            entry += 1
        if (
            base_entry_count > 4
            and entry < subset_row_stop
            and base_decoder_row_4 == subset_decoder_rows[entry]
            and base_multiplier_4 == subset_multipliers[entry]
        ):
            has_subset_4 = True
            subset_coefficient_4 = (
                subset_fixed_data[subset_fixed_data_slots[entry]]
                * subset_multipliers[entry]
            )
            entry += 1
        if entry != subset_row_stop:
            raise RuntimeError(
                "full direct projection subset is not in base stencil order"
            )

        for latent_index in range(decoder_jacobian.shape[1]):
            base_value = 0.0
            subset_value = 0.0
            if base_entry_count > 0:
                decoder_value = decoder_jacobian[
                    base_decoder_row_0,
                    latent_index,
                ]
                base_value += base_coefficient_0 * decoder_value
                if has_subset_0:
                    subset_value += subset_coefficient_0 * decoder_value
            if base_entry_count > 1:
                decoder_value = decoder_jacobian[
                    base_decoder_row_1,
                    latent_index,
                ]
                base_value += base_coefficient_1 * decoder_value
                if has_subset_1:
                    subset_value += subset_coefficient_1 * decoder_value
            if base_entry_count > 2:
                decoder_value = decoder_jacobian[
                    base_decoder_row_2,
                    latent_index,
                ]
                base_value += base_coefficient_2 * decoder_value
                if has_subset_2:
                    subset_value += subset_coefficient_2 * decoder_value
            if base_entry_count > 3:
                decoder_value = decoder_jacobian[
                    base_decoder_row_3,
                    latent_index,
                ]
                base_value += base_coefficient_3 * decoder_value
                if has_subset_3:
                    subset_value += subset_coefficient_3 * decoder_value
            if base_entry_count > 4:
                decoder_value = decoder_jacobian[
                    base_decoder_row_4,
                    latent_index,
                ]
                base_value += base_coefficient_4 * decoder_value
                if has_subset_4:
                    subset_value += subset_coefficient_4 * decoder_value
            output[base_row, reduced_column_start + latent_index] = (
                base_value
            )
            output[subset_row, reduced_column_start + latent_index] = (
                subset_value
            )

    if (
        base_entry_index != base_fixed_data_slots.size
        or subset_entry_index != subset_fixed_data_slots.size
    ):
        raise RuntimeError(
            "full direct projection contains an unexpected residual row"
        )


@njit(cache=False, fastmath=False, parallel=False)
def _assemble_full_dense_reduced_jacobian_block(
    output: Float64Matrix,
    fixed_uu: Float64Vector,
    uu_fixed_data_slots: Int64Vector,
    uu_compact_residual_rows: Int64Vector,
    uu_decoder_rows: Int64Vector,
    uu_multipliers: Float64Vector,
    fixed_uv: Float64Vector,
    uv_fixed_data_slots: Int64Vector,
    uv_compact_residual_rows: Int64Vector,
    uv_decoder_rows: Int64Vector,
    uv_multipliers: Float64Vector,
    fixed_vu: Float64Vector,
    vu_fixed_data_slots: Int64Vector,
    vu_compact_residual_rows: Int64Vector,
    vu_decoder_rows: Int64Vector,
    vu_multipliers: Float64Vector,
    fixed_vv: Float64Vector,
    vv_fixed_data_slots: Int64Vector,
    vv_compact_residual_rows: Int64Vector,
    vv_decoder_rows: Int64Vector,
    vv_multipliers: Float64Vector,
    full_jacobian_u: Float64Matrix,
    full_jacobian_v: Float64Matrix,
    rank_u: int,
    decoder_input_size: int,
) -> None:
    """Write one full ``A_st`` and reuse shared stencil decoder values."""

    _write_full_dense_projection_field(
        output,
        fixed_uu,
        uu_fixed_data_slots,
        uu_compact_residual_rows,
        uu_decoder_rows,
        uu_multipliers,
        fixed_vu,
        vu_fixed_data_slots,
        vu_compact_residual_rows,
        vu_decoder_rows,
        vu_multipliers,
        full_jacobian_u,
        decoder_input_size,
        0,
        0,
        decoder_input_size,
    )
    _write_full_dense_projection_field(
        output,
        fixed_vv,
        vv_fixed_data_slots,
        vv_compact_residual_rows,
        vv_decoder_rows,
        vv_multipliers,
        fixed_uv,
        uv_fixed_data_slots,
        uv_compact_residual_rows,
        uv_decoder_rows,
        uv_multipliers,
        full_jacobian_v,
        decoder_input_size,
        rank_u,
        decoder_input_size,
        0,
    )


@njit(cache=False, fastmath=False, parallel=False)
def _accumulate_sparse_decoder_rows(
    output: Float64Matrix,
    fixed_data: Float64Vector,
    fixed_data_slots: Int64Vector,
    compact_residual_rows: Int64Vector,
    decoder_rows: Int64Vector,
    multipliers: Float64Vector,
    decoder_indptr: npt.NDArray[np.int32] | Int64Vector,
    decoder_indices: npt.NDArray[np.int32] | Int64Vector,
    decoder_data: Float64Vector,
    reduced_column_start: int,
) -> None:
    for entry_index in range(fixed_data_slots.size):
        coefficient = (
            fixed_data[fixed_data_slots[entry_index]]
            * multipliers[entry_index]
        )
        output_row = compact_residual_rows[entry_index]
        decoder_row = decoder_rows[entry_index]
        data_begin = decoder_indptr[decoder_row]
        data_end = decoder_indptr[decoder_row + 1]
        for data_index in range(data_begin, data_end):
            output_column = reduced_column_start + decoder_indices[data_index]
            output[output_row, output_column] += (
                coefficient * decoder_data[data_index]
            )


def _accumulate_direct_contribution_into_dense(
    output: Float64Matrix,
    fixed_data: Float64Vector,
    decoder_jacobian: Float64Matrix | sp.csr_matrix,
    contribution: DirectProjectionContributionPlan,
) -> None:
    column_start = contribution.reduced_column_slice.start
    if isinstance(decoder_jacobian, np.ndarray):
        _accumulate_dense_decoder_rows(
            output,
            fixed_data,
            contribution.fixed_data_slots,
            contribution.compact_residual_rows,
            contribution.decoder_rows,
            contribution.multipliers,
            decoder_jacobian,
            column_start,
        )
        return
    _accumulate_sparse_decoder_rows(
        output,
        fixed_data,
        contribution.fixed_data_slots,
        contribution.compact_residual_rows,
        contribution.decoder_rows,
        contribution.multipliers,
        decoder_jacobian.indptr,
        decoder_jacobian.indices,
        decoder_jacobian.data,
        column_start,
    )


def _sparse_direct_contribution_entries(
    fixed_data: Float64Vector,
    decoder_jacobian: sp.csr_matrix,
    contribution: DirectProjectionContributionPlan,
) -> tuple[Int64Vector, Int64Vector, Float64Vector]:
    entry_count = contribution.fixed_data_slots.size
    if entry_count == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    column_offset = contribution.reduced_column_slice.start
    decoder_rows = contribution.decoder_rows
    starts = decoder_jacobian.indptr[decoder_rows]
    counts = decoder_jacobian.indptr[decoder_rows + 1] - starts
    expanded_size = int(counts.sum())
    if expanded_size == 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    expanded_entries = np.repeat(
        np.arange(entry_count, dtype=np.int64),
        counts,
    )
    output_starts = np.empty(entry_count, dtype=np.int64)
    output_starts[0] = 0
    if entry_count > 1:
        np.cumsum(counts[:-1], dtype=np.int64, out=output_starts[1:])
    data_positions = np.arange(expanded_size, dtype=np.int64) + np.repeat(
        starts - output_starts,
        counts,
    )
    coefficients = (
        fixed_data[contribution.fixed_data_slots]
        * contribution.multipliers
    )
    return (
        contribution.compact_residual_rows[expanded_entries],
        column_offset + decoder_jacobian.indices[data_positions],
        coefficients[expanded_entries] * decoder_jacobian.data[data_positions],
    )


def assemble_direct_reduced_jacobian_block(
    *,
    fixed_uu: Float64Vector,
    fixed_uv: Float64Vector,
    fixed_vu: Float64Vector,
    fixed_vv: Float64Vector,
    projection_plan: DirectProjectionSourcePlan,
    full_jacobian_u: Float64Matrix | sp.csr_matrix,
    full_jacobian_v: Float64Matrix | sp.csr_matrix,
    out: Float64Matrix | None = None,
) -> Float64Matrix | sp.csr_matrix:
    """Assemble ``A_st`` from setup-validated data and decoder rows."""

    if isinstance(full_jacobian_u, np.ndarray) and isinstance(
        full_jacobian_v,
        np.ndarray,
    ):
        expected_shape = (
            projection_plan.compact_row_count,
            projection_plan.block_size,
        )
        if out is None:
            result_dense = np.empty(expected_shape, dtype=np.float64)
        else:
            result_dense = out

        uu = projection_plan.uu
        uv = projection_plan.uv
        vu = projection_plan.vu
        vv = projection_plan.vv
        if projection_plan.full_dense_stencil_fusion:
            _assemble_full_dense_reduced_jacobian_block(
                result_dense,
                fixed_uu,
                uu.fixed_data_slots,
                uu.compact_residual_rows,
                uu.decoder_rows,
                uu.multipliers,
                fixed_uv,
                uv.fixed_data_slots,
                uv.compact_residual_rows,
                uv.decoder_rows,
                uv.multipliers,
                fixed_vu,
                vu.fixed_data_slots,
                vu.compact_residual_rows,
                vu.decoder_rows,
                vu.multipliers,
                fixed_vv,
                vv.fixed_data_slots,
                vv.compact_residual_rows,
                vv.decoder_rows,
                vv.multipliers,
                full_jacobian_u,
                full_jacobian_v,
                projection_plan.rank_u,
                projection_plan.decoder_input_size,
            )
        else:
            result_dense.fill(0.0)
            _assemble_dense_reduced_jacobian_block(
                result_dense,
                fixed_uu,
                uu.fixed_data_slots,
                uu.compact_residual_rows,
                uu.decoder_rows,
                uu.multipliers,
                fixed_uv,
                uv.fixed_data_slots,
                uv.compact_residual_rows,
                uv.decoder_rows,
                uv.multipliers,
                fixed_vu,
                vu.fixed_data_slots,
                vu.compact_residual_rows,
                vu.decoder_rows,
                vu.multipliers,
                fixed_vv,
                vv.fixed_data_slots,
                vv.compact_residual_rows,
                vv.decoder_rows,
                vv.multipliers,
                full_jacobian_u,
                full_jacobian_v,
                projection_plan.rank_u,
            )
        return result_dense

    fixed_values = {
        "uu": fixed_uu,
        "uv": fixed_uv,
        "vu": fixed_vu,
        "vv": fixed_vv,
    }
    jacobians = {"u": full_jacobian_u, "v": full_jacobian_v}

    if isinstance(full_jacobian_u, sp.csr_matrix) and isinstance(
        full_jacobian_v,
        sp.csr_matrix,
    ):
        rows_list: list[Int64Vector] = []
        columns_list: list[Int64Vector] = []
        values_list: list[Float64Vector] = []
        for contribution in projection_plan.contributions:
            rows, columns, values = _sparse_direct_contribution_entries(
                fixed_values[contribution.fixed_block],
                jacobians[contribution.decoder_field],  # type: ignore[arg-type]
                contribution,
            )
            rows_list.append(rows)
            columns_list.append(columns)
            values_list.append(values)
        result_sparse = sp.csr_matrix(
            (
                np.concatenate(values_list),
                (
                    np.concatenate(rows_list),
                    np.concatenate(columns_list),
                ),
            ),
            shape=(projection_plan.compact_row_count, projection_plan.block_size),
            dtype=np.float64,
        )
        return result_sparse

    expected_shape = (
        projection_plan.compact_row_count,
        projection_plan.block_size,
    )
    if out is None:
        result_dense = np.zeros(expected_shape, dtype=np.float64)
    else:
        result_dense = out
        result_dense.fill(0.0)
    for contribution in projection_plan.contributions:
        _accumulate_direct_contribution_into_dense(
            result_dense,
            fixed_values[contribution.fixed_block],
            jacobians[contribution.decoder_field],
            contribution,
        )
    return result_dense


def build_local_reduced_jacobian_block(
    *,
    jacobian_uu: sp.csr_matrix,
    jacobian_uv: sp.csr_matrix,
    jacobian_vu: sp.csr_matrix,
    jacobian_vv: sp.csr_matrix,
    source_plan: ReducedSourceCrossPlan,
    tangent_u: Float64Matrix | sp.csr_matrix,
    tangent_v: Float64Matrix | sp.csr_matrix,
    residual_rows: Int64Vector | None,
) -> Float64Matrix | sp.csr_matrix:
    """Construct ``A_st`` from setup-validated Jacobians and tangents."""

    jacobian_shape = jacobian_uu.shape
    owned_size = jacobian_shape[0]
    if residual_rows is None:
        u_residual_rows: Int64Vector | None = None
        v_residual_rows: Int64Vector | None = None
        u_row_count = owned_size
        v_row_count = owned_size
    else:
        split = int(np.searchsorted(residual_rows, owned_size))
        u_residual_rows = residual_rows[:split]
        v_residual_rows = residual_rows[split:] - owned_size
        u_row_count = int(u_residual_rows.size)
        v_row_count = int(v_residual_rows.size)

    target_indices = source_plan.target_cross_indices
    u_is_sparse = sp.issparse(tangent_u)
    v_is_sparse = sp.issparse(tangent_v)
    if u_residual_rows is None:
        jacobian_uu_source = jacobian_uu[:, target_indices]
        jacobian_uv_source = jacobian_uv[:, target_indices]
    else:
        jacobian_uu_source = jacobian_uu[u_residual_rows, :][:, target_indices]
        jacobian_uv_source = jacobian_uv[u_residual_rows, :][:, target_indices]
    if v_residual_rows is None:
        jacobian_vu_source = jacobian_vu[:, target_indices]
        jacobian_vv_source = jacobian_vv[:, target_indices]
    else:
        jacobian_vu_source = jacobian_vu[v_residual_rows, :][:, target_indices]
        jacobian_vv_source = jacobian_vv[v_residual_rows, :][:, target_indices]

    block_uu = jacobian_uu_source @ tangent_u
    block_uv = jacobian_uv_source @ tangent_v
    block_vu = jacobian_vu_source @ tangent_u
    block_vv = jacobian_vv_source @ tangent_v

    if u_is_sparse and v_is_sparse:
        top = sp.hstack((block_uu, block_uv), format="csr")
        bottom = sp.hstack((block_vu, block_vv), format="csr")
        result_sparse = sp.vstack((top, bottom), format="csr")
        result_sparse.sort_indices()
        return result_sparse

    dense_uu = block_uu.toarray() if sp.issparse(block_uu) else block_uu
    dense_uv = block_uv.toarray() if sp.issparse(block_uv) else block_uv
    dense_vu = block_vu.toarray() if sp.issparse(block_vu) else block_vu
    dense_vv = block_vv.toarray() if sp.issparse(block_vv) else block_vv
    rank_u = tangent_u.shape[1]
    rank_v = tangent_v.shape[1]
    result_dense = np.empty(
        (u_row_count + v_row_count, rank_u + rank_v),
        dtype=np.float64,
        order="C",
    )
    result_dense[:u_row_count, :rank_u] = dense_uu
    result_dense[:u_row_count, rank_u:] = dense_uv
    result_dense[u_row_count:, :rank_u] = dense_vu
    result_dense[u_row_count:, rank_u:] = dense_vv
    return result_dense


def accumulate_dense_normal_block(
    matrix: Float64Matrix,
    block: Float64Matrix,
    *,
    sid_a: int,
    sid_b: int,
    reduced_layout: ReducedLayout,
) -> None:
    """Add one trusted upper block and its transpose into dense H."""

    block_size = reduced_layout.local_size
    slice_a = slice(sid_a * block_size, (sid_a + 1) * block_size)
    slice_b = slice(sid_b * block_size, (sid_b + 1) * block_size)
    matrix[slice_a, slice_b] += block
    if sid_a != sid_b:
        matrix[slice_b, slice_a] += block.T


def accumulate_sparse_normal_block(
    block_values: npt.NDArray[np.float64],
    block: Float64Matrix,
    *,
    block_slot: int,
    plan: NormalEquationBlockPlan,
) -> None:
    """Add one local block to a setup-validated upper-block value buffer."""

    del plan
    block_values[block_slot] += block


@njit(cache=False, fastmath=False, parallel=False)
def _fill_lower_csc_data(
    block_values: npt.NDArray[np.float64],
    diagonal_block_slots: Int64Vector,
    block_column_starts: npt.NDArray[np.int64],
    lower_data: Float64Vector,
) -> None:
    block_size = block_values.shape[1]
    nsub = diagonal_block_slots.size
    for sid in range(nsub):
        diagonal_slot = diagonal_block_slots[sid]
        upper_stop = (
            diagonal_block_slots[sid + 1]
            if sid + 1 < nsub
            else block_values.shape[0]
        )
        for local_column in range(block_size):
            output_start = block_column_starts[
                diagonal_slot,
                local_column,
            ]
            for local_row in range(local_column, block_size):
                lower_data[
                    output_start + local_row - local_column
                ] = block_values[
                    diagonal_slot,
                    local_row,
                    local_column,
                ]

            for upper_slot in range(diagonal_slot + 1, upper_stop):
                output_start = block_column_starts[
                    upper_slot,
                    local_column,
                ]
                for local_row in range(block_size):
                    lower_data[output_start + local_row] = block_values[
                        upper_slot,
                        local_column,
                        local_row,
                    ]


def finalize_sparse_normal_matrix(
    block_values: np.ndarray,
    *,
    plan: NormalEquationBlockPlan,
    matrix_format: Literal["csc", "csr", "csc_lower"],
) -> sp.csc_matrix | sp.csr_matrix:
    """Finalize one setup-validated upper-block buffer in canonical storage."""

    if matrix_format == "csc_lower":
        lower_csc_indptr = plan.lower_csc_indptr
        lower_csc_indices = plan.lower_csc_indices
        lower_csc_block_column_starts = (
            plan.lower_csc_block_column_starts
        )
        if (
            lower_csc_indptr is None
            or lower_csc_indices is None
            or lower_csc_block_column_starts is None
        ):
            raise RuntimeError(
                "csc_lower structure was not prepared during model setup"
            )
        lower_data = np.empty(plan.lower_csc_nnz, dtype=np.float64)
        _fill_lower_csc_data(
            block_values,
            plan.diagonal_block_slots,
            lower_csc_block_column_starts,
            lower_data,
        )
        return sp.csc_matrix(
            (
                lower_data,
                lower_csc_indices,
                lower_csc_indptr,
            ),
            shape=plan.shape,
            dtype=np.float64,
            copy=False,
        )

    full_data = np.empty(
        (plan.full_block_count, plan.block_size, plan.block_size),
        dtype=np.float64,
        order="C",
    )
    full_data[plan.upper_to_full_slots] = block_values
    for upper_slot, (sid_a, sid_b) in enumerate(plan.upper_block_pairs):
        if sid_a != sid_b:
            mirror_slot = int(plan.upper_to_mirror_slots[upper_slot])
            full_data[mirror_slot] = block_values[upper_slot].T
    block_sparse = sp.bsr_matrix(
        (
            full_data,
            plan.full_block_indices,
            plan.full_block_indptr,
        ),
        shape=plan.shape,
        dtype=np.float64,
    )
    if matrix_format == "csc":
        result: sp.csc_matrix | sp.csr_matrix = block_sparse.tocsc(copy=False)
    else:
        result = block_sparse.tocsr(copy=False)
    return result


__all__ = [
    "DirectProjectionContributionPlan",
    "DirectProjectionSourcePlan",
    "NormalBlockContributionPlan",
    "NormalEquationBlockPlan",
    "PhysicalAdjointGroupPlan",
    "PhysicalAdjointPlan",
    "accumulate_packed_physical_adjoint",
    "accumulate_physical_adjoint",
    "accumulate_dense_normal_block",
    "accumulate_sparse_normal_block",
    "assemble_direct_reduced_jacobian_block",
    "build_local_reduced_jacobian_block",
    "build_normal_equation_block_plan",
    "build_physical_adjoint_plan",
    "finalize_sparse_normal_matrix",
]
