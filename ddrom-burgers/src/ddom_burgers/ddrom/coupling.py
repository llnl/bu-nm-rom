"""Reduced scalar-cross coupling derived from immutable DD-FOM plans.

The setup path groups all contributions from one source subdomain.  Runtime
gathers each target cross from assembly-local full source decodings and full
decoder Jacobians; it never forms a global reduced Jacobian.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import numbers
from typing import cast

from numba import njit
import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from ..api import Float64Matrix, Float64Vector
from ..ddfom.coupling import SubdomainCrossPlan
from ..indexing import DDStateLayout, FieldName, Int64Vector, ReducedLayout
from ..metadata import sha256_array, stable_json_hash


_CROSS_ORDER = ("owned", "west", "east", "south", "north")
_REDUCED_ORDERING = "subdomain-major_[z_u_s;z_v_s]"
_SOURCE_GROUPING = "unique_source_sid_ascending"


@njit(cache=False, fastmath=False, parallel=False)
def gather_reduced_subdomain_cross_uv_into(
    decoded_state: Float64Vector,
    source_u_state_indices: Int64Vector,
    multipliers: Float64Vector,
    offsets_u: Float64Vector,
    offsets_v: Float64Vector,
    field_offset: int,
    out_u: Float64Vector,
    out_v: Float64Vector,
) -> None:
    """Write one target's u/v cross values in canonical cross-row order."""

    for cross_row in range(source_u_state_indices.size):
        source_u_index = source_u_state_indices[cross_row]
        multiplier = multipliers[cross_row]
        out_u[cross_row] = (
            multiplier * decoded_state[source_u_index] + offsets_u[cross_row]
        )
        out_v[cross_row] = (
            multiplier
            * decoded_state[source_u_index + field_offset]
            + offsets_v[cross_row]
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


def _readonly_int_vector(name: str, value: npt.ArrayLike) -> Int64Vector:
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


def _readonly_float64_vector(
    name: str, value: npt.ArrayLike
) -> Float64Vector:
    raw = np.asarray(value, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must contain only finite values")
    result = np.array(raw, dtype=np.float64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _slice(name: str, value: slice) -> slice:
    if not isinstance(value, slice):
        raise TypeError(f"{name} must be a slice")
    if isinstance(value.step, bool) or value.step not in (None, 1):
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
    if start < 0 or stop < start:
        raise ValueError(f"{name} must have nonnegative ordered bounds")
    return slice(start, stop)


def _slice_bounds(value: slice) -> list[int]:
    return [int(value.start), int(value.stop)]


@dataclass(frozen=True)
class ReducedSourceCrossPlan:
    """All scalar-cross contributions supplied by one source subdomain."""

    target_sid: int
    source_sid: int

    target_cross_indices: Int64Vector

    unique_source_rows: Int64Vector
    source_row_inverse: Int64Vector

    multipliers: Float64Vector
    offsets_u: Float64Vector
    offsets_v: Float64Vector

    reduced_state_slice: slice
    reduced_u_slice: slice
    reduced_v_slice: slice

    def __post_init__(self) -> None:
        target_sid = _nonnegative_int("target_sid", self.target_sid)
        source_sid = _nonnegative_int("source_sid", self.source_sid)
        target_indices = _readonly_int_vector(
            "target_cross_indices", self.target_cross_indices
        )
        unique_rows = _readonly_int_vector(
            "unique_source_rows", self.unique_source_rows
        )
        inverse = _readonly_int_vector(
            "source_row_inverse", self.source_row_inverse
        )
        multipliers = _readonly_float64_vector(
            "multipliers", self.multipliers
        )
        offsets_u = _readonly_float64_vector("offsets_u", self.offsets_u)
        offsets_v = _readonly_float64_vector("offsets_v", self.offsets_v)

        if np.unique(target_indices).size != target_indices.size:
            raise ValueError("target_cross_indices must not contain duplicates")
        if unique_rows.size > 1 and not np.all(np.diff(unique_rows) > 0):
            raise ValueError("unique_source_rows must be strictly increasing")
        if inverse.size != target_indices.size:
            raise ValueError(
                "source_row_inverse must match target_cross_indices size"
            )
        if inverse.size and (
            unique_rows.size == 0 or int(inverse.max()) >= unique_rows.size
        ):
            raise ValueError(
                "source_row_inverse refers outside unique_source_rows"
            )
        for name, array in (
            ("multipliers", multipliers),
            ("offsets_u", offsets_u),
            ("offsets_v", offsets_v),
        ):
            if array.size != target_indices.size:
                raise ValueError(
                    f"{name} must match target_cross_indices size"
                )

        state_slice = _slice("reduced_state_slice", self.reduced_state_slice)
        u_slice = _slice("reduced_u_slice", self.reduced_u_slice)
        v_slice = _slice("reduced_v_slice", self.reduced_v_slice)
        if u_slice.stop != v_slice.start:
            raise ValueError(
                "reduced_u_slice and reduced_v_slice must be disjoint and contiguous"
            )
        if state_slice != slice(u_slice.start, v_slice.stop):
            raise ValueError(
                "reduced_state_slice must contain the complete u and v slices"
            )

        object.__setattr__(self, "target_sid", target_sid)
        object.__setattr__(self, "source_sid", source_sid)
        object.__setattr__(self, "target_cross_indices", target_indices)
        object.__setattr__(self, "unique_source_rows", unique_rows)
        object.__setattr__(self, "source_row_inverse", inverse)
        object.__setattr__(self, "multipliers", multipliers)
        object.__setattr__(self, "offsets_u", offsets_u)
        object.__setattr__(self, "offsets_v", offsets_v)
        object.__setattr__(self, "reduced_state_slice", state_slice)
        object.__setattr__(self, "reduced_u_slice", u_slice)
        object.__setattr__(self, "reduced_v_slice", v_slice)

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "target_sid": self.target_sid,
            "source_sid": self.source_sid,
            "reduced_ordering": _REDUCED_ORDERING,
            "cross_order": list(_CROSS_ORDER),
            "source_grouping": _SOURCE_GROUPING,
            "corner_ghosts": False,
            "target_cross_indices_sha256": sha256_array(
                self.target_cross_indices
            ),
            "unique_source_rows_sha256": sha256_array(
                self.unique_source_rows
            ),
            "source_row_inverse_sha256": sha256_array(
                self.source_row_inverse
            ),
            "multipliers_sha256": sha256_array(self.multipliers),
            "offsets_u_sha256": sha256_array(self.offsets_u),
            "offsets_v_sha256": sha256_array(self.offsets_v),
            "reduced_slices": {
                "state": _slice_bounds(self.reduced_state_slice),
                "u": _slice_bounds(self.reduced_u_slice),
                "v": _slice_bounds(self.reduced_v_slice),
            },
        }

    def map_hash(self) -> str:
        """Return a deterministic hash of the complete source mapping."""

        return stable_json_hash(self._canonical_payload())

    def to_canonical_dict(self) -> dict[str, object]:
        result = self._canonical_payload()
        result["map_sha256"] = self.map_hash()
        return result


@dataclass(frozen=True)
class ReducedTargetCrossPlan:
    """Partition of one target scalar cross by active source subdomain."""

    target_sid: int
    sources: tuple[ReducedSourceCrossPlan, ...]
    active_source_sids: Int64Vector
    cross_size: int
    N_local: int
    source_u_state_indices: Int64Vector = field(init=False, repr=False)
    flat_multipliers: Float64Vector = field(init=False, repr=False)
    flat_offsets_u: Float64Vector = field(init=False, repr=False)
    flat_offsets_v: Float64Vector = field(init=False, repr=False)

    def __post_init__(self) -> None:
        target_sid = _nonnegative_int("target_sid", self.target_sid)
        cross_size = _positive_int("cross_size", self.cross_size)
        N_local = _positive_int("N_local", self.N_local)
        if cross_size < N_local:
            raise ValueError("cross_size must be at least N_local")

        sources = tuple(self.sources)
        if not sources:
            raise ValueError("sources must be nonempty")
        for source in sources:
            if not isinstance(source, ReducedSourceCrossPlan):
                raise TypeError(
                    "sources must contain ReducedSourceCrossPlan values"
                )
            if source.target_sid != target_sid:
                raise ValueError("every source target_sid must match target_sid")

        source_sids = [source.source_sid for source in sources]
        if source_sids != sorted(source_sids):
            raise ValueError("sources must be ordered by ascending source_sid")
        if len(set(source_sids)) != len(source_sids):
            raise ValueError("source_sid values must be unique")

        active_source_sids = _readonly_int_vector(
            "active_source_sids", self.active_source_sids
        )
        expected_active = np.asarray(source_sids, dtype=np.int64)
        if not np.array_equal(active_source_sids, expected_active):
            raise ValueError(
                "active_source_sids must exactly equal the source_sid sequence"
            )
        if active_source_sids.size > 1 and not np.all(
            np.diff(active_source_sids) > 0
        ):
            raise ValueError("active_source_sids must be strictly increasing")

        all_target_indices = np.concatenate(
            [source.target_cross_indices for source in sources]
        )
        if all_target_indices.size and int(all_target_indices.max()) >= cross_size:
            raise ValueError("target cross index lies outside cross_size")
        if all_target_indices.size != cross_size or not np.array_equal(
            np.sort(all_target_indices), np.arange(cross_size, dtype=np.int64)
        ):
            raise ValueError(
                "source target indices must cover the cross exactly once"
            )
        for source in sources:
            if (
                source.unique_source_rows.size
                and int(source.unique_source_rows.max()) >= N_local
            ):
                raise ValueError("unique source row lies outside N_local")

        self_sources = [
            source for source in sources if source.source_sid == target_sid
        ]
        if len(self_sources) != 1:
            raise ValueError("the target self-source plan must exist")
        self_source = self_sources[0]
        owned_locations = np.flatnonzero(
            self_source.target_cross_indices < N_local
        )
        owned_target_indices = self_source.target_cross_indices[owned_locations]
        if owned_locations.size != N_local or not np.array_equal(
            np.sort(owned_target_indices),
            np.arange(N_local, dtype=np.int64),
        ):
            raise ValueError(
                "self-source plan must contain every owned target position"
            )
        owned_locations = owned_locations[np.argsort(owned_target_indices)]

        owned_rows = self_source.unique_source_rows[
            self_source.source_row_inverse[owned_locations]
        ]
        if not np.array_equal(
            owned_rows, np.arange(N_local, dtype=np.int64)
        ):
            raise ValueError("owned target positions must map to rows 0:N_local")
        if not np.array_equal(
            self_source.multipliers[owned_locations],
            np.ones(N_local, dtype=np.float64),
        ):
            raise ValueError("owned target multipliers must be +1")
        if not np.array_equal(
            self_source.offsets_u[owned_locations],
            np.zeros(N_local, dtype=np.float64),
        ) or not np.array_equal(
            self_source.offsets_v[owned_locations],
            np.zeros(N_local, dtype=np.float64),
        ):
            raise ValueError("owned target offsets must be zero")

        source_u_state_indices = np.empty(cross_size, dtype=np.int64)
        flat_multipliers = np.empty(cross_size, dtype=np.float64)
        flat_offsets_u = np.empty(cross_size, dtype=np.float64)
        flat_offsets_v = np.empty(cross_size, dtype=np.float64)
        write_counts = np.zeros(cross_size, dtype=np.int64)
        local_state_size = 2 * N_local
        for source in sources:
            target_rows = source.target_cross_indices
            direct_source_rows = source.unique_source_rows[
                source.source_row_inverse
            ]
            source_u_state_indices[target_rows] = (
                source.source_sid * local_state_size + direct_source_rows
            )
            flat_multipliers[target_rows] = source.multipliers
            flat_offsets_u[target_rows] = source.offsets_u
            flat_offsets_v[target_rows] = source.offsets_v
            write_counts[target_rows] += 1
        if not np.array_equal(
            write_counts,
            np.ones(cross_size, dtype=np.int64),
        ):
            raise ValueError("flat source map must write every cross row exactly once")

        source_u_state_indices = _readonly_int_vector(
            "source_u_state_indices",
            source_u_state_indices,
        )
        flat_multipliers = _readonly_float64_vector(
            "flat_multipliers",
            flat_multipliers,
        )
        flat_offsets_u = _readonly_float64_vector(
            "flat_offsets_u",
            flat_offsets_u,
        )
        flat_offsets_v = _readonly_float64_vector(
            "flat_offsets_v",
            flat_offsets_v,
        )
        for name, array in (
            ("source_u_state_indices", source_u_state_indices),
            ("flat_multipliers", flat_multipliers),
            ("flat_offsets_u", flat_offsets_u),
            ("flat_offsets_v", flat_offsets_v),
        ):
            if array.shape != (cross_size,):
                raise ValueError(f"{name} must have shape ({cross_size},)")

        object.__setattr__(self, "target_sid", target_sid)
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "active_source_sids", active_source_sids)
        object.__setattr__(self, "cross_size", cross_size)
        object.__setattr__(self, "N_local", N_local)
        object.__setattr__(
            self,
            "source_u_state_indices",
            source_u_state_indices,
        )
        object.__setattr__(self, "flat_multipliers", flat_multipliers)
        object.__setattr__(self, "flat_offsets_u", flat_offsets_u)
        object.__setattr__(self, "flat_offsets_v", flat_offsets_v)

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "target_sid": self.target_sid,
            "reduced_ordering": _REDUCED_ORDERING,
            "cross_order": list(_CROSS_ORDER),
            "source_grouping": _SOURCE_GROUPING,
            "corner_ghosts": False,
            "cross_size": self.cross_size,
            "N_local": self.N_local,
            "active_source_sids_sha256": sha256_array(
                self.active_source_sids
            ),
            "source_u_state_indices_sha256": sha256_array(
                self.source_u_state_indices
            ),
            "flat_multipliers_sha256": sha256_array(self.flat_multipliers),
            "flat_offsets_u_sha256": sha256_array(self.flat_offsets_u),
            "flat_offsets_v_sha256": sha256_array(self.flat_offsets_v),
            "sources": [source.to_canonical_dict() for source in self.sources],
        }

    def map_hash(self) -> str:
        """Return a deterministic hash of the complete target mapping."""

        return stable_json_hash(self._canonical_payload())

    def to_canonical_dict(self) -> dict[str, object]:
        result = self._canonical_payload()
        result["map_sha256"] = self.map_hash()
        return result
def build_reduced_cross_plans(
    dd_cross_plans: Sequence[SubdomainCrossPlan],
    reduced_layout: ReducedLayout,
) -> tuple[ReducedTargetCrossPlan, ...]:
    """Derive grouped reduced plans from the authoritative DD-FOM plans."""

    if not isinstance(reduced_layout, ReducedLayout):
        raise TypeError("reduced_layout must be ReducedLayout")
    try:
        dd_plans = tuple(dd_cross_plans)
    except TypeError as error:
        raise TypeError("dd_cross_plans must be a sequence") from error
    if not dd_plans:
        raise ValueError("dd_cross_plans must be nonempty")
    for position, plan in enumerate(dd_plans):
        if not isinstance(plan, SubdomainCrossPlan):
            raise TypeError(
                "dd_cross_plans must contain SubdomainCrossPlan values"
            )
        if plan.sid != position:
            raise ValueError("dd_cross_plans must be ordered by ascending sid")

    reference = dd_plans[0]
    for plan in dd_plans[1:]:
        if plan.nsub != reference.nsub:
            raise ValueError("all DD cross plans must have the same nsub")
        if plan.N_local != reference.N_local:
            raise ValueError("all DD cross plans must have the same N_local")
        if plan.target_size != reference.target_size:
            raise ValueError("all DD cross plans must have the same target_size")
        if plan.state_size != reference.state_size:
            raise ValueError("all DD cross plans must have the same state_size")
    if len(dd_plans) != reference.nsub:
        raise ValueError("DD cross plan count must equal nsub")
    if reduced_layout.nsub != reference.nsub:
        raise ValueError("reduced_layout.nsub must match the DD plans")

    target_plans: list[ReducedTargetCrossPlan] = []
    for plan in dd_plans:
        grouped: dict[
            int,
            list[
                tuple[
                    Int64Vector,
                    Int64Vector,
                    Float64Vector,
                    Float64Vector,
                    Float64Vector,
                ]
            ],
        ] = {}

        owned_target_indices = np.arange(
            plan.owned_slice.start, plan.owned_slice.stop, dtype=np.int64
        )
        owned_source_rows = np.arange(plan.N_local, dtype=np.int64)
        owned_ones = np.ones(plan.N_local, dtype=np.float64)
        owned_zeros_u = np.zeros(plan.N_local, dtype=np.float64)
        owned_zeros_v = np.zeros(plan.N_local, dtype=np.float64)
        grouped.setdefault(plan.sid, []).append(
            (
                owned_target_indices,
                owned_source_rows,
                owned_ones,
                owned_zeros_u,
                owned_zeros_v,
            )
        )

        for side_plan in plan.sides:
            target_indices = np.arange(
                side_plan.target_cross_slice.start,
                side_plan.target_cross_slice.stop,
                dtype=np.int64,
            )
            grouped.setdefault(side_plan.source_sid, []).append(
                (
                    target_indices,
                    side_plan.source_local_scalar_indices,
                    side_plan.multipliers,
                    np.array(side_plan.offsets, dtype=np.float64, copy=True),
                    np.array(side_plan.offsets, dtype=np.float64, copy=True),
                )
            )

        source_plans: list[ReducedSourceCrossPlan] = []
        for source_sid in sorted(grouped):
            contributions = grouped[source_sid]
            target_indices = np.concatenate(
                [contribution[0] for contribution in contributions]
            )
            source_rows = np.concatenate(
                [contribution[1] for contribution in contributions]
            )
            multipliers = np.concatenate(
                [contribution[2] for contribution in contributions]
            )
            offsets_u = np.concatenate(
                [contribution[3] for contribution in contributions]
            )
            offsets_v = np.concatenate(
                [contribution[4] for contribution in contributions]
            )

            order = np.argsort(target_indices, kind="stable")
            target_indices = target_indices[order]
            source_rows = source_rows[order]
            multipliers = multipliers[order]
            offsets_u = offsets_u[order]
            offsets_v = offsets_v[order]
            unique_rows, inverse = np.unique(source_rows, return_inverse=True)

            source_plans.append(
                ReducedSourceCrossPlan(
                    target_sid=plan.sid,
                    source_sid=source_sid,
                    target_cross_indices=target_indices,
                    unique_source_rows=unique_rows,
                    source_row_inverse=inverse,
                    multipliers=multipliers,
                    offsets_u=offsets_u,
                    offsets_v=offsets_v,
                    reduced_state_slice=reduced_layout.state_slice(source_sid),
                    reduced_u_slice=reduced_layout.u_slice(source_sid),
                    reduced_v_slice=reduced_layout.v_slice(source_sid),
                )
            )

        active_source_sids = np.asarray(
            [source.source_sid for source in source_plans], dtype=np.int64
        )
        target_plan = ReducedTargetCrossPlan(
            target_sid=plan.sid,
            sources=tuple(source_plans),
            active_source_sids=active_source_sids,
            cross_size=plan.target_size,
            N_local=plan.N_local,
        )
        if not np.array_equal(
            target_plan.source_u_state_indices,
            plan.scalar_cross_to_u_dd,
        ):
            raise RuntimeError(
                "reduced flat u source map differs from authoritative DD map"
            )
        if not np.array_equal(
            target_plan.source_u_state_indices + plan.N_local,
            plan.scalar_cross_to_v_dd,
        ):
            raise RuntimeError(
                "reduced flat v source map differs from authoritative DD map"
            )
        if not np.array_equal(
            target_plan.flat_multipliers,
            plan.scalar_cross_multipliers,
        ):
            raise RuntimeError(
                "reduced flat multipliers differ from authoritative DD map"
            )
        if not np.array_equal(
            target_plan.flat_offsets_u[: plan.N_local],
            np.zeros(plan.N_local, dtype=np.float64),
        ) or not np.array_equal(
            target_plan.flat_offsets_v[: plan.N_local],
            np.zeros(plan.N_local, dtype=np.float64),
        ):
            raise RuntimeError("reduced flat owned offsets must be zero")
        if not np.array_equal(
            target_plan.flat_offsets_u[plan.N_local :],
            plan.ghost_offsets_u,
        ) or not np.array_equal(
            target_plan.flat_offsets_v[plan.N_local :],
            plan.ghost_offsets_v,
        ):
            raise RuntimeError(
                "reduced flat offsets differ from authoritative DD map"
            )
        if (
            target_plan.source_u_state_indices.size
            and int(target_plan.source_u_state_indices.max()) + plan.N_local
            >= plan.state_size
        ):
            raise RuntimeError("reduced flat u/v source index lies outside DD state")
        target_plans.append(target_plan)

    return tuple(target_plans)


def evaluate_reduced_subdomain_scalar_cross(
    plan: ReducedTargetCrossPlan,
    decoded_state: npt.ArrayLike,
    *,
    state_layout: DDStateLayout,
    reduced_layout: ReducedLayout,
    full_jacobians: Sequence[Float64Matrix | sp.csr_matrix],
    field: FieldName,
    out: np.ndarray | None = None,
    materialize_tangents: bool = True,
) -> tuple[
    Float64Vector,
    tuple[Float64Matrix | sp.spmatrix, ...],
]:
    """Gather a cross from setup-validated solve-path arrays and plans."""

    del state_layout, reduced_layout
    state = cast(Float64Vector, decoded_state)
    jacobians = full_jacobians
    result = np.empty(plan.cross_size, dtype=np.float64) if out is None else out
    local_state_size = 2 * plan.N_local
    field_offset = 0 if field == "u" else plan.N_local

    tangents: list[Float64Matrix | sp.spmatrix] = []
    for source in plan.sources:
        source_start = source.source_sid * local_state_size + field_offset
        source_values = state[source_start : source_start + plan.N_local]
        values_unique = source_values[source.unique_source_rows]

        inverse = source.source_row_inverse
        if materialize_tangents:
            jacobian_full = jacobians[source.source_sid]
            jacobian_unique = jacobian_full[
                source.unique_source_rows,
                :,
            ]

            if sp.issparse(jacobian_unique):
                jacobian_contribution = jacobian_unique[inverse, :]
                tangent = jacobian_contribution.multiply(
                    source.multipliers[:, None]
                ).tocsr(
                    copy=False,
                )
                tangents.append(tangent)
            else:
                jacobian_contribution = jacobian_unique[inverse, :]
                tangent = (
                    source.multipliers[:, None] * jacobian_contribution
                )
                tangents.append(tangent)

        values_contribution = values_unique[inverse]
        offsets = source.offsets_u if field == "u" else source.offsets_v
        result[source.target_cross_indices] = (
            source.multipliers * values_contribution + offsets
        )

    return result, tuple(tangents)


def materialize_reduced_cross_tangents_from_cached_jacobians(
    plan: ReducedTargetCrossPlan,
    full_jacobians: Sequence[Float64Matrix | sp.csr_matrix],
    *,
    field: FieldName,
) -> tuple[Float64Matrix | sp.spmatrix, ...]:
    """Materialize one target's tangents without decoding or value gathers."""

    if field not in ("u", "v"):
        raise ValueError("field must be 'u' or 'v'")
    if any(source.source_sid >= len(full_jacobians) for source in plan.sources):
        raise ValueError("full_jacobians does not cover every active source")

    tangents: list[Float64Matrix | sp.spmatrix] = []
    for source in plan.sources:
        jacobian_full = full_jacobians[source.source_sid]
        jacobian_unique = jacobian_full[source.unique_source_rows, :]
        inverse = source.source_row_inverse
        if sp.issparse(jacobian_unique):
            jacobian_contribution = jacobian_unique[inverse, :]
            tangent = jacobian_contribution.multiply(
                source.multipliers[:, None]
            ).tocsr(copy=False)
        else:
            tangent = (
                source.multipliers[:, None]
                * jacobian_unique[inverse, :]
            )
        tangents.append(tangent)
    return tuple(tangents)
