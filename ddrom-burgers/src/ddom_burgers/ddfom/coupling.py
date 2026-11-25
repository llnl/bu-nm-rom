"""Direct vectorized DD scalar-cross coupling plans.

Setup resolves every directed side relation into DD-state gather indices.
Runtime filling then uses one contiguous owned slice and one preconcatenated
ghost gather, with scalar-cross order ``[owned, west, east, south, north]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import numbers

import numpy as np
import numpy.typing as npt

from ..boundary import BoundarySpec
from ..config import BoundaryConfig
from ..indexing import DDStateLayout, FieldName, Int64Vector, Side
from ..metadata import sha256_array, stable_json_hash

Float64Vector = npt.NDArray[np.float64]

_SIDES: tuple[Side, Side, Side, Side] = ("west", "east", "south", "north")


class SideCouplingKind(str, Enum):
    """Classification of one directed side-to-side coupling."""

    INTERNAL_INTERFACE = "internal_interface"
    PHYSICAL_DIRICHLET = "physical_dirichlet"
    PHYSICAL_NEUMANN = "physical_neumann"
    PHYSICAL_PERIODIC = "physical_periodic"


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _index(name: str, value: int, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 0 or result >= upper:
        raise IndexError(f"{name}={result} is outside [0, {upper})")
    return result


def _side(name: str, value: Side) -> Side:
    if value not in _SIDES:
        raise ValueError(f"{name} must be one of {_SIDES}, got {value!r}")
    return value


def _slice_bounds(name: str, value: slice) -> tuple[int, int]:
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
    if start < 0 or stop < start:
        raise ValueError(f"{name} must have nonnegative ordered bounds")
    return start, stop


def _readonly_int_vector(name: str, value: npt.ArrayLike) -> Int64Vector:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, got dtype {raw.dtype}")
    if raw.size and int(raw.min()) < 0:
        raise ValueError(f"{name} must contain nonnegative indices")
    result = np.array(raw, dtype=np.int64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _readonly_float64_vector(name: str, value: npt.ArrayLike) -> Float64Vector:
    raw = np.asarray(value, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must contain only finite values")
    result = np.array(raw, dtype=np.float64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _opposite_side(side: Side) -> Side:
    if side == "west":
        return "east"
    if side == "east":
        return "west"
    if side == "south":
        return "north"
    return "south"


@dataclass(frozen=True)
class SideCouplingPlan:
    """Immutable affine source plan for one directed side."""

    sid: int
    side: Side
    kind: SideCouplingKind
    source_sid: int
    source_side: Side
    source_local_scalar_indices: Int64Vector
    target_cross_slice: slice
    multipliers: Float64Vector
    offsets: Float64Vector
    N_local: int
    nsub: int

    def __post_init__(self) -> None:
        N_local = _positive_int("N_local", self.N_local)
        nsub = _positive_int("nsub", self.nsub)
        sid = _index("sid", self.sid, nsub)
        source_sid = _index("source_sid", self.source_sid, nsub)
        side = _side("side", self.side)
        source_side = _side("source_side", self.source_side)
        if not isinstance(self.kind, SideCouplingKind):
            raise TypeError("kind must be SideCouplingKind")
        target_start, target_stop = _slice_bounds(
            "target_cross_slice", self.target_cross_slice
        )
        source = _readonly_int_vector(
            "source_local_scalar_indices", self.source_local_scalar_indices
        )
        multipliers = _readonly_float64_vector("multipliers", self.multipliers)
        offsets = _readonly_float64_vector("offsets", self.offsets)
        target_size = target_stop - target_start
        if source.size != target_size:
            raise ValueError(
                "source_local_scalar_indices length must equal target slice length"
            )
        if multipliers.shape != source.shape or offsets.shape != source.shape:
            raise ValueError("side source, multiplier, and offset lengths must match")
        if source.size and int(source.max()) >= N_local:
            raise ValueError("source_local_scalar_indices refer outside N_local")

        opposite = _opposite_side(side)
        ones = np.ones(source.size, dtype=np.float64)
        if self.kind is SideCouplingKind.INTERNAL_INTERFACE:
            if source_sid == sid or source_side != opposite:
                raise ValueError("internal interface must source a neighbor opposite side")
            if not np.array_equal(multipliers, ones):
                raise ValueError("internal interface multipliers must be +1")
        elif self.kind is SideCouplingKind.PHYSICAL_PERIODIC:
            if source_side != opposite:
                raise ValueError("physical periodic coupling must source the opposite side")
            if not np.array_equal(multipliers, ones):
                raise ValueError("physical periodic multipliers must be +1")
        elif self.kind is SideCouplingKind.PHYSICAL_DIRICHLET:
            if source_sid != sid or source_side != side:
                raise ValueError(
                    "physical Dirichlet coupling must source its own adjacent side"
                )
            if not np.array_equal(multipliers, -ones):
                raise ValueError("physical Dirichlet multipliers must be -1")
        else:
            if source_sid != sid or source_side != side:
                raise ValueError(
                    "physical Neumann coupling must source its own adjacent side"
                )
            if not np.array_equal(multipliers, ones):
                raise ValueError("physical Neumann multipliers must be +1")
        object.__setattr__(self, "N_local", N_local)
        object.__setattr__(self, "nsub", nsub)
        object.__setattr__(self, "sid", sid)
        object.__setattr__(self, "source_sid", source_sid)
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "source_side", source_side)
        object.__setattr__(
            self, "target_cross_slice", slice(target_start, target_stop)
        )
        object.__setattr__(self, "source_local_scalar_indices", source)
        object.__setattr__(self, "multipliers", multipliers)
        object.__setattr__(self, "offsets", offsets)


@dataclass(frozen=True)
class SubdomainCrossPlan:
    """One subdomain's fully precomputed direct DD-state cross gather."""

    sid: int
    owned_slice: slice
    west_slice: slice
    east_slice: slice
    south_slice: slice
    north_slice: slice
    sides: tuple[
        SideCouplingPlan,
        SideCouplingPlan,
        SideCouplingPlan,
        SideCouplingPlan,
    ]
    owned_u_dd_slice: slice
    owned_v_dd_slice: slice
    ghost_source_u_dd: Int64Vector
    ghost_source_v_dd: Int64Vector
    ghost_multipliers: Float64Vector
    ghost_offsets_u: Float64Vector
    ghost_offsets_v: Float64Vector
    scalar_cross_to_u_dd: Int64Vector
    scalar_cross_to_v_dd: Int64Vector
    scalar_cross_multipliers: Float64Vector
    Nx_local: int
    Ny_local: int
    N_local: int
    nsub: int
    state_size: int

    def __post_init__(self) -> None:
        Nx_local = _positive_int("Nx_local", self.Nx_local)
        Ny_local = _positive_int("Ny_local", self.Ny_local)
        N_local = _positive_int("N_local", self.N_local)
        nsub = _positive_int("nsub", self.nsub)
        state_size = _positive_int("state_size", self.state_size)
        if N_local != Nx_local * Ny_local:
            raise ValueError("N_local must equal Nx_local*Ny_local")
        if state_size != 2 * N_local * nsub:
            raise ValueError("state_size must equal 2*N_local*nsub")
        sid = _index("sid", self.sid, nsub)

        expected_slices = _cross_slices(Nx_local, Ny_local)
        actual_slices = (
            self.owned_slice,
            self.west_slice,
            self.east_slice,
            self.south_slice,
            self.north_slice,
        )
        normalized_slices: list[slice] = []
        for name, actual, expected in zip(
            ("owned", "west", "east", "south", "north"),
            actual_slices,
            expected_slices,
        ):
            start, stop = _slice_bounds(f"{name}_slice", actual)
            normalized = slice(start, stop)
            if normalized != expected:
                raise ValueError(f"{name}_slice violates canonical cross order")
            normalized_slices.append(normalized)

        side_plans = tuple(self.sides)
        if len(side_plans) != len(_SIDES):
            raise ValueError("sides must contain exactly west/east/south/north")
        for expected_side, expected_slice, side_plan in zip(
            _SIDES, normalized_slices[1:], side_plans
        ):
            if not isinstance(side_plan, SideCouplingPlan):
                raise TypeError("sides must contain SideCouplingPlan values")
            if side_plan.sid != sid or side_plan.side != expected_side:
                raise ValueError("sides must be ordered west/east/south/north")
            if side_plan.target_cross_slice != expected_slice:
                raise ValueError("side target slice does not match cross slice")
            if side_plan.N_local != N_local or side_plan.nsub != nsub:
                raise ValueError("side layout sizes do not match cross plan")

        owned_u_start, owned_u_stop = _slice_bounds(
            "owned_u_dd_slice", self.owned_u_dd_slice
        )
        owned_v_start, owned_v_stop = _slice_bounds(
            "owned_v_dd_slice", self.owned_v_dd_slice
        )
        expected_u_start = sid * 2 * N_local
        if (owned_u_start, owned_u_stop) != (
            expected_u_start,
            expected_u_start + N_local,
        ):
            raise ValueError("owned_u_dd_slice does not match sid DD block")
        if (owned_v_start, owned_v_stop) != (
            expected_u_start + N_local,
            expected_u_start + 2 * N_local,
        ):
            raise ValueError("owned_v_dd_slice does not match sid DD block")

        ghost_source_u = _readonly_int_vector(
            "ghost_source_u_dd", self.ghost_source_u_dd
        )
        ghost_source_v = _readonly_int_vector(
            "ghost_source_v_dd", self.ghost_source_v_dd
        )
        ghost_multipliers = _readonly_float64_vector(
            "ghost_multipliers", self.ghost_multipliers
        )
        ghost_offsets_u = _readonly_float64_vector(
            "ghost_offsets_u", self.ghost_offsets_u
        )
        ghost_offsets_v = _readonly_float64_vector(
            "ghost_offsets_v", self.ghost_offsets_v
        )
        scalar_to_u = _readonly_int_vector(
            "scalar_cross_to_u_dd", self.scalar_cross_to_u_dd
        )
        scalar_to_v = _readonly_int_vector(
            "scalar_cross_to_v_dd", self.scalar_cross_to_v_dd
        )
        scalar_multipliers = _readonly_float64_vector(
            "scalar_cross_multipliers", self.scalar_cross_multipliers
        )

        target_size = expected_slices[-1].stop
        ghost_size = target_size - N_local
        ghost_arrays = (
            ghost_source_u,
            ghost_source_v,
            ghost_multipliers,
            ghost_offsets_u,
            ghost_offsets_v,
        )
        if any(array.shape != (ghost_size,) for array in ghost_arrays):
            raise ValueError("all ghost arrays must have canonical ghost_size")
        full_arrays = (scalar_to_u, scalar_to_v, scalar_multipliers)
        if any(array.shape != (target_size,) for array in full_arrays):
            raise ValueError("all scalar cross arrays must have target_size")
        if (
            (ghost_source_u.size and int(ghost_source_u.max()) >= state_size)
            or (ghost_source_v.size and int(ghost_source_v.max()) >= state_size)
            or (scalar_to_u.size and int(scalar_to_u.max()) >= state_size)
            or (scalar_to_v.size and int(scalar_to_v.max()) >= state_size)
        ):
            raise ValueError("DD source index refers outside state_size")

        expected_ghost_u = np.concatenate(
            [
                side_plan.source_sid * 2 * N_local
                + side_plan.source_local_scalar_indices
                for side_plan in side_plans
            ]
        )
        expected_ghost_v = np.concatenate(
            [
                side_plan.source_sid * 2 * N_local
                + N_local
                + side_plan.source_local_scalar_indices
                for side_plan in side_plans
            ]
        )
        expected_ghost_multipliers = np.concatenate(
            [side_plan.multipliers for side_plan in side_plans]
        )
        expected_ghost_offsets = np.concatenate(
            [side_plan.offsets for side_plan in side_plans]
        )
        if not np.array_equal(ghost_source_u, expected_ghost_u):
            raise ValueError("ghost_source_u_dd does not match side plans")
        if not np.array_equal(ghost_source_v, expected_ghost_v):
            raise ValueError("ghost_source_v_dd does not match side plans")
        if not np.array_equal(ghost_multipliers, expected_ghost_multipliers):
            raise ValueError("ghost_multipliers do not match side plans")
        if not np.array_equal(ghost_offsets_u, expected_ghost_offsets):
            raise ValueError("ghost_offsets_u do not match side plans")
        if not np.array_equal(ghost_offsets_v, expected_ghost_offsets):
            raise ValueError("ghost_offsets_v do not match side plans")

        expected_scalar_u = np.concatenate(
            [
                np.arange(owned_u_start, owned_u_stop, dtype=np.int64),
                expected_ghost_u,
            ]
        )
        expected_scalar_v = np.concatenate(
            [
                np.arange(owned_v_start, owned_v_stop, dtype=np.int64),
                expected_ghost_v,
            ]
        )
        expected_scalar_multipliers = np.concatenate(
            [
                np.ones(N_local, dtype=np.float64),
                expected_ghost_multipliers,
            ]
        )
        if not np.array_equal(scalar_to_u, expected_scalar_u):
            raise ValueError("scalar_cross_to_u_dd is inconsistent")
        if not np.array_equal(scalar_to_v, expected_scalar_v):
            raise ValueError("scalar_cross_to_v_dd is inconsistent")
        if not np.array_equal(scalar_multipliers, expected_scalar_multipliers):
            raise ValueError("scalar_cross_multipliers is inconsistent")

        object.__setattr__(self, "sid", sid)
        object.__setattr__(self, "Nx_local", Nx_local)
        object.__setattr__(self, "Ny_local", Ny_local)
        object.__setattr__(self, "N_local", N_local)
        object.__setattr__(self, "nsub", nsub)
        object.__setattr__(self, "state_size", state_size)
        for name, value in zip(
            (
                "owned_slice",
                "west_slice",
                "east_slice",
                "south_slice",
                "north_slice",
            ),
            normalized_slices,
        ):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "sides", side_plans)
        object.__setattr__(
            self, "owned_u_dd_slice", slice(owned_u_start, owned_u_stop)
        )
        object.__setattr__(
            self, "owned_v_dd_slice", slice(owned_v_start, owned_v_stop)
        )
        object.__setattr__(self, "ghost_source_u_dd", ghost_source_u)
        object.__setattr__(self, "ghost_source_v_dd", ghost_source_v)
        object.__setattr__(self, "ghost_multipliers", ghost_multipliers)
        object.__setattr__(self, "ghost_offsets_u", ghost_offsets_u)
        object.__setattr__(self, "ghost_offsets_v", ghost_offsets_v)
        object.__setattr__(self, "scalar_cross_to_u_dd", scalar_to_u)
        object.__setattr__(self, "scalar_cross_to_v_dd", scalar_to_v)
        object.__setattr__(
            self, "scalar_cross_multipliers", scalar_multipliers
        )

    @property
    def target_size(self) -> int:
        return int(self.north_slice.stop)

    @property
    def ghost_size(self) -> int:
        return self.target_size - self.N_local

    @property
    def ghost_slice(self) -> slice:
        return slice(self.west_slice.start, self.north_slice.stop)

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "sid": self.sid,
            "state_order": "subdomain-major_[u_s;v_s]",
            "cross_order": ["owned", "west", "east", "south", "north"],
            "corner_ghosts": False,
            "sizes": {
                "N_local": self.N_local,
                "owned": self.N_local,
                "ghost": self.ghost_size,
                "target": self.target_size,
                "state": self.state_size,
            },
            "sides": [
                {
                    "side": side_plan.side,
                    "kind": side_plan.kind.value,
                    "source_sid": side_plan.source_sid,
                    "source_side": side_plan.source_side,
                    "source_local_scalar_indices_sha256": sha256_array(
                        side_plan.source_local_scalar_indices
                    ),
                    "multipliers_sha256": sha256_array(side_plan.multipliers),
                    "offsets_sha256": sha256_array(side_plan.offsets),
                }
                for side_plan in self.sides
            ],
            "ghost_source_u_dd_sha256": sha256_array(
                self.ghost_source_u_dd
            ),
            "ghost_source_v_dd_sha256": sha256_array(
                self.ghost_source_v_dd
            ),
            "ghost_multipliers_sha256": sha256_array(
                self.ghost_multipliers
            ),
            "ghost_offsets_u_sha256": sha256_array(self.ghost_offsets_u),
            "ghost_offsets_v_sha256": sha256_array(self.ghost_offsets_v),
            "scalar_cross_to_u_dd_sha256": sha256_array(
                self.scalar_cross_to_u_dd
            ),
            "scalar_cross_to_v_dd_sha256": sha256_array(
                self.scalar_cross_to_v_dd
            ),
            "scalar_cross_multipliers_sha256": sha256_array(
                self.scalar_cross_multipliers
            ),
            "cross_state_mapping": "direct_index",
        }

    def map_hash(self) -> str:
        return stable_json_hash(self._canonical_payload())

    def to_canonical_dict(self) -> dict[str, object]:
        result = self._canonical_payload()
        result["map_sha256"] = self.map_hash()
        return result


def _cross_slices(
    Nx_local: int, Ny_local: int
) -> tuple[slice, slice, slice, slice, slice]:
    N_local = Nx_local * Ny_local
    owned = slice(0, N_local)
    west = slice(owned.stop, owned.stop + Ny_local)
    east = slice(west.stop, west.stop + Ny_local)
    south = slice(east.stop, east.stop + Nx_local)
    north = slice(south.stop, south.stop + Nx_local)
    return owned, west, east, south, north


def _coerce_boundary(
    boundary: BoundaryConfig | BoundarySpec,
) -> BoundarySpec:
    if isinstance(boundary, BoundarySpec):
        return boundary
    if isinstance(boundary, BoundaryConfig):
        return BoundarySpec.from_config(boundary)
    raise TypeError("boundary must be BoundaryConfig or BoundarySpec")


def _side_source(
    dd_layout: DDStateLayout,
    boundary: BoundarySpec,
    sid: int,
    side: Side,
) -> tuple[SideCouplingKind, int, Side]:
    layout = dd_layout.subdomains
    sx, sy = layout.subdomain_xy(sid)

    if side == "west" and sx > 0:
        return SideCouplingKind.INTERNAL_INTERFACE, layout.sid(sx - 1, sy), "east"
    if side == "east" and sx < layout.nsub_x - 1:
        return SideCouplingKind.INTERNAL_INTERFACE, layout.sid(sx + 1, sy), "west"
    if side == "south" and sy > 0:
        return SideCouplingKind.INTERNAL_INTERFACE, layout.sid(sx, sy - 1), "north"
    if side == "north" and sy < layout.nsub_y - 1:
        return SideCouplingKind.INTERNAL_INTERFACE, layout.sid(sx, sy + 1), "south"

    boundary_type = boundary.for_side(side)
    if boundary_type == "homogeneous_dirichlet":
        return SideCouplingKind.PHYSICAL_DIRICHLET, sid, side
    if boundary_type == "homogeneous_neumann":
        return SideCouplingKind.PHYSICAL_NEUMANN, sid, side

    if side == "west":
        return (
            SideCouplingKind.PHYSICAL_PERIODIC,
            layout.sid(layout.nsub_x - 1, sy),
            "east",
        )
    if side == "east":
        return (
            SideCouplingKind.PHYSICAL_PERIODIC,
            layout.sid(0, sy),
            "west",
        )
    if side == "south":
        return (
            SideCouplingKind.PHYSICAL_PERIODIC,
            layout.sid(sx, layout.nsub_y - 1),
            "north",
        )
    return (
        SideCouplingKind.PHYSICAL_PERIODIC,
        layout.sid(sx, 0),
        "south",
    )


def build_subdomain_cross_plans(
    dd_layout: DDStateLayout,
    boundary: BoundaryConfig | BoundarySpec,
) -> tuple[SubdomainCrossPlan, ...]:
    """Resolve all directed side couplings into direct DD-state gathers."""

    if not isinstance(dd_layout, DDStateLayout):
        raise TypeError("dd_layout must be DDStateLayout")
    boundary_spec = _coerce_boundary(boundary)
    layout = dd_layout.subdomains
    cross_slices = _cross_slices(layout.Nx_local, layout.Ny_local)
    plans: list[SubdomainCrossPlan] = []

    for sid in range(dd_layout.nsub):
        side_plans: list[SideCouplingPlan] = []
        for side, target_slice in zip(_SIDES, cross_slices[1:]):
            kind, source_sid, source_side = _side_source(
                dd_layout, boundary_spec, sid, side
            )
            source_local = layout.side_owned_local_indices(source_side)
            sign = (
                -1.0
                if kind is SideCouplingKind.PHYSICAL_DIRICHLET
                else 1.0
            )
            side_plans.append(
                SideCouplingPlan(
                    sid=sid,
                    side=side,
                    kind=kind,
                    source_sid=source_sid,
                    source_side=source_side,
                    source_local_scalar_indices=source_local,
                    target_cross_slice=target_slice,
                    multipliers=np.full(
                        source_local.size, sign, dtype=np.float64
                    ),
                    offsets=np.zeros(source_local.size, dtype=np.float64),
                    N_local=dd_layout.N_local,
                    nsub=dd_layout.nsub,
                )
            )
        sides = tuple(side_plans)
        assert len(sides) == 4

        ghost_source_u = np.concatenate(
            [
                dd_layout.u_slice(side_plan.source_sid).start
                + side_plan.source_local_scalar_indices
                for side_plan in sides
            ]
        )
        ghost_source_v = np.concatenate(
            [
                dd_layout.v_slice(side_plan.source_sid).start
                + side_plan.source_local_scalar_indices
                for side_plan in sides
            ]
        )
        ghost_multipliers = np.concatenate(
            [side_plan.multipliers for side_plan in sides]
        )
        ghost_offsets = np.concatenate(
            [side_plan.offsets for side_plan in sides]
        )
        owned_u = dd_layout.u_slice(sid)
        owned_v = dd_layout.v_slice(sid)
        scalar_to_u = np.concatenate(
            [
                np.arange(owned_u.start, owned_u.stop, dtype=np.int64),
                ghost_source_u,
            ]
        )
        scalar_to_v = np.concatenate(
            [
                np.arange(owned_v.start, owned_v.stop, dtype=np.int64),
                ghost_source_v,
            ]
        )
        scalar_multipliers = np.concatenate(
            [
                np.ones(dd_layout.N_local, dtype=np.float64),
                ghost_multipliers,
            ]
        )
        plans.append(
            SubdomainCrossPlan(
                sid=sid,
                owned_slice=cross_slices[0],
                west_slice=cross_slices[1],
                east_slice=cross_slices[2],
                south_slice=cross_slices[3],
                north_slice=cross_slices[4],
                sides=sides,  # type: ignore[arg-type]
                owned_u_dd_slice=owned_u,
                owned_v_dd_slice=owned_v,
                ghost_source_u_dd=ghost_source_u,
                ghost_source_v_dd=ghost_source_v,
                ghost_multipliers=ghost_multipliers,
                ghost_offsets_u=ghost_offsets,
                ghost_offsets_v=ghost_offsets,
                scalar_cross_to_u_dd=scalar_to_u,
                scalar_cross_to_v_dd=scalar_to_v,
                scalar_cross_multipliers=scalar_multipliers,
                Nx_local=layout.Nx_local,
                Ny_local=layout.Ny_local,
                N_local=dd_layout.N_local,
                nsub=dd_layout.nsub,
                state_size=dd_layout.state_size,
            )
        )

    return tuple(plans)


def _state_vector(
    name: str, value: npt.ArrayLike, state_size: int
) -> Float64Vector:
    state = np.asarray(value)
    if state.shape != (state_size,):
        raise ValueError(
            f"{name} must have shape ({state_size},), got {state.shape}"
        )
    if state.dtype != np.float64:
        raise TypeError(f"{name} must have dtype float64")
    if not state.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    return state


def _output_vector(
    out: np.ndarray | None,
    target_size: int,
    source: Float64Vector,
) -> Float64Vector:
    if out is None:
        return np.empty(target_size, dtype=np.float64)
    if not isinstance(out, np.ndarray):
        raise TypeError("out must be a NumPy array")
    if out.shape != (target_size,):
        raise ValueError(
            f"out must have shape ({target_size},), got {out.shape}"
        )
    if out.dtype != np.float64:
        raise TypeError("out must have dtype float64")
    if not out.flags.c_contiguous:
        raise ValueError("out must be C-contiguous")
    if not out.flags.writeable:
        raise ValueError("out must be writeable")
    if np.shares_memory(out, source):
        raise ValueError("out must not share memory with the input vector")
    return out


def _field_sources(
    plan: SubdomainCrossPlan, field: FieldName
) -> tuple[slice, Int64Vector, Float64Vector]:
    if field == "u":
        return (
            plan.owned_u_dd_slice,
            plan.ghost_source_u_dd,
            plan.ghost_offsets_u,
        )
    if field == "v":
        return (
            plan.owned_v_dd_slice,
            plan.ghost_source_v_dd,
            plan.ghost_offsets_v,
        )
    raise ValueError(f"field must be 'u' or 'v', got {field!r}")


def fill_subdomain_scalar_cross(
    plan: SubdomainCrossPlan,
    state_dd: npt.ArrayLike,
    *,
    field: FieldName,
    out: np.ndarray | None = None,
) -> Float64Vector:
    """Fill one scalar cross via a contiguous owned slice and one ghost gather."""

    if not isinstance(plan, SubdomainCrossPlan):
        raise TypeError("plan must be SubdomainCrossPlan")
    owned_source, ghost_source, ghost_offsets = _field_sources(plan, field)
    state = _state_vector("state_dd", state_dd, plan.state_size)
    result = _output_vector(out, plan.target_size, state)
    result[plan.owned_slice] = state[owned_source]
    result[plan.ghost_slice] = (
        plan.ghost_multipliers * state[ghost_source] + ghost_offsets
    )
    return result


def fill_subdomain_scalar_cross_jacobian_action(
    plan: SubdomainCrossPlan,
    direction_dd: npt.ArrayLike,
    *,
    field: FieldName,
    out: np.ndarray | None = None,
) -> Float64Vector:
    """Apply the direct scalar-cross Jacobian without forming a matrix."""

    if not isinstance(plan, SubdomainCrossPlan):
        raise TypeError("plan must be SubdomainCrossPlan")
    owned_source, ghost_source, _ = _field_sources(plan, field)
    direction = _state_vector("direction_dd", direction_dd, plan.state_size)
    result = _output_vector(out, plan.target_size, direction)
    result[plan.owned_slice] = direction[owned_source]
    result[plan.ghost_slice] = (
        plan.ghost_multipliers * direction[ghost_source]
    )
    return result
