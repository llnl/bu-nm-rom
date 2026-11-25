"""Boundary primitives and direct cross-shaped ghost mappings.

Every scalar map has target order ``[owned, west, east, south, north]`` and no
corner ghosts. Precomputed source indices, multipliers, and offsets define the
global scalar cross state.
"""

from __future__ import annotations

from dataclasses import dataclass
import numbers
from typing import Literal

import numpy as np
import numpy.typing as npt

from .config import BoundaryConfig, BoundaryType
from .grid import CellCenteredGrid
from .indexing import Int64Vector, Side
from .metadata import sha256_array, stable_json_hash

Float64Vector = npt.NDArray[np.float64]


def _index_array(name: str, value: npt.ArrayLike) -> Int64Vector:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, got dtype {raw.dtype}")
    if raw.size and int(raw.min()) < 0:
        raise ValueError(f"{name} must be nonnegative")
    result = np.ascontiguousarray(raw, dtype=np.int64)
    result.setflags(write=False)
    return result


def _positive_size(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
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
    if start < 0 or stop < start:
        raise ValueError(f"{name} must have nonnegative ordered bounds")
    return slice(start, stop)


def _direct_index_array(
    name: str,
    value: npt.ArrayLike,
    *,
    upper: int,
) -> Int64Vector:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if raw.dtype.kind not in "iu":
        raise TypeError(f"{name} must contain integers, got dtype {raw.dtype}")
    if raw.size and (
        (raw.dtype.kind == "i" and int(raw.min()) < 0)
        or int(raw.max()) >= upper
    ):
        raise ValueError(f"{name} contains an index outside [0, {upper})")
    result = np.array(raw, dtype=np.int64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _direct_float_array(name: str, value: npt.ArrayLike) -> Float64Vector:
    raw = np.asarray(value, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name} must contain only finite values")
    result = np.array(raw, dtype=np.float64, order="C", copy=True)
    result.setflags(write=False)
    return result


def _direct_source_vector(
    name: str,
    value: npt.ArrayLike,
    *,
    source_size: int,
) -> Float64Vector:
    source = np.asarray(value, dtype=np.float64)
    if source.shape != (source_size,):
        raise ValueError(
            f"{name} must have shape ({source_size},), got {source.shape}"
        )
    if not np.all(np.isfinite(source)):
        raise ValueError(f"{name} contains nonfinite values")
    return source


def _direct_output_vector(
    out: np.ndarray | None,
    *,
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


@dataclass(frozen=True)
class BoundarySpec:
    """Resolved per-face outer-boundary specification for both fields.

    ``BoundarySpec("periodic")`` is the uniform shorthand. Mixed
    specifications provide all four face fields and leave ``type`` unset.
    """

    type: BoundaryType | None = None
    west: BoundaryType | None = None
    east: BoundaryType | None = None
    south: BoundaryType | None = None
    north: BoundaryType | None = None

    def __post_init__(self) -> None:
        resolved = BoundaryConfig(
            type=self.type,
            west=self.west,
            east=self.east,
            south=self.south,
            north=self.north,
        )
        object.__setattr__(self, "type", resolved.type)
        object.__setattr__(self, "west", resolved.west)
        object.__setattr__(self, "east", resolved.east)
        object.__setattr__(self, "south", resolved.south)
        object.__setattr__(self, "north", resolved.north)

    @classmethod
    def from_config(cls, boundary: BoundaryConfig) -> "BoundarySpec":
        if not isinstance(boundary, BoundaryConfig):
            raise TypeError("boundary must be BoundaryConfig")
        if boundary.type is not None:
            return cls(type=boundary.type)
        return cls(
            west=boundary.west,
            east=boundary.east,
            south=boundary.south,
            north=boundary.north,
        )

    @property
    def is_uniform(self) -> bool:
        return self.type is not None

    def is_uniform_type(self, boundary_type: BoundaryType) -> bool:
        return self.type == boundary_type

    def for_side(self, side: Side) -> BoundaryType:
        if side not in ("west", "east", "south", "north"):
            raise ValueError(f"unsupported boundary side {side!r}")
        value = getattr(self, side)
        assert value is not None
        return value

    @property
    def faces(self) -> dict[Side, BoundaryType]:
        return {
            side: self.for_side(side)
            for side in ("west", "east", "south", "north")
        }

    def to_canonical_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "type": self.type if self.type is not None else "mixed",
            "applies_to": "u_and_v",
            "corner_ghosts": "none",
        }
        if self.type is None:
            result["faces"] = self.faces
        return result


@dataclass(frozen=True)
class AffineGhostPrimitive:
    """One strip relation ``ghost = multiplier * source + offset``."""

    source_indices: Int64Vector
    multipliers: Float64Vector
    offset: Float64Vector

    def __post_init__(self) -> None:
        source = _index_array("source_indices", self.source_indices)
        multipliers = np.asarray(self.multipliers, dtype=np.float64)
        offset = np.asarray(self.offset, dtype=np.float64)
        if multipliers.shape != source.shape or offset.shape != source.shape:
            raise ValueError("primitive arrays must have identical one-dimensional shapes")
        if not np.all(np.isfinite(multipliers)) or not np.all(np.isfinite(offset)):
            raise ValueError("primitive coefficients must be finite")
        source = np.ascontiguousarray(source, dtype=np.int64)
        multipliers = np.ascontiguousarray(multipliers, dtype=np.float64)
        offset = np.ascontiguousarray(offset, dtype=np.float64)
        source.setflags(write=False)
        multipliers.setflags(write=False)
        offset.setflags(write=False)
        object.__setattr__(self, "source_indices", source)
        object.__setattr__(self, "multipliers", multipliers)
        object.__setattr__(self, "offset", offset)

    @property
    def size(self) -> int:
        return int(self.source_indices.size)

    def apply(self, q: npt.ArrayLike) -> Float64Vector:
        source = np.asarray(q, dtype=np.float64)
        if source.ndim != 1:
            raise ValueError("q must be one-dimensional")
        if self.size and int(self.source_indices.max()) >= source.size:
            raise ValueError("q is too short for primitive source indices")
        return np.ascontiguousarray(
            self.multipliers * source[self.source_indices] + self.offset,
            dtype=np.float64,
        )

    def apply_jacobian(self, dq: npt.ArrayLike) -> Float64Vector:
        direction = np.asarray(dq, dtype=np.float64)
        if direction.ndim != 1:
            raise ValueError("dq must be one-dimensional")
        if self.size and int(self.source_indices.max()) >= direction.size:
            raise ValueError("dq is too short for primitive source indices")
        return np.ascontiguousarray(
            self.multipliers * direction[self.source_indices], dtype=np.float64
        )


def periodic_ghost_primitive(opposite_owned_indices: npt.ArrayLike) -> AffineGhostPrimitive:
    indices = _index_array("opposite_owned_indices", opposite_owned_indices)
    return AffineGhostPrimitive(
        source_indices=indices,
        multipliers=np.ones(indices.size, dtype=np.float64),
        offset=np.zeros(indices.size, dtype=np.float64),
    )


def homogeneous_dirichlet_ghost_primitive(
    adjacent_owned_indices: npt.ArrayLike,
) -> AffineGhostPrimitive:
    indices = _index_array("adjacent_owned_indices", adjacent_owned_indices)
    return AffineGhostPrimitive(
        source_indices=indices,
        multipliers=-np.ones(indices.size, dtype=np.float64),
        offset=np.zeros(indices.size, dtype=np.float64),
    )


def homogeneous_neumann_ghost_primitive(
    adjacent_owned_indices: npt.ArrayLike,
) -> AffineGhostPrimitive:
    indices = _index_array("adjacent_owned_indices", adjacent_owned_indices)
    return AffineGhostPrimitive(
        source_indices=indices,
        multipliers=np.ones(indices.size, dtype=np.float64),
        offset=np.zeros(indices.size, dtype=np.float64),
    )


@dataclass(frozen=True)
class DirectGlobalCrossPlan:
    """Immutable direct affine gather for one global scalar cross state."""

    source_size: int
    target_size: int
    owned_slice: slice
    west_slice: slice
    east_slice: slice
    south_slice: slice
    north_slice: slice
    ghost_source_indices: Int64Vector
    ghost_multipliers: Float64Vector
    ghost_offsets: Float64Vector
    scalar_cross_to_source: Int64Vector
    scalar_cross_multipliers: Float64Vector
    scalar_cross_offsets: Float64Vector

    def __post_init__(self) -> None:
        source_size = _positive_size("source_size", self.source_size)
        target_size = _positive_size("target_size", self.target_size)
        names = ("owned", "west", "east", "south", "north")
        normalized = tuple(
            _canonical_slice(f"{name}_slice", getattr(self, f"{name}_slice"))
            for name in names
        )
        expected_start = 0
        for name, current in zip(names, normalized):
            if current.start != expected_start:
                raise ValueError(
                    f"{name}_slice violates canonical contiguous cross order"
                )
            expected_start = current.stop
        if expected_start != target_size:
            raise ValueError("cross slices must cover target_size exactly")
        if normalized[0] != slice(0, source_size):
            raise ValueError("owned_slice must be exactly [0, source_size)")

        west_size = normalized[1].stop - normalized[1].start
        east_size = normalized[2].stop - normalized[2].start
        south_size = normalized[3].stop - normalized[3].start
        north_size = normalized[4].stop - normalized[4].start
        if west_size <= 0 or south_size <= 0:
            raise ValueError("physical side slices must be nonempty")
        if west_size != east_size or south_size != north_size:
            raise ValueError("opposite physical side slices must have equal sizes")
        if source_size != west_size * south_size:
            raise ValueError("source_size must equal inferred Nx*Ny")

        ghost_source = _direct_index_array(
            "ghost_source_indices",
            self.ghost_source_indices,
            upper=source_size,
        )
        ghost_multipliers = _direct_float_array(
            "ghost_multipliers",
            self.ghost_multipliers,
        )
        ghost_offsets = _direct_float_array(
            "ghost_offsets",
            self.ghost_offsets,
        )
        scalar_source = _direct_index_array(
            "scalar_cross_to_source",
            self.scalar_cross_to_source,
            upper=source_size,
        )
        scalar_multipliers = _direct_float_array(
            "scalar_cross_multipliers",
            self.scalar_cross_multipliers,
        )
        scalar_offsets = _direct_float_array(
            "scalar_cross_offsets",
            self.scalar_cross_offsets,
        )

        ghost_size = target_size - source_size
        for name, array in (
            ("ghost_source_indices", ghost_source),
            ("ghost_multipliers", ghost_multipliers),
            ("ghost_offsets", ghost_offsets),
        ):
            if array.shape != (ghost_size,):
                raise ValueError(
                    f"{name} must have shape ({ghost_size},), got {array.shape}"
                )
        for name, array in (
            ("scalar_cross_to_source", scalar_source),
            ("scalar_cross_multipliers", scalar_multipliers),
            ("scalar_cross_offsets", scalar_offsets),
        ):
            if array.shape != (target_size,):
                raise ValueError(
                    f"{name} must have shape ({target_size},), got {array.shape}"
                )
        if not np.all(
            (ghost_multipliers == 1.0) | (ghost_multipliers == -1.0)
        ):
            raise ValueError("ghost_multipliers must contain only +1 or -1")
        if not np.all(
            (scalar_multipliers == 1.0) | (scalar_multipliers == -1.0)
        ):
            raise ValueError(
                "scalar_cross_multipliers must contain only +1 or -1"
            )

        owned_indices = np.arange(source_size, dtype=np.int64)
        if not np.array_equal(scalar_source[:source_size], owned_indices):
            raise ValueError("owned full-map source indices must be arange(N)")
        if not np.array_equal(
            scalar_multipliers[:source_size],
            np.ones(source_size, dtype=np.float64),
        ):
            raise ValueError("owned full-map multipliers must be +1")
        if not np.array_equal(
            scalar_offsets[:source_size],
            np.zeros(source_size, dtype=np.float64),
        ):
            raise ValueError("owned full-map offsets must be zero")
        if not np.array_equal(scalar_source[source_size:], ghost_source):
            raise ValueError("full-map source tail must equal ghost sources")
        if not np.array_equal(
            scalar_multipliers[source_size:],
            ghost_multipliers,
        ):
            raise ValueError("full-map multiplier tail must equal ghost values")
        if not np.array_equal(scalar_offsets[source_size:], ghost_offsets):
            raise ValueError("full-map offset tail must equal ghost values")

        object.__setattr__(self, "source_size", source_size)
        object.__setattr__(self, "target_size", target_size)
        for name, value in zip(names, normalized):
            object.__setattr__(self, f"{name}_slice", value)
        object.__setattr__(self, "ghost_source_indices", ghost_source)
        object.__setattr__(self, "ghost_multipliers", ghost_multipliers)
        object.__setattr__(self, "ghost_offsets", ghost_offsets)
        object.__setattr__(self, "scalar_cross_to_source", scalar_source)
        object.__setattr__(
            self,
            "scalar_cross_multipliers",
            scalar_multipliers,
        )
        object.__setattr__(self, "scalar_cross_offsets", scalar_offsets)

    @property
    def ghost_size(self) -> int:
        return self.target_size - self.source_size

    @property
    def ghost_slice(self) -> slice:
        return slice(self.west_slice.start, self.north_slice.stop)

    def apply(
        self,
        q: npt.ArrayLike,
        out: np.ndarray | None = None,
    ) -> Float64Vector:
        """Apply the direct affine cross map without forming a matrix."""

        source = _direct_source_vector(
            "q",
            q,
            source_size=self.source_size,
        )
        result = _direct_output_vector(
            out,
            target_size=self.target_size,
            source=source,
        )
        result[self.owned_slice] = source
        result[self.ghost_slice] = (
            self.ghost_multipliers * source[self.ghost_source_indices]
            + self.ghost_offsets
        )
        if not np.all(np.isfinite(result)):
            raise FloatingPointError("direct cross apply produced nonfinite values")
        return result

    def apply_jacobian(
        self,
        dq: npt.ArrayLike,
        out: np.ndarray | None = None,
    ) -> Float64Vector:
        """Apply the direct cross-map Jacobian without forming a matrix."""

        direction = _direct_source_vector(
            "dq",
            dq,
            source_size=self.source_size,
        )
        result = _direct_output_vector(
            out,
            target_size=self.target_size,
            source=direction,
        )
        result[self.owned_slice] = direction
        result[self.ghost_slice] = (
            self.ghost_multipliers * direction[self.ghost_source_indices]
        )
        if not np.all(np.isfinite(result)):
            raise FloatingPointError(
                "direct cross Jacobian action produced nonfinite values"
            )
        return result

    def _canonical_payload(self) -> dict[str, object]:
        return {
            "affine_form": (
                "q_cross=multiplier*q[source_index]+offset"
            ),
            "cross_state_mapping": "direct_index",
            "source_size": self.source_size,
            "target_size": self.target_size,
            "owned_size": self.source_size,
            "ghost_count": self.ghost_size,
            "ghost_size": self.ghost_size,
            "cross_order": ["owned", "west", "east", "south", "north"],
            "cross_slices": {
                "owned": [self.owned_slice.start, self.owned_slice.stop],
                "west": [self.west_slice.start, self.west_slice.stop],
                "east": [self.east_slice.start, self.east_slice.stop],
                "south": [self.south_slice.start, self.south_slice.stop],
                "north": [self.north_slice.start, self.north_slice.stop],
            },
            "corner_ghosts": False,
            "ghost_source_indices_sha256": sha256_array(
                self.ghost_source_indices
            ),
            "ghost_multipliers_sha256": sha256_array(
                self.ghost_multipliers
            ),
            "ghost_offsets_sha256": sha256_array(self.ghost_offsets),
            "scalar_cross_to_source_sha256": sha256_array(
                self.scalar_cross_to_source
            ),
            "scalar_cross_multipliers_sha256": sha256_array(
                self.scalar_cross_multipliers
            ),
            "scalar_cross_offsets_sha256": sha256_array(
                self.scalar_cross_offsets
            ),
        }

    def map_hash(self) -> str:
        """Return a deterministic hash of the direct affine index map."""

        return stable_json_hash(self._canonical_payload())

    def to_canonical_dict(self) -> dict[str, object]:
        result = self._canonical_payload()
        result["map_sha256"] = self.map_hash()
        return result


def _cross_slices(Nx: int, Ny: int) -> tuple[slice, slice, slice, slice, slice, int]:
    N = Nx * Ny
    owned = slice(0, N)
    west = slice(owned.stop, owned.stop + Ny)
    east = slice(west.stop, west.stop + Ny)
    south = slice(east.stop, east.stop + Nx)
    north = slice(south.stop, south.stop + Nx)
    return owned, west, east, south, north, north.stop


def _coerce_spec(boundary: BoundaryConfig | BoundarySpec) -> BoundarySpec:
    if isinstance(boundary, BoundarySpec):
        return boundary
    if isinstance(boundary, BoundaryConfig):
        return BoundarySpec.from_config(boundary)
    raise TypeError("boundary must be BoundaryConfig or BoundarySpec")


def _global_side_indices(grid: CellCenteredGrid, side: Side) -> Int64Vector:
    if side in ("west", "east"):
        i = 0 if side == "west" else grid.Nx - 1
        j = np.arange(grid.Ny, dtype=np.int64)
        result = i + j * grid.Nx
    else:
        j = 0 if side == "south" else grid.Ny - 1
        i = np.arange(grid.Nx, dtype=np.int64)
        result = i + j * grid.Nx
    output = np.ascontiguousarray(result, dtype=np.int64)
    output.setflags(write=False)
    return output


def _physical_primitive(
    spec: BoundarySpec,
    *,
    side: Side,
    adjacent: Int64Vector,
    opposite: Int64Vector,
) -> AffineGhostPrimitive:
    boundary_type = spec.for_side(side)
    if boundary_type == "periodic":
        return periodic_ghost_primitive(opposite)
    if boundary_type == "homogeneous_dirichlet":
        return homogeneous_dirichlet_ghost_primitive(adjacent)
    return homogeneous_neumann_ghost_primitive(adjacent)


def build_direct_global_cross_plan(
    grid: CellCenteredGrid,
    boundary: BoundaryConfig | BoundarySpec,
) -> DirectGlobalCrossPlan:
    """Build the precomputed direct scalar global cross plan."""

    if not isinstance(grid, CellCenteredGrid):
        raise TypeError("grid must be CellCenteredGrid")
    spec = _coerce_spec(boundary)
    west_adjacent = _global_side_indices(grid, "west")
    east_adjacent = _global_side_indices(grid, "east")
    south_adjacent = _global_side_indices(grid, "south")
    north_adjacent = _global_side_indices(grid, "north")
    west = _physical_primitive(
        spec,
        side="west",
        adjacent=west_adjacent,
        opposite=east_adjacent,
    )
    east = _physical_primitive(
        spec,
        side="east",
        adjacent=east_adjacent,
        opposite=west_adjacent,
    )
    south = _physical_primitive(
        spec,
        side="south",
        adjacent=south_adjacent,
        opposite=north_adjacent,
    )
    north = _physical_primitive(
        spec,
        side="north",
        adjacent=north_adjacent,
        opposite=south_adjacent,
    )
    ghost_source = np.concatenate(
        [
            west.source_indices,
            east.source_indices,
            south.source_indices,
            north.source_indices,
        ]
    )
    ghost_multipliers = np.concatenate(
        [
            west.multipliers,
            east.multipliers,
            south.multipliers,
            north.multipliers,
        ]
    )
    ghost_offsets = np.concatenate(
        [
            west.offset,
            east.offset,
            south.offset,
            north.offset,
        ]
    )
    owned = np.arange(grid.N, dtype=np.int64)
    scalar_source = np.concatenate([owned, ghost_source])
    scalar_multipliers = np.concatenate(
        [
            np.ones(grid.N, dtype=np.float64),
            ghost_multipliers,
        ]
    )
    scalar_offsets = np.concatenate(
        [
            np.zeros(grid.N, dtype=np.float64),
            ghost_offsets,
        ]
    )
    (
        owned_slice,
        west_slice,
        east_slice,
        south_slice,
        north_slice,
        target_size,
    ) = _cross_slices(grid.Nx, grid.Ny)
    return DirectGlobalCrossPlan(
        source_size=grid.N,
        target_size=target_size,
        owned_slice=owned_slice,
        west_slice=west_slice,
        east_slice=east_slice,
        south_slice=south_slice,
        north_slice=north_slice,
        ghost_source_indices=ghost_source,
        ghost_multipliers=ghost_multipliers,
        ghost_offsets=ghost_offsets,
        scalar_cross_to_source=scalar_source,
        scalar_cross_multipliers=scalar_multipliers,
        scalar_cross_offsets=scalar_offsets,
    )
