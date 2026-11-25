"""Canonical physical, subdomain, and reduced-coordinate layouts."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import numbers
from typing import Literal, Sequence

import numpy as np
import numpy.typing as npt

from .grid import CellCenteredGrid
from .metadata import sha256_array

Float64Vector = npt.NDArray[np.float64]
Float64Matrix = npt.NDArray[np.float64]
Int64Vector = npt.NDArray[np.int64]
FieldName = Literal["u", "v"]
Side = Literal["west", "east", "south", "north"]


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive, got {result}")
    return result


def _index(name: str, value: int, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result < 0 or result >= upper:
        raise IndexError(f"{name}={result} is outside [0, {upper})")
    return result


def _float64_matrix(name: str, value: npt.ArrayLike, shape: tuple[int, int]) -> Float64Matrix:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values")
    return np.ascontiguousarray(array, dtype=np.float64)


def _float64_vector(name: str, value: npt.ArrayLike, size: int) -> Float64Vector:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 1 or array.size != size:
        raise ValueError(f"{name} must have shape ({size},), got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values")
    return np.ascontiguousarray(array, dtype=np.float64)


@dataclass(frozen=True)
class StateLayout:
    """Component-major ``[u; v]`` state layout with x-fast scalar indexing."""

    Nx: int
    Ny: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "Nx", _positive_int("Nx", self.Nx))
        object.__setattr__(self, "Ny", _positive_int("Ny", self.Ny))

    @property
    def N(self) -> int:
        return self.Nx * self.Ny

    @property
    def state_size(self) -> int:
        return 2 * self.N

    @property
    def field_shape(self) -> tuple[int, int]:
        return (self.Ny, self.Nx)

    @property
    def u_slice(self) -> slice:
        return slice(0, self.N)

    @property
    def v_slice(self) -> slice:
        return slice(self.N, 2 * self.N)

    def scalar_index(self, i: int, j: int) -> int:
        i_checked = _index("i", i, self.Nx)
        j_checked = _index("j", j, self.Ny)
        return i_checked + j_checked * self.Nx

    def scalar_ij(self, p: int) -> tuple[int, int]:
        p_checked = _index("p", p, self.N)
        j, i = divmod(p_checked, self.Nx)
        return i, j

    def pack(self, u: npt.ArrayLike, v: npt.ArrayLike) -> Float64Vector:
        u_array = _float64_matrix("u", u, self.field_shape)
        v_array = _float64_matrix("v", v, self.field_shape)
        return np.concatenate(
            [u_array.ravel(order="C"), v_array.ravel(order="C")]
        ).astype(np.float64, copy=False)

    def unpack(self, state: npt.ArrayLike) -> tuple[Float64Matrix, Float64Matrix]:
        vector = _float64_vector("state", state, self.state_size)
        u = np.ascontiguousarray(vector[self.u_slice].reshape(self.field_shape, order="C"))
        v = np.ascontiguousarray(vector[self.v_slice].reshape(self.field_shape, order="C"))
        return u, v

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "field_shape": [self.Ny, self.Nx],
            "flatten_order": "C",
            "scalar_index": "i+j*Nx",
            "state_order": ["u", "v"],
            "state_size": self.state_size,
        }


@dataclass(frozen=True)
class SubdomainLayout:
    """Uniform nonoverlapping rectangular decomposition with x-fast IDs."""

    grid: CellCenteredGrid
    nsub_x: int
    nsub_y: int

    def __post_init__(self) -> None:
        if not isinstance(self.grid, CellCenteredGrid):
            raise TypeError("grid must be CellCenteredGrid")
        nsub_x = _positive_int("nsub_x", self.nsub_x)
        nsub_y = _positive_int("nsub_y", self.nsub_y)
        if self.grid.Nx % nsub_x != 0:
            raise ValueError(
                f"Nx={self.grid.Nx} is not exactly divisible by nsub_x={nsub_x}"
            )
        if self.grid.Ny % nsub_y != 0:
            raise ValueError(
                f"Ny={self.grid.Ny} is not exactly divisible by nsub_y={nsub_y}"
            )
        object.__setattr__(self, "nsub_x", nsub_x)
        object.__setattr__(self, "nsub_y", nsub_y)

    @property
    def nsub(self) -> int:
        return self.nsub_x * self.nsub_y

    @property
    def Nx_local(self) -> int:
        return self.grid.Nx // self.nsub_x

    @property
    def Ny_local(self) -> int:
        return self.grid.Ny // self.nsub_y

    @property
    def N_local(self) -> int:
        return self.Nx_local * self.Ny_local

    @property
    def local_shape(self) -> tuple[int, int]:
        return (self.Ny_local, self.Nx_local)

    def sid(self, sx: int, sy: int) -> int:
        sx_checked = _index("sx", sx, self.nsub_x)
        sy_checked = _index("sy", sy, self.nsub_y)
        return sx_checked + sy_checked * self.nsub_x

    def subdomain_xy(self, sid: int) -> tuple[int, int]:
        sid_checked = _index("sid", sid, self.nsub)
        sy, sx = divmod(sid_checked, self.nsub_x)
        return sx, sy

    def global_slices(self, sid: int) -> tuple[slice, slice]:
        sx, sy = self.subdomain_xy(sid)
        i0 = sx * self.Nx_local
        j0 = sy * self.Ny_local
        return (
            slice(j0, j0 + self.Ny_local),
            slice(i0, i0 + self.Nx_local),
        )

    def owned_global_indices(self, sid: int) -> Int64Vector:
        j_slice, i_slice = self.global_slices(sid)
        i_values = np.arange(i_slice.start, i_slice.stop, dtype=np.int64)
        j_values = np.arange(j_slice.start, j_slice.stop, dtype=np.int64)
        indices = i_values[None, :] + j_values[:, None] * self.grid.Nx
        result = np.ascontiguousarray(indices.ravel(order="C"), dtype=np.int64)
        result.setflags(write=False)
        return result

    def side_owned_global_indices(self, sid: int, side: Side) -> Int64Vector:
        j_slice, i_slice = self.global_slices(sid)
        if side in ("west", "east"):
            i = i_slice.start if side == "west" else i_slice.stop - 1
            j = np.arange(j_slice.start, j_slice.stop, dtype=np.int64)
            result = i + j * self.grid.Nx
        elif side in ("south", "north"):
            j = j_slice.start if side == "south" else j_slice.stop - 1
            i = np.arange(i_slice.start, i_slice.stop, dtype=np.int64)
            result = i + j * self.grid.Nx
        else:
            raise ValueError(f"unsupported side {side!r}")
        output = np.ascontiguousarray(result, dtype=np.int64)
        output.setflags(write=False)
        return output

    @cached_property
    def _west_owned_local_indices(self) -> Int64Vector:
        result = np.arange(self.Ny_local, dtype=np.int64) * self.Nx_local
        output = np.ascontiguousarray(result, dtype=np.int64)
        output.setflags(write=False)
        return output

    @cached_property
    def _east_owned_local_indices(self) -> Int64Vector:
        result = self._west_owned_local_indices + (self.Nx_local - 1)
        output = np.ascontiguousarray(result, dtype=np.int64)
        output.setflags(write=False)
        return output

    @cached_property
    def _south_owned_local_indices(self) -> Int64Vector:
        output = np.arange(self.Nx_local, dtype=np.int64)
        output.setflags(write=False)
        return output

    @cached_property
    def _north_owned_local_indices(self) -> Int64Vector:
        result = self._south_owned_local_indices + (self.Ny_local - 1) * self.Nx_local
        output = np.ascontiguousarray(result, dtype=np.int64)
        output.setflags(write=False)
        return output

    def side_owned_local_indices(self, side: Side) -> Int64Vector:
        """Return the x-fast local owned strip for one side.

        West/east strips are ordered south-to-north and south/north strips are
        ordered west-to-east.  The returned cached templates are immutable.
        """

        if side == "west":
            return self._west_owned_local_indices
        if side == "east":
            return self._east_owned_local_indices
        if side == "south":
            return self._south_owned_local_indices
        if side == "north":
            return self._north_owned_local_indices
        raise ValueError(f"unsupported side {side!r}")

    def extract_scalar(self, q: npt.ArrayLike, sid: int) -> Float64Matrix:
        field = _float64_matrix("q", q, (self.grid.Ny, self.grid.Nx))
        j_slice, i_slice = self.global_slices(sid)
        return np.ascontiguousarray(field[j_slice, i_slice], dtype=np.float64)

    def scatter_scalar(self, locals_by_sid: Sequence[npt.ArrayLike]) -> Float64Matrix:
        if len(locals_by_sid) != self.nsub:
            raise ValueError(
                f"expected {self.nsub} local fields, got {len(locals_by_sid)}"
            )
        global_field = np.empty((self.grid.Ny, self.grid.Nx), dtype=np.float64)
        owner_count = np.zeros((self.grid.Ny, self.grid.Nx), dtype=np.int8)
        for sid, local in enumerate(locals_by_sid):
            local_array = _float64_matrix(f"locals_by_sid[{sid}]", local, self.local_shape)
            j_slice, i_slice = self.global_slices(sid)
            global_field[j_slice, i_slice] = local_array
            owner_count[j_slice, i_slice] += 1
        if not np.all(owner_count == 1):
            raise RuntimeError("subdomain scatter did not assign every cell exactly once")
        return global_field

    def boundary_class(self, sid: int) -> Literal["boundary_adjacent", "interior"]:
        sx, sy = self.subdomain_xy(sid)
        if sx in (0, self.nsub_x - 1) or sy in (0, self.nsub_y - 1):
            return "boundary_adjacent"
        return "interior"

    @cached_property
    def owner_map(self) -> npt.NDArray[np.int64]:
        owners = np.empty((self.grid.Ny, self.grid.Nx), dtype=np.int64)
        for sid in range(self.nsub):
            j_slice, i_slice = self.global_slices(sid)
            owners[j_slice, i_slice] = sid
        owners.setflags(write=False)
        return owners

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "nsub_x": self.nsub_x,
            "nsub_y": self.nsub_y,
            "nsub": self.nsub,
            "sid_order": "sx+sy*nsub_x",
            "local_shape": [self.Ny_local, self.Nx_local],
            "N_local": self.N_local,
        }


@dataclass(frozen=True)
class DDStateLayout:
    """Subdomain-major ``[u_s; v_s]`` state layout.

    The subdomain ID order is x-fast: ``sid = sx + sy*nsub_x``.  Within each
    local scalar field, cells retain the canonical x-fast C ordering.
    """

    subdomains: SubdomainLayout

    def __post_init__(self) -> None:
        if not isinstance(self.subdomains, SubdomainLayout):
            raise TypeError("subdomains must be SubdomainLayout")

    @property
    def N_local(self) -> int:
        return self.subdomains.N_local

    @property
    def local_state_size(self) -> int:
        return 2 * self.N_local

    @property
    def state_size(self) -> int:
        return 2 * self.subdomains.grid.N

    @property
    def nsub(self) -> int:
        return self.subdomains.nsub

    def state_slice(self, sid: int) -> slice:
        sid_checked = _index("sid", sid, self.nsub)
        start = sid_checked * self.local_state_size
        return slice(start, start + self.local_state_size)

    def u_slice(self, sid: int) -> slice:
        state = self.state_slice(sid)
        return slice(state.start, state.start + self.N_local)

    def v_slice(self, sid: int) -> slice:
        state = self.state_slice(sid)
        return slice(state.start + self.N_local, state.stop)

    @cached_property
    def dd_gather_from_canonical(self) -> Int64Vector:
        """Indices satisfying ``state_dd = state_canonical[gather]``."""

        N_global = self.subdomains.grid.N
        chunks: list[Int64Vector] = []
        for sid in range(self.nsub):
            owned = self.subdomains.owned_global_indices(sid)
            chunks.extend((owned, N_global + owned))
        gather = np.ascontiguousarray(np.concatenate(chunks), dtype=np.int64)
        gather.setflags(write=False)
        return gather

    @cached_property
    def canonical_gather_from_dd(self) -> Int64Vector:
        """Indices satisfying ``state_canonical = state_dd[gather]``."""

        gather = np.empty(self.state_size, dtype=np.int64)
        gather[self.dd_gather_from_canonical] = np.arange(
            self.state_size, dtype=np.int64
        )
        gather = np.ascontiguousarray(gather, dtype=np.int64)
        gather.setflags(write=False)
        return gather

    def from_canonical(self, state_canonical: npt.ArrayLike) -> Float64Vector:
        """Return a new contiguous DD-ordered state."""

        canonical = _float64_vector(
            "state_canonical", state_canonical, self.state_size
        )
        return np.ascontiguousarray(
            canonical[self.dd_gather_from_canonical], dtype=np.float64
        )

    def to_canonical(self, state_dd: npt.ArrayLike) -> Float64Vector:
        """Return a new contiguous canonical component-major state."""

        dd_state = _float64_vector("state_dd", state_dd, self.state_size)
        return np.ascontiguousarray(
            dd_state[self.canonical_gather_from_dd], dtype=np.float64
        )

    def local_state_view(self, state_dd: np.ndarray, sid: int) -> Float64Vector:
        """Return the requested local block without copying a valid DD state."""

        sid_checked = _index("sid", sid, self.nsub)
        if not isinstance(state_dd, np.ndarray):
            raise TypeError("state_dd must be a NumPy array")
        if state_dd.ndim != 1 or state_dd.size != self.state_size:
            raise ValueError(
                f"state_dd must have shape ({self.state_size},), got {state_dd.shape}"
            )
        if state_dd.dtype != np.float64:
            raise TypeError("state_dd must have dtype float64")
        if not state_dd.flags.c_contiguous:
            raise ValueError("state_dd must be C-contiguous")
        return state_dd[self.state_slice(sid_checked)]

    def local_u_view(self, state_dd: np.ndarray, sid: int) -> Float64Vector:
        local = self.local_state_view(state_dd, sid)
        return local[: self.N_local]

    def local_v_view(self, state_dd: np.ndarray, sid: int) -> Float64Vector:
        local = self.local_state_view(state_dd, sid)
        return local[self.N_local :]

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "ordering": "subdomain-major_[u_s;v_s]",
            "sid_order": "sx+sy*nsub_x",
            "local_scalar_ordering": "x-fast_C-order",
            "nsub_x": self.subdomains.nsub_x,
            "nsub_y": self.subdomains.nsub_y,
            "nsub": self.nsub,
            "local_shape": [
                self.subdomains.Ny_local,
                self.subdomains.Nx_local,
            ],
            "N_local": self.N_local,
            "local_state_size": self.local_state_size,
            "state_size": self.state_size,
            "dd_gather_from_canonical_sha256": sha256_array(
                self.dd_gather_from_canonical
            ),
            "canonical_gather_from_dd_sha256": sha256_array(
                self.canonical_gather_from_dd
            ),
        }


@dataclass(frozen=True)
class ReducedLayout:
    """Uniform subdomain-major ``[z_u_s; z_v_s]`` reduced-coordinate layout."""

    nsub: int
    r_u: int
    r_v: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "nsub", _positive_int("nsub", self.nsub))
        object.__setattr__(self, "r_u", _positive_int("r_u", self.r_u))
        object.__setattr__(self, "r_v", _positive_int("r_v", self.r_v))

    @property
    def local_size(self) -> int:
        return self.r_u + self.r_v

    @property
    def size(self) -> int:
        return self.nsub * self.local_size

    def state_slice(self, sid: int) -> slice:
        try:
            sid_checked = _index("sid", sid, self.nsub)
        except IndexError as error:
            raise ValueError(str(error)) from error
        start = sid_checked * self.local_size
        return slice(start, start + self.local_size)

    def u_slice(self, sid: int) -> slice:
        state = self.state_slice(sid)
        return slice(state.start, state.start + self.r_u)

    def v_slice(self, sid: int) -> slice:
        state = self.state_slice(sid)
        return slice(state.start + self.r_u, state.stop)

    def local_slice(self, field: FieldName, sid: int) -> slice:
        if field == "u":
            return self.u_slice(sid)
        if field == "v":
            return self.v_slice(sid)
        raise ValueError(f"field must be 'u' or 'v', got {field!r}")

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            "nsub": self.nsub,
            "r_u": self.r_u,
            "r_v": self.r_v,
            "local_size": self.local_size,
            "size": self.size,
            "ordering": "subdomain-major_[z_u_s;z_v_s]",
            "sid_order": "ascending_sid_inherited_from_DDStateLayout",
        }
