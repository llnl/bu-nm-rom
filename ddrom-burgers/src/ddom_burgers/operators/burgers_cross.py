"""Boundary-independent Burgers evaluation on scalar cross states.

Scalar cross vectors use ``[owned, west, east, south, north]`` ordering with
one face-neighbor layer and no corner entries.  The fixed sparse patterns in
this module describe local cross-Jacobian support only; numerical values remain
state dependent.
"""

from __future__ import annotations

from dataclasses import InitVar, dataclass, field
import math
import numbers
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

try:
    from numba import njit as _njit
except ImportError:
    # FOM and DD-FOM retain the NumPy/SciPy path and do not require Numba.
    def _njit(**options: object) -> Any:
        del options

        def preserve_python_function(function: Any) -> Any:
            return function

        return preserve_python_function

from ..grid import CellCenteredGrid
from ..metadata import sha256_array, stable_json_hash
from .convection import (
    ConvectionEvaluation,
    ConvectionFixedJacobianPlan,
    ConvectionFixedJacobianWorkspace,
    ConvectionLinearizationCache,
    ConvectionOperator,
)
from .diffusion import DiffusionEvaluation, DiffusionOperator
from .face_maps import FaceConnectivity, build_face_connectivity

Float64Vector = npt.NDArray[np.float64]
Int64Vector = npt.NDArray[np.int64]


@_njit(cache=False, fastmath=False, parallel=False, inline="always")
def _smooth_split_scalar(
    velocity: float,
    epsilon_squared: float,
) -> tuple[float, float, float, float]:
    speed = math.sqrt(velocity * velocity + epsilon_squared)
    ratio = velocity / speed
    positive = 0.5 * (velocity + speed)
    negative = 0.5 * (velocity - speed)
    dpositive = 0.5 * (1.0 + ratio)
    dnegative = 0.5 * (1.0 - ratio)
    return positive, negative, dpositive, dnegative


@_njit(cache=False, fastmath=False, parallel=False)
def _residual_and_fixed_jacobian_fused_kernel(
    u_cross: Float64Vector,
    v_cross: Float64Vector,
    u_old_owned: Float64Vector,
    v_old_owned: Float64Vector,
    dt: float,
    epsilon_squared: float,
    center_indices: Int64Vector,
    west_indices: Int64Vector,
    east_indices: Int64Vector,
    south_indices: Int64Vector,
    north_indices: Int64Vector,
    divergence_x_minus: Float64Vector,
    divergence_x_plus: Float64Vector,
    divergence_y_minus: Float64Vector,
    divergence_y_plus: Float64Vector,
    diagonal_west_slots: Int64Vector,
    diagonal_center_slots: Int64Vector,
    diagonal_east_slots: Int64Vector,
    diagonal_south_slots: Int64Vector,
    diagonal_north_slots: Int64Vector,
    vertical_south_slots: Int64Vector,
    vertical_center_slots: Int64Vector,
    vertical_north_slots: Int64Vector,
    horizontal_west_slots: Int64Vector,
    horizontal_center_slots: Int64Vector,
    horizontal_east_slots: Int64Vector,
    divergence_velocity_u_west: Float64Vector,
    divergence_velocity_u_east: Float64Vector,
    divergence_velocity_v_south: Float64Vector,
    divergence_velocity_v_north: Float64Vector,
    owned_center_values: Float64Vector,
    laplacian_indptr: Int64Vector,
    laplacian_indices: Int64Vector,
    laplacian_data: Float64Vector,
    nu: float,
    diffusion_fixed_data: Float64Vector,
    residual_u_out: Float64Vector,
    residual_v_out: Float64Vector,
    jacobian_uu_data_out: Float64Vector,
    jacobian_uv_data_out: Float64Vector,
    jacobian_vu_data_out: Float64Vector,
    jacobian_vv_data_out: Float64Vector,
) -> int:
    """Fuse local Burgers residual and fixed-data writes cell by cell."""

    inverse_dt = 1.0 / dt
    for cell in range(center_indices.size):
        center = center_indices[cell]
        west = west_indices[cell]
        east = east_indices[cell]
        south = south_indices[cell]
        north = north_indices[cell]

        u_center = u_cross[center]
        u_west = u_cross[west]
        u_east = u_cross[east]
        u_south = u_cross[south]
        u_north = u_cross[north]
        v_center = v_cross[center]
        v_west = v_cross[west]
        v_east = v_cross[east]
        v_south = v_cross[south]
        v_north = v_cross[north]
        old_u = u_old_owned[cell]
        old_v = v_old_owned[cell]
        if not (
            math.isfinite(u_center)
            and math.isfinite(u_west)
            and math.isfinite(u_east)
            and math.isfinite(u_south)
            and math.isfinite(u_north)
            and math.isfinite(v_center)
            and math.isfinite(v_west)
            and math.isfinite(v_east)
            and math.isfinite(v_south)
            and math.isfinite(v_north)
            and math.isfinite(old_u)
            and math.isfinite(old_v)
        ):
            return cell + 1

        velocity_x_west = 0.5 * (u_west + u_center)
        velocity_x_east = 0.5 * (u_center + u_east)
        velocity_y_south = 0.5 * (v_south + v_center)
        velocity_y_north = 0.5 * (v_center + v_north)

        (
            positive_x_west,
            negative_x_west,
            dpositive_x_west,
            dnegative_x_west,
        ) = _smooth_split_scalar(velocity_x_west, epsilon_squared)
        (
            positive_x_east,
            negative_x_east,
            dpositive_x_east,
            dnegative_x_east,
        ) = _smooth_split_scalar(velocity_x_east, epsilon_squared)
        (
            positive_y_south,
            negative_y_south,
            dpositive_y_south,
            dnegative_y_south,
        ) = _smooth_split_scalar(velocity_y_south, epsilon_squared)
        (
            positive_y_north,
            negative_y_north,
            dpositive_y_north,
            dnegative_y_north,
        ) = _smooth_split_scalar(velocity_y_north, epsilon_squared)

        flux_x_west_u = (
            positive_x_west * u_west
            + negative_x_west * u_center
        )
        flux_x_east_u = (
            positive_x_east * u_center
            + negative_x_east * u_east
        )
        flux_y_south_u = (
            positive_y_south * u_south
            + negative_y_south * u_center
        )
        flux_y_north_u = (
            positive_y_north * u_center
            + negative_y_north * u_north
        )
        flux_x_west_v = (
            positive_x_west * v_west
            + negative_x_west * v_center
        )
        flux_x_east_v = (
            positive_x_east * v_center
            + negative_x_east * v_east
        )
        flux_y_south_v = (
            positive_y_south * v_south
            + negative_y_south * v_center
        )
        flux_y_north_v = (
            positive_y_north * v_center
            + negative_y_north * v_north
        )

        dx_minus = divergence_x_minus[cell]
        dx_plus = divergence_x_plus[cell]
        dy_minus = divergence_y_minus[cell]
        dy_plus = divergence_y_plus[cell]
        flux_divergence_u = (
            dx_minus * flux_x_west_u + dx_plus * flux_x_east_u
        ) + (
            dy_minus * flux_y_south_u + dy_plus * flux_y_north_u
        )
        flux_divergence_v = (
            dx_minus * flux_x_west_v + dx_plus * flux_x_east_v
        ) + (
            dy_minus * flux_y_south_v + dy_plus * flux_y_north_v
        )
        velocity_divergence = (
            dx_minus * velocity_x_west + dx_plus * velocity_x_east
        ) + (
            dy_minus * velocity_y_south + dy_plus * velocity_y_north
        )
        convection_u = flux_divergence_u - u_center * velocity_divergence
        convection_v = flux_divergence_v - v_center * velocity_divergence

        laplacian_u = 0.0
        laplacian_v = 0.0
        for data_slot in range(
            laplacian_indptr[cell],
            laplacian_indptr[cell + 1],
        ):
            column = laplacian_indices[data_slot]
            coefficient = laplacian_data[data_slot]
            laplacian_u += coefficient * u_cross[column]
            laplacian_v += coefficient * v_cross[column]
        spatial_u = convection_u - nu * laplacian_u
        spatial_v = convection_v - nu * laplacian_v
        residual_u = (u_center - old_u) / dt + spatial_u
        residual_v = (v_center - old_v) / dt + spatial_v
        residual_u_out[cell] = residual_u
        residual_v_out[cell] = residual_v

        diagonal_west = diagonal_west_slots[cell]
        diagonal_center = diagonal_center_slots[cell]
        diagonal_east = diagonal_east_slots[cell]
        diagonal_south = diagonal_south_slots[cell]
        diagonal_north = diagonal_north_slots[cell]
        vertical_south = vertical_south_slots[cell]
        vertical_center = vertical_center_slots[cell]
        vertical_north = vertical_north_slots[cell]
        horizontal_west = horizontal_west_slots[cell]
        horizontal_center = horizontal_center_slots[cell]
        horizontal_east = horizontal_east_slots[cell]

        sensitivity_x_west_u = (
            dpositive_x_west * u_west
            + dnegative_x_west * u_center
        )
        sensitivity_x_east_u = (
            dpositive_x_east * u_center
            + dnegative_x_east * u_east
        )
        uu_center = (
            0.5 * sensitivity_x_west_u + negative_x_west
        ) * dx_minus
        jacobian_uu_data_out[diagonal_east] = (
            0.5 * sensitivity_x_east_u + negative_x_east
        ) * dx_plus
        jacobian_uu_data_out[diagonal_west] = (
            0.5 * sensitivity_x_west_u + positive_x_west
        ) * dx_minus
        uu_center += (
            0.5 * sensitivity_x_east_u + positive_x_east
        ) * dx_plus
        jacobian_uu_data_out[diagonal_south] = positive_y_south * dy_minus
        jacobian_uu_data_out[diagonal_north] = negative_y_north * dy_plus
        uu_center += (
            negative_y_south * dy_minus
            + positive_y_north * dy_plus
        )
        jacobian_uu_data_out[diagonal_west] -= (
            u_center * divergence_velocity_u_west[cell]
        )
        jacobian_uu_data_out[diagonal_east] -= (
            u_center * divergence_velocity_u_east[cell]
        )
        uu_center -= velocity_divergence * owned_center_values[cell]

        sensitivity_y_south_u = (
            dpositive_y_south * u_south
            + dnegative_y_south * u_center
        )
        sensitivity_y_north_u = (
            dpositive_y_north * u_center
            + dnegative_y_north * u_north
        )
        uv_south = 0.5 * sensitivity_y_south_u * dy_minus
        uv_north = 0.5 * sensitivity_y_north_u * dy_plus
        jacobian_uv_data_out[vertical_center] = uv_south + uv_north
        jacobian_uv_data_out[vertical_south] = uv_south - (
            u_center * divergence_velocity_v_south[cell]
        )
        jacobian_uv_data_out[vertical_north] = uv_north - (
            u_center * divergence_velocity_v_north[cell]
        )

        sensitivity_x_west_v = (
            dpositive_x_west * v_west
            + dnegative_x_west * v_center
        )
        sensitivity_x_east_v = (
            dpositive_x_east * v_center
            + dnegative_x_east * v_east
        )
        vu_west = 0.5 * sensitivity_x_west_v * dx_minus
        vu_east = 0.5 * sensitivity_x_east_v * dx_plus
        jacobian_vu_data_out[horizontal_center] = vu_west + vu_east
        jacobian_vu_data_out[horizontal_west] = vu_west - (
            v_center * divergence_velocity_u_west[cell]
        )
        jacobian_vu_data_out[horizontal_east] = vu_east - (
            v_center * divergence_velocity_u_east[cell]
        )

        vv_center = negative_x_west * dx_minus
        jacobian_vv_data_out[diagonal_east] = negative_x_east * dx_plus
        jacobian_vv_data_out[diagonal_west] = positive_x_west * dx_minus
        vv_center += positive_x_east * dx_plus
        sensitivity_y_south_v = (
            dpositive_y_south * v_south
            + dnegative_y_south * v_center
        )
        sensitivity_y_north_v = (
            dpositive_y_north * v_center
            + dnegative_y_north * v_north
        )
        vv_center += (
            0.5 * sensitivity_y_south_v + negative_y_south
        ) * dy_minus + (
            0.5 * sensitivity_y_north_v + positive_y_north
        ) * dy_plus
        jacobian_vv_data_out[diagonal_north] = (
            0.5 * sensitivity_y_north_v + negative_y_north
        ) * dy_plus
        jacobian_vv_data_out[diagonal_south] = (
            0.5 * sensitivity_y_south_v + positive_y_south
        ) * dy_minus
        jacobian_vv_data_out[diagonal_south] -= (
            v_center * divergence_velocity_v_south[cell]
        )
        jacobian_vv_data_out[diagonal_north] -= (
            v_center * divergence_velocity_v_north[cell]
        )
        vv_center -= velocity_divergence * owned_center_values[cell]

        jacobian_uu_data_out[diagonal_center] = (
            uu_center + owned_center_values[cell] * inverse_dt
            - diffusion_fixed_data[diagonal_center]
        )
        jacobian_vv_data_out[diagonal_center] = (
            vv_center + owned_center_values[cell] * inverse_dt
            - diffusion_fixed_data[diagonal_center]
        )
        jacobian_uu_data_out[diagonal_west] -= (
            diffusion_fixed_data[diagonal_west]
        )
        jacobian_uu_data_out[diagonal_east] -= (
            diffusion_fixed_data[diagonal_east]
        )
        jacobian_uu_data_out[diagonal_south] -= (
            diffusion_fixed_data[diagonal_south]
        )
        jacobian_uu_data_out[diagonal_north] -= (
            diffusion_fixed_data[diagonal_north]
        )
        jacobian_vv_data_out[diagonal_west] -= (
            diffusion_fixed_data[diagonal_west]
        )
        jacobian_vv_data_out[diagonal_east] -= (
            diffusion_fixed_data[diagonal_east]
        )
        jacobian_vv_data_out[diagonal_south] -= (
            diffusion_fixed_data[diagonal_south]
        )
        jacobian_vv_data_out[diagonal_north] -= (
            diffusion_fixed_data[diagonal_north]
        )

        if not (
            math.isfinite(residual_u)
            and math.isfinite(residual_v)
            and math.isfinite(jacobian_uu_data_out[diagonal_west])
            and math.isfinite(jacobian_uu_data_out[diagonal_center])
            and math.isfinite(jacobian_uu_data_out[diagonal_east])
            and math.isfinite(jacobian_uu_data_out[diagonal_south])
            and math.isfinite(jacobian_uu_data_out[diagonal_north])
            and math.isfinite(jacobian_uv_data_out[vertical_south])
            and math.isfinite(jacobian_uv_data_out[vertical_center])
            and math.isfinite(jacobian_uv_data_out[vertical_north])
            and math.isfinite(jacobian_vu_data_out[horizontal_west])
            and math.isfinite(jacobian_vu_data_out[horizontal_center])
            and math.isfinite(jacobian_vu_data_out[horizontal_east])
            and math.isfinite(jacobian_vv_data_out[diagonal_west])
            and math.isfinite(jacobian_vv_data_out[diagonal_center])
            and math.isfinite(jacobian_vv_data_out[diagonal_east])
            and math.isfinite(jacobian_vv_data_out[diagonal_south])
            and math.isfinite(jacobian_vv_data_out[diagonal_north])
        ):
            return cell + 1

    return 0


def _positive_float(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _positive_dimension(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be positive")
    return result


def _finite_vector(
    name: str,
    value: npt.ArrayLike,
    *,
    size: int,
) -> Float64Vector:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains nonfinite values")
    return np.ascontiguousarray(result, dtype=np.float64)


def _readonly_float64_vector(
    name: str,
    value: npt.ArrayLike,
    *,
    size: int,
) -> Float64Vector:
    result = _finite_vector(name, value, size=size).copy()
    result.setflags(write=False)
    return result


def _runtime_float64_vector(
    name: str,
    value: object,
    *,
    size: int,
    writeable: bool,
) -> Float64Vector:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if value.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {value.shape}")
    if value.dtype != np.float64:
        raise TypeError(f"{name} must have dtype float64")
    if not value.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if writeable and not value.flags.writeable:
        raise ValueError(f"{name} must be writeable")
    return value


def _canonical_sparse_copy(
    matrix: sp.spmatrix,
    *,
    shape: tuple[int, int] | None = None,
    name: str,
) -> sp.csr_matrix:
    if not sp.issparse(matrix):
        raise TypeError(f"{name} must be a SciPy sparse matrix")
    result = sp.csr_matrix(matrix, dtype=np.float64, copy=True)
    if shape is not None and result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.all(np.isfinite(result.data)):
        raise ValueError(f"{name} contains nonfinite entries")
    result.sum_duplicates()
    if not np.all(np.isfinite(result.data)):
        raise ValueError(f"{name} contains nonfinite entries")
    result.eliminate_zeros()
    result.sort_indices()
    return result


def _structural_csr(matrix: sp.spmatrix, *, name: str) -> sp.csr_matrix:
    result = _canonical_sparse_copy(matrix, name=name)
    result.data = np.ones(result.nnz, dtype=np.float64)
    return result


@dataclass(frozen=True)
class FixedCSRPattern:
    """Canonical state-independent CSR support and row-major lookup keys."""

    matrix: InitVar[sp.spmatrix]
    shape: tuple[int, int] = field(init=False)
    indptr: Int64Vector = field(init=False)
    indices: Int64Vector = field(init=False)
    row_of_data: Int64Vector = field(init=False)
    keys: Int64Vector = field(init=False)

    def __post_init__(self, matrix: sp.spmatrix) -> None:
        structural = _structural_csr(matrix, name="matrix")
        nrows = _positive_dimension("matrix row count", structural.shape[0])
        ncols = _positive_dimension("matrix column count", structural.shape[1])
        if nrows * ncols > np.iinfo(np.int64).max:
            raise ValueError("matrix shape is too large for int64 row-major keys")

        indptr = np.array(structural.indptr, dtype=np.int64, order="C", copy=True)
        indices = np.array(
            structural.indices, dtype=np.int64, order="C", copy=True
        )
        row_widths = np.diff(indptr)
        row_of_data = np.repeat(
            np.arange(nrows, dtype=np.int64), row_widths
        )
        keys = np.ascontiguousarray(
            row_of_data * np.int64(ncols) + indices,
            dtype=np.int64,
        )
        if keys.size > 1 and np.any(keys[1:] <= keys[:-1]):
            raise ValueError("matrix support must be strictly row-major ordered")
        for value in (indptr, indices, row_of_data, keys):
            value.setflags(write=False)

        object.__setattr__(self, "shape", (nrows, ncols))
        object.__setattr__(self, "indptr", indptr)
        object.__setattr__(self, "indices", indices)
        object.__setattr__(self, "row_of_data", row_of_data)
        object.__setattr__(self, "keys", keys)

    @classmethod
    def from_matrix(cls, matrix: sp.spmatrix) -> "FixedCSRPattern":
        return cls(matrix)

    @classmethod
    def from_sparse(cls, matrix: sp.spmatrix) -> "FixedCSRPattern":
        return cls(matrix)

    @property
    def nnz(self) -> int:
        return int(self.indices.size)

    @property
    def row_widths(self) -> Int64Vector:
        result = np.ascontiguousarray(np.diff(self.indptr), dtype=np.int64)
        result.setflags(write=False)
        return result

    def _embedding_output(self, out: np.ndarray | None) -> Float64Vector:
        if out is None:
            return np.empty(self.nnz, dtype=np.float64)
        if not isinstance(out, np.ndarray):
            raise TypeError("out must be a NumPy array")
        if out.shape != (self.nnz,):
            raise ValueError(f"out must have shape ({self.nnz},), got {out.shape}")
        if out.dtype != np.float64:
            raise TypeError("out must have dtype float64")
        if not out.flags.c_contiguous:
            raise ValueError("out must be C-contiguous")
        if not out.flags.writeable:
            raise ValueError("out must be writeable")
        return out

    def embed(
        self,
        matrix: sp.spmatrix,
        out: np.ndarray | None = None,
    ) -> Float64Vector:
        """Project one setup-time operator into fixed CSR data positions."""

        runtime = _canonical_sparse_copy(
            matrix,
            shape=self.shape,
            name="matrix",
        )
        result = self._embedding_output(out)
        result.fill(0.0)
        if runtime.nnz == 0:
            return result

        row_widths = np.diff(runtime.indptr)
        runtime_rows = np.repeat(
            np.arange(self.shape[0], dtype=np.int64),
            row_widths,
        )
        runtime_columns = np.asarray(runtime.indices, dtype=np.int64)
        runtime_keys = (
            runtime_rows * np.int64(self.shape[1]) + runtime_columns
        )
        positions = np.searchsorted(self.keys, runtime_keys)
        matched = positions < self.nnz
        if np.any(matched):
            matched_indices = np.flatnonzero(matched)
            matched[matched_indices] = (
                self.keys[positions[matched_indices]]
                == runtime_keys[matched_indices]
            )
        if not np.all(matched):
            first = int(np.flatnonzero(~matched)[0])
            row = int(runtime_rows[first])
            column = int(runtime_columns[first])
            raise ValueError(
                f"runtime entry ({row}, {column}) lies outside fixed support"
            )
        np.add.at(result, positions, runtime.data)
        return result

    def csr_from_data(
        self,
        data: npt.ArrayLike,
        *,
        eliminate_zeros: bool = False,
    ) -> sp.csr_matrix:
        values = _finite_vector("data", data, size=self.nnz)
        result = sp.csr_matrix(
            (
                values.copy(),
                self.indices.copy(),
                self.indptr.copy(),
            ),
            shape=self.shape,
            dtype=np.float64,
        )
        if eliminate_zeros:
            result.eliminate_zeros()
            result.sort_indices()
        return result

    def _canonical_payload(self) -> dict[str, object]:
        row_widths = self.row_widths
        return {
            "shape": list(self.shape),
            "nnz": self.nnz,
            "row_width_min": int(row_widths.min()),
            "row_width_max": int(row_widths.max()),
            "row_widths_sha256": sha256_array(row_widths),
            "indptr_sha256": sha256_array(self.indptr),
            "indices_sha256": sha256_array(self.indices),
            "keys_sha256": sha256_array(self.keys),
        }

    def pattern_hash(self) -> str:
        return stable_json_hash(self._canonical_payload())

    def to_canonical_dict(self) -> dict[str, object]:
        result = self._canonical_payload()
        result["pattern_sha256"] = self.pattern_hash()
        return result


@dataclass(frozen=True)
class CrossJacobianStructure:
    """Fixed 5/3/3/5 block support for one owned residual cross."""

    uu: FixedCSRPattern
    uv: FixedCSRPattern
    vu: FixedCSRPattern
    vv: FixedCSRPattern

    def __post_init__(self) -> None:
        patterns = {
            "uu": (self.uu, 5),
            "uv": (self.uv, 3),
            "vu": (self.vu, 3),
            "vv": (self.vv, 5),
        }
        shape: tuple[int, int] | None = None
        for name, (pattern, expected_width) in patterns.items():
            if not isinstance(pattern, FixedCSRPattern):
                raise TypeError(f"{name} must be FixedCSRPattern")
            if shape is None:
                shape = pattern.shape
            elif pattern.shape != shape:
                raise ValueError("all cross-Jacobian patterns must share one shape")
            if not np.all(pattern.row_widths == expected_width):
                raise ValueError(
                    f"{name} pattern must have exactly {expected_width} entries per row"
                )

    @property
    def shape(self) -> tuple[int, int]:
        return self.uu.shape

    def to_canonical_dict(self) -> dict[str, object]:
        return {
            name: pattern.to_canonical_dict()
            for name, pattern in (
                ("uu", self.uu),
                ("uv", self.uv),
                ("vu", self.vu),
                ("vv", self.vv),
            )
        }


@dataclass
class FixedCrossJacobianWorkspace:
    """Reusable sequential buffers for one direct fixed cross evaluation."""

    uu: Float64Vector
    uv: Float64Vector
    vu: Float64Vector
    vv: Float64Vector
    convection: ConvectionFixedJacobianWorkspace

    @classmethod
    def create(
        cls,
        structure: CrossJacobianStructure,
        convection_plan: ConvectionFixedJacobianPlan,
    ) -> "FixedCrossJacobianWorkspace":
        return cls(
            uu=np.empty(structure.uu.nnz, dtype=np.float64),
            uv=np.empty(structure.uv.nnz, dtype=np.float64),
            vu=np.empty(structure.vu.nnz, dtype=np.float64),
            vv=np.empty(structure.vv.nnz, dtype=np.float64),
            convection=ConvectionFixedJacobianWorkspace.create(
                convection_plan
            ),
        )

    def validate(
        self,
        structure: CrossJacobianStructure,
        convection_plan: ConvectionFixedJacobianPlan,
    ) -> None:
        for name in ("uu", "uv", "vu", "vv"):
            value = getattr(self, name)
            pattern = getattr(structure, name)
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{name} workspace data must be a NumPy array")
            if value.shape != (pattern.nnz,):
                raise ValueError(
                    f"{name} workspace data must have shape ({pattern.nnz},)"
                )
            if value.dtype != np.float64:
                raise TypeError(f"{name} workspace data must have dtype float64")
            if not value.flags.c_contiguous or not value.flags.writeable:
                raise ValueError(
                    f"{name} workspace data must be contiguous and writeable"
                )
        values = (self.uu, self.uv, self.vu, self.vv)
        for index, left in enumerate(values):
            for right in values[index + 1 :]:
                if np.shares_memory(left, right):
                    raise ValueError(
                        "fixed Jacobian workspace blocks must not share memory"
                    )
        self.convection.validate(convection_plan)


@dataclass(frozen=True)
class SpatialEvaluation:
    """Spatial convection and diffusion values on the owned cells."""

    convection: ConvectionEvaluation
    diffusion_u: DiffusionEvaluation
    diffusion_v: DiffusionEvaluation
    spatial_u: Float64Vector
    spatial_v: Float64Vector

    def __post_init__(self) -> None:
        for name in ("spatial_u", "spatial_v"):
            value = np.ascontiguousarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 1 or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite one-dimensional array")
            value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class CrossResidualEvaluation:
    """Backward-Euler residual values without Jacobian construction."""

    residual_u: Float64Vector
    residual_v: Float64Vector
    spatial: SpatialEvaluation

    def __post_init__(self) -> None:
        if not isinstance(self.spatial, SpatialEvaluation):
            raise TypeError("spatial must be SpatialEvaluation")
        size = int(self.spatial.spatial_u.size)
        object.__setattr__(
            self,
            "residual_u",
            _readonly_float64_vector(
                "residual_u",
                self.residual_u,
                size=size,
            ),
        )
        object.__setattr__(
            self,
            "residual_v",
            _readonly_float64_vector(
                "residual_v",
                self.residual_v,
                size=size,
            ),
        )


@dataclass(frozen=True)
class BurgersCrossLinearizationCache:
    """One-state local cache used only by delayed fixed-Jacobian assembly."""

    convection: ConvectionLinearizationCache
    dt: float
    operator_token: object

    def __post_init__(self) -> None:
        if not isinstance(self.convection, ConvectionLinearizationCache):
            raise TypeError("convection must be ConvectionLinearizationCache")
        object.__setattr__(self, "dt", _positive_float("dt", self.dt))


def _cross_jacobian_structure(
    connectivity: FaceConnectivity,
    convection: ConvectionOperator,
    diffusion: DiffusionOperator,
) -> CrossJacobianStructure:
    divergence_y = _structural_csr(
        connectivity.divergence_y,
        name="divergence_y",
    )
    face_velocity_y = _structural_csr(
        convection.face_velocity_y_cross,
        name="face_velocity_y_cross",
    )
    divergence_x = _structural_csr(
        connectivity.divergence_x,
        name="divergence_x",
    )
    face_velocity_x = _structural_csr(
        convection.face_velocity_x_cross,
        name="face_velocity_x_cross",
    )
    uv_support = (divergence_y @ face_velocity_y).tocsr()
    vu_support = (divergence_x @ face_velocity_x).tocsr()
    return CrossJacobianStructure(
        uu=FixedCSRPattern(diffusion.laplacian_cross),
        uv=FixedCSRPattern(uv_support),
        vu=FixedCSRPattern(vu_support),
        vv=FixedCSRPattern(diffusion.laplacian_cross),
    )


def _fixed_slots(
    pattern: FixedCSRPattern,
    rows: Int64Vector,
    columns: Int64Vector,
) -> Int64Vector:
    keys = rows * np.int64(pattern.shape[1]) + columns
    slots = np.searchsorted(pattern.keys, keys)
    if np.any(slots >= pattern.nnz) or not np.array_equal(
        pattern.keys[slots],
        keys,
    ):
        raise RuntimeError("semantic Jacobian entry is outside fixed support")
    return np.ascontiguousarray(slots, dtype=np.int64)


def _sparse_values_at(
    matrix: sp.spmatrix,
    rows: Int64Vector,
    columns: Int64Vector,
) -> Float64Vector:
    canonical = _canonical_sparse_copy(matrix, name="matrix")
    row_of_data = np.repeat(
        np.arange(canonical.shape[0], dtype=np.int64),
        np.diff(canonical.indptr),
    )
    keys = row_of_data * np.int64(canonical.shape[1]) + canonical.indices
    requested = rows * np.int64(canonical.shape[1]) + columns
    positions = np.searchsorted(keys, requested)
    if np.any(positions >= keys.size) or not np.array_equal(
        keys[positions],
        requested,
    ):
        raise RuntimeError("required setup coefficient is absent")
    return np.ascontiguousarray(canonical.data[positions], dtype=np.float64)


def _build_convection_fixed_jacobian_plan(
    connectivity: FaceConnectivity,
    convection: ConvectionOperator,
    structure: CrossJacobianStructure,
) -> ConvectionFixedJacobianPlan:
    """Build semantic face/neighbor maps once; runtime performs no searches."""

    n = connectivity.grid.N
    rows = np.arange(n, dtype=np.int64)
    dx = connectivity.divergence_x
    dy = connectivity.divergence_y
    if not np.all(np.diff(dx.indptr) == 2) or not np.all(
        np.diff(dy.indptr) == 2
    ):
        raise RuntimeError("each owned row must use two faces per direction")
    x_faces = np.asarray(dx.indices, dtype=np.int64).reshape(n, 2)
    y_faces = np.asarray(dy.indices, dtype=np.int64).reshape(n, 2)
    x_values = np.asarray(dx.data, dtype=np.float64).reshape(n, 2)
    y_values = np.asarray(dy.data, dtype=np.float64).reshape(n, 2)
    x_minus_faces = np.ascontiguousarray(x_faces[:, 0])
    x_plus_faces = np.ascontiguousarray(x_faces[:, 1])
    y_minus_faces = np.ascontiguousarray(y_faces[:, 0])
    y_plus_faces = np.ascontiguousarray(y_faces[:, 1])

    center_columns = rows
    west_columns = connectivity.x_left_indices[x_minus_faces]
    east_columns = connectivity.x_right_indices[x_plus_faces]
    south_columns = connectivity.y_bottom_indices[y_minus_faces]
    north_columns = connectivity.y_top_indices[y_plus_faces]
    semantic_columns = np.column_stack(
        (
            west_columns,
            center_columns,
            east_columns,
            south_columns,
            north_columns,
        )
    )
    if any(np.unique(row).size != 5 for row in semantic_columns):
        raise RuntimeError("local cross semantic columns must be distinct")
    if (
        not np.array_equal(structure.uu.indptr, structure.vv.indptr)
        or not np.array_equal(structure.uu.indices, structure.vv.indices)
    ):
        raise RuntimeError("uu and vv fixed structures must be identical")

    central_x = convection.face_velocity_x_cross
    central_y = convection.face_velocity_y_cross
    if (
        not np.all(np.diff(central_x.indptr) == 2)
        or not np.all(np.diff(central_y.indptr) == 2)
        or not np.all(central_x.data == 0.5)
        or not np.all(central_y.data == 0.5)
    ):
        raise RuntimeError("face velocity maps must use exact central weights")

    du = convection.divergence_velocity_u_cross
    dv = convection.divergence_velocity_v_cross
    owned = connectivity.owned
    return ConvectionFixedJacobianPlan(
        owned_size=n,
        cross_size=connectivity.cross_size,
        num_x_faces=connectivity.num_x_faces,
        num_y_faces=connectivity.num_y_faces,
        x_minus_faces=x_minus_faces,
        x_plus_faces=x_plus_faces,
        y_minus_faces=y_minus_faces,
        y_plus_faces=y_plus_faces,
        center_cross_indices=rows,
        west_cross_indices=west_columns,
        east_cross_indices=east_columns,
        south_cross_indices=south_columns,
        north_cross_indices=north_columns,
        divergence_x_minus=x_values[:, 0],
        divergence_x_plus=x_values[:, 1],
        divergence_y_minus=y_values[:, 0],
        divergence_y_plus=y_values[:, 1],
        diagonal_west_slots=_fixed_slots(
            structure.uu,
            rows,
            west_columns,
        ),
        diagonal_center_slots=_fixed_slots(
            structure.uu,
            rows,
            center_columns,
        ),
        diagonal_east_slots=_fixed_slots(
            structure.uu,
            rows,
            east_columns,
        ),
        diagonal_south_slots=_fixed_slots(
            structure.uu,
            rows,
            south_columns,
        ),
        diagonal_north_slots=_fixed_slots(
            structure.uu,
            rows,
            north_columns,
        ),
        vertical_south_slots=_fixed_slots(
            structure.uv,
            rows,
            south_columns,
        ),
        vertical_center_slots=_fixed_slots(
            structure.uv,
            rows,
            center_columns,
        ),
        vertical_north_slots=_fixed_slots(
            structure.uv,
            rows,
            north_columns,
        ),
        horizontal_west_slots=_fixed_slots(
            structure.vu,
            rows,
            west_columns,
        ),
        horizontal_center_slots=_fixed_slots(
            structure.vu,
            rows,
            center_columns,
        ),
        horizontal_east_slots=_fixed_slots(
            structure.vu,
            rows,
            east_columns,
        ),
        divergence_velocity_u_west=_sparse_values_at(
            du,
            rows,
            west_columns,
        ),
        divergence_velocity_u_east=_sparse_values_at(
            du,
            rows,
            east_columns,
        ),
        divergence_velocity_v_south=_sparse_values_at(
            dv,
            rows,
            south_columns,
        ),
        divergence_velocity_v_north=_sparse_values_at(
            dv,
            rows,
            north_columns,
        ),
        owned_center_values=_sparse_values_at(
            owned,
            rows,
            center_columns,
        ),
    )


@dataclass(frozen=True)
class BurgersCrossOperator:
    """Shared nonconservative Burgers kernel evaluated on cross vectors."""

    grid: CellCenteredGrid
    nu: float = 5.0e-3
    epsilon_up: float = 1.5e-6
    face_connectivity: FaceConnectivity = field(init=False)
    convection_operator: ConvectionOperator = field(init=False)
    diffusion_operator: DiffusionOperator = field(init=False)
    jacobian_structure: CrossJacobianStructure = field(init=False)
    convection_jacobian_plan: ConvectionFixedJacobianPlan = field(init=False)
    diffusion_fixed_data: Float64Vector = field(init=False, repr=False)
    _linearization_token: object = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not isinstance(self.grid, CellCenteredGrid):
            raise TypeError("grid must be CellCenteredGrid")
        nu = _positive_float("nu", self.nu)
        epsilon = _positive_float("epsilon_up", self.epsilon_up)
        connectivity = build_face_connectivity(self.grid)
        convection = ConvectionOperator.from_connectivity(
            connectivity,
            epsilon_up=epsilon,
        )
        diffusion = DiffusionOperator.from_connectivity(connectivity)
        structure = _cross_jacobian_structure(
            connectivity,
            convection,
            diffusion,
        )
        direct_plan = _build_convection_fixed_jacobian_plan(
            connectivity,
            convection,
            structure,
        )
        diffusion_fixed_data = _readonly_float64_vector(
            "diffusion_fixed_data",
            nu * structure.uu.embed(diffusion.laplacian_cross),
            size=structure.uu.nnz,
        )
        object.__setattr__(self, "nu", nu)
        object.__setattr__(self, "epsilon_up", epsilon)
        object.__setattr__(self, "face_connectivity", connectivity)
        object.__setattr__(self, "convection_operator", convection)
        object.__setattr__(self, "diffusion_operator", diffusion)
        object.__setattr__(self, "jacobian_structure", structure)
        object.__setattr__(self, "convection_jacobian_plan", direct_plan)
        object.__setattr__(
            self,
            "diffusion_fixed_data",
            diffusion_fixed_data,
        )
        object.__setattr__(self, "_linearization_token", object())

    @property
    def owned_size(self) -> int:
        return self.grid.N

    @property
    def cross_size(self) -> int:
        return self.face_connectivity.cross_size

    def _cross_vectors(
        self,
        u_cross: npt.ArrayLike,
        v_cross: npt.ArrayLike,
    ) -> tuple[Float64Vector, Float64Vector]:
        return (
            _finite_vector("u_cross", u_cross, size=self.cross_size),
            _finite_vector("v_cross", v_cross, size=self.cross_size),
        )

    def _spatial_residual_phase_from_vectors(
        self,
        u_cross: Float64Vector,
        v_cross: Float64Vector,
    ) -> tuple[SpatialEvaluation, ConvectionLinearizationCache]:
        convection, convection_cache = (
            self.convection_operator.assemble_residual_phase(
                u_cross,
                v_cross,
            )
        )
        diffusion_u = self.diffusion_operator.evaluate(u_cross)
        diffusion_v = self.diffusion_operator.evaluate(v_cross)
        spatial = SpatialEvaluation(
            convection=convection,
            diffusion_u=diffusion_u,
            diffusion_v=diffusion_v,
            spatial_u=(
                convection.convection_u
                - self.nu * diffusion_u.laplacian
            ),
            spatial_v=(
                convection.convection_v
                - self.nu * diffusion_v.laplacian
            ),
        )
        return spatial, convection_cache

    def _spatial_from_vectors(
        self,
        u_cross: Float64Vector,
        v_cross: Float64Vector,
    ) -> SpatialEvaluation:
        spatial, _ = self._spatial_residual_phase_from_vectors(
            u_cross,
            v_cross,
        )
        return spatial

    def create_fixed_jacobian_workspace(
        self,
    ) -> FixedCrossJacobianWorkspace:
        """Allocate one reusable sequential direct-Jacobian workspace."""

        return FixedCrossJacobianWorkspace.create(
            self.jacobian_structure,
            self.convection_jacobian_plan,
        )

    def residual_and_fixed_jacobian_fused_into(
        self,
        u_cross: np.ndarray,
        v_cross: np.ndarray,
        u_old_owned: np.ndarray,
        v_old_owned: np.ndarray,
        *,
        dt: float,
        residual_u_out: np.ndarray,
        residual_v_out: np.ndarray,
        fixed_uu_out: np.ndarray,
        fixed_uv_out: np.ndarray,
        fixed_vu_out: np.ndarray,
        fixed_vv_out: np.ndarray,
    ) -> None:
        """Write DD-ROM residuals and fixed Jacobian data in one kernel."""

        u = _runtime_float64_vector(
            "u_cross",
            u_cross,
            size=self.cross_size,
            writeable=False,
        )
        v = _runtime_float64_vector(
            "v_cross",
            v_cross,
            size=self.cross_size,
            writeable=False,
        )
        old_u = _runtime_float64_vector(
            "u_old_owned",
            u_old_owned,
            size=self.owned_size,
            writeable=False,
        )
        old_v = _runtime_float64_vector(
            "v_old_owned",
            v_old_owned,
            size=self.owned_size,
            writeable=False,
        )
        residual_u = _runtime_float64_vector(
            "residual_u_out",
            residual_u_out,
            size=self.owned_size,
            writeable=True,
        )
        residual_v = _runtime_float64_vector(
            "residual_v_out",
            residual_v_out,
            size=self.owned_size,
            writeable=True,
        )
        fixed_uu = _runtime_float64_vector(
            "fixed_uu_out",
            fixed_uu_out,
            size=self.jacobian_structure.uu.nnz,
            writeable=True,
        )
        fixed_uv = _runtime_float64_vector(
            "fixed_uv_out",
            fixed_uv_out,
            size=self.jacobian_structure.uv.nnz,
            writeable=True,
        )
        fixed_vu = _runtime_float64_vector(
            "fixed_vu_out",
            fixed_vu_out,
            size=self.jacobian_structure.vu.nnz,
            writeable=True,
        )
        fixed_vv = _runtime_float64_vector(
            "fixed_vv_out",
            fixed_vv_out,
            size=self.jacobian_structure.vv.nnz,
            writeable=True,
        )
        output_arrays = (
            residual_u,
            residual_v,
            fixed_uu,
            fixed_uv,
            fixed_vu,
            fixed_vv,
        )
        for output_index, left in enumerate(output_arrays):
            for right in output_arrays[output_index + 1 :]:
                if np.shares_memory(left, right):
                    raise ValueError("fused output buffers must not share memory")
            for source in (u, v, old_u, old_v):
                if np.shares_memory(left, source):
                    raise ValueError(
                        "fused output buffers must not share memory with inputs"
                    )

        resolved_dt = _positive_float("dt", dt)
        plan = self.convection_jacobian_plan
        laplacian = self.diffusion_operator.laplacian_cross
        bad_cell = _residual_and_fixed_jacobian_fused_kernel(
            u,
            v,
            old_u,
            old_v,
            resolved_dt,
            self.epsilon_up * self.epsilon_up,
            plan.center_cross_indices,
            plan.west_cross_indices,
            plan.east_cross_indices,
            plan.south_cross_indices,
            plan.north_cross_indices,
            plan.divergence_x_minus,
            plan.divergence_x_plus,
            plan.divergence_y_minus,
            plan.divergence_y_plus,
            plan.diagonal_west_slots,
            plan.diagonal_center_slots,
            plan.diagonal_east_slots,
            plan.diagonal_south_slots,
            plan.diagonal_north_slots,
            plan.vertical_south_slots,
            plan.vertical_center_slots,
            plan.vertical_north_slots,
            plan.horizontal_west_slots,
            plan.horizontal_center_slots,
            plan.horizontal_east_slots,
            plan.divergence_velocity_u_west,
            plan.divergence_velocity_u_east,
            plan.divergence_velocity_v_south,
            plan.divergence_velocity_v_north,
            plan.owned_center_values,
            laplacian.indptr,
            laplacian.indices,
            laplacian.data,
            self.nu,
            self.diffusion_fixed_data,
            residual_u,
            residual_v,
            fixed_uu,
            fixed_uv,
            fixed_vu,
            fixed_vv,
        )
        if bad_cell:
            raise FloatingPointError(
                "fused Burgers residual/Jacobian contains nonfinite values "
                f"at owned cell {bad_cell - 1}"
            )

    def spatial_evaluation(
        self,
        u_cross: npt.ArrayLike,
        v_cross: npt.ArrayLike,
    ) -> SpatialEvaluation:
        u, v = self._cross_vectors(u_cross, v_cross)
        return self._spatial_from_vectors(
            u,
            v,
        )

    def _residual_vectors(
        self,
        u_cross: Float64Vector,
        v_cross: Float64Vector,
        u_old_owned: Float64Vector,
        v_old_owned: Float64Vector,
        spatial: SpatialEvaluation,
        *,
        dt: float,
    ) -> tuple[Float64Vector, Float64Vector]:
        residual_u = (
            (u_cross[: self.owned_size] - u_old_owned) / dt
            + spatial.spatial_u
        )
        residual_v = (
            (v_cross[: self.owned_size] - v_old_owned) / dt
            + spatial.spatial_v
        )
        if (
            not np.all(np.isfinite(residual_u))
            or not np.all(np.isfinite(residual_v))
        ):
            raise FloatingPointError("Burgers cross residual contains nonfinite values")
        return (
            np.ascontiguousarray(residual_u, dtype=np.float64),
            np.ascontiguousarray(residual_v, dtype=np.float64),
        )

    def assemble_residual_phase(
        self,
        u_cross: npt.ArrayLike,
        v_cross: npt.ArrayLike,
        u_old_owned: npt.ArrayLike,
        v_old_owned: npt.ArrayLike,
        *,
        dt: float,
    ) -> tuple[CrossResidualEvaluation, BurgersCrossLinearizationCache]:
        """Assemble residual values and retain the delayed Jacobian inputs."""

        u, v = self._cross_vectors(u_cross, v_cross)
        old_u = _finite_vector(
            "u_old_owned",
            u_old_owned,
            size=self.owned_size,
        )
        old_v = _finite_vector(
            "v_old_owned",
            v_old_owned,
            size=self.owned_size,
        )
        resolved_dt = _positive_float("dt", dt)
        spatial, convection_cache = (
            self._spatial_residual_phase_from_vectors(u, v)
        )
        residual_u, residual_v = self._residual_vectors(
            u,
            v,
            old_u,
            old_v,
            spatial,
            dt=resolved_dt,
        )
        evaluation = CrossResidualEvaluation(
            residual_u=residual_u,
            residual_v=residual_v,
            spatial=spatial,
        )
        cache = BurgersCrossLinearizationCache(
            convection=convection_cache,
            dt=resolved_dt,
            operator_token=self._linearization_token,
        )
        return evaluation, cache

    def fill_fixed_jacobian_from_cache_into(
        self,
        cache: BurgersCrossLinearizationCache,
        *,
        uu_out: np.ndarray,
        uv_out: np.ndarray,
        vu_out: np.ndarray,
        vv_out: np.ndarray,
        workspace: ConvectionFixedJacobianWorkspace,
    ) -> None:
        """Fill fixed data from one Phase-A cache without state reevaluation."""

        if not isinstance(cache, BurgersCrossLinearizationCache):
            raise TypeError("cache must be BurgersCrossLinearizationCache")
        if cache.operator_token is not self._linearization_token:
            raise ValueError("cache belongs to a different Burgers cross operator")
        self.convection_operator.fill_fixed_jacobian_from_cache_into(
            cache.convection,
            plan=self.convection_jacobian_plan,
            uu_out=uu_out,
            uv_out=uv_out,
            vu_out=vu_out,
            vv_out=vv_out,
            workspace=workspace,
        )

        plan = self.convection_jacobian_plan
        centers = plan.diagonal_center_slots
        cell = workspace.cell_values
        secondary = workspace.secondary_cell_values
        inverse_dt = 1.0 / cache.dt
        np.multiply(plan.owned_center_values, inverse_dt, out=cell)
        np.take(uu_out, centers, out=secondary)
        np.add(secondary, cell, out=cell)
        uu_out[centers] = cell
        np.subtract(
            uu_out,
            self.diffusion_fixed_data,
            out=uu_out,
        )

        np.multiply(plan.owned_center_values, inverse_dt, out=cell)
        np.take(vv_out, centers, out=secondary)
        np.add(secondary, cell, out=cell)
        vv_out[centers] = cell
        np.subtract(
            vv_out,
            self.diffusion_fixed_data,
            out=vv_out,
        )
        if not all(
            np.all(np.isfinite(values))
            for values in (uu_out, uv_out, vu_out, vv_out)
        ):
            raise FloatingPointError(
                "direct fixed Burgers Jacobian contains nonfinite values"
            )

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "operator": "BurgersCrossOperator",
            "pde_form": "nonconservative",
            "residual_scaling": "(x_new-x_old)/dt+C-nu*L",
            "nu": self.nu,
            "epsilon_up": self.epsilon_up,
            "cross_order": ["owned", "west", "east", "south", "north"],
            "corner_ghosts": False,
            "owned_size": self.owned_size,
            "cross_size": self.cross_size,
            "face_connectivity_sha256": (
                self.face_connectivity.metadata_hash()
            ),
            "convection": self.convection_operator.to_canonical_dict(),
            "diffusion": {
                "face_gradient": "central",
                "cell_divergence": "finite_volume",
                "laplacian_shape": list(
                    self.diffusion_operator.laplacian_cross.shape
                ),
                "laplacian_pattern_sha256": (
                    self.jacobian_structure.uu.pattern_hash()
                ),
            },
            "jacobian_patterns": {
                name: getattr(
                    self.jacobian_structure,
                    name,
                ).pattern_hash()
                for name in ("uu", "uv", "vu", "vv")
            },
            "boundary_independent": True,
        }

    def metadata_hash(self) -> str:
        return stable_json_hash(self.to_canonical_dict())


__all__ = [
    "BurgersCrossOperator",
    "BurgersCrossLinearizationCache",
    "CrossJacobianStructure",
    "CrossResidualEvaluation",
    "FixedCrossJacobianWorkspace",
    "FixedCSRPattern",
    "SpatialEvaluation",
]
