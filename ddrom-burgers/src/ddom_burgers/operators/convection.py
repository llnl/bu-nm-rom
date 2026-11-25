"""Nonconservative finite-volume convection and its analytic Jacobian."""

from __future__ import annotations

from dataclasses import dataclass
import numbers
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from .face_maps import FaceConnectivity
from .smooth_upwind import SmoothSplitEvaluation, smooth_split

Float64Vector = npt.NDArray[np.float64]
Int64Vector = npt.NDArray[np.int64]


def _readonly_index_vector(
    name: str,
    value: npt.ArrayLike,
    *,
    size: int,
    upper: int,
) -> Int64Vector:
    raw = np.asarray(value)
    if raw.shape != (size,) or raw.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array with shape ({size},)")
    result = np.array(raw, dtype=np.int64, order="C", copy=True)
    if result.size and (int(result.min()) < 0 or int(result.max()) >= upper):
        raise ValueError(f"{name} contains an index outside [0, {upper})")
    result.setflags(write=False)
    return result


def _readonly_float_vector(
    name: str,
    value: npt.ArrayLike,
    *,
    size: int,
) -> Float64Vector:
    result = np.array(value, dtype=np.float64, order="C", copy=True)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite with shape ({size},)")
    result.setflags(write=False)
    return result


def _writeable_float_vector(
    name: str,
    value: np.ndarray,
    *,
    size: int,
) -> Float64Vector:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if value.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {value.shape}")
    if value.dtype != np.float64:
        raise TypeError(f"{name} must have dtype float64")
    if not value.flags.c_contiguous or not value.flags.writeable:
        raise ValueError(f"{name} must be C-contiguous and writeable")
    return value


@dataclass(frozen=True)
class ConvectionFixedJacobianPlan:
    """Setup-only maps from face coefficients to fixed 5/3/3/5 data slots."""

    owned_size: int
    cross_size: int
    num_x_faces: int
    num_y_faces: int
    x_minus_faces: Int64Vector
    x_plus_faces: Int64Vector
    y_minus_faces: Int64Vector
    y_plus_faces: Int64Vector
    center_cross_indices: Int64Vector
    west_cross_indices: Int64Vector
    east_cross_indices: Int64Vector
    south_cross_indices: Int64Vector
    north_cross_indices: Int64Vector
    divergence_x_minus: Float64Vector
    divergence_x_plus: Float64Vector
    divergence_y_minus: Float64Vector
    divergence_y_plus: Float64Vector
    diagonal_west_slots: Int64Vector
    diagonal_center_slots: Int64Vector
    diagonal_east_slots: Int64Vector
    diagonal_south_slots: Int64Vector
    diagonal_north_slots: Int64Vector
    vertical_south_slots: Int64Vector
    vertical_center_slots: Int64Vector
    vertical_north_slots: Int64Vector
    horizontal_west_slots: Int64Vector
    horizontal_center_slots: Int64Vector
    horizontal_east_slots: Int64Vector
    divergence_velocity_u_west: Float64Vector
    divergence_velocity_u_east: Float64Vector
    divergence_velocity_v_south: Float64Vector
    divergence_velocity_v_north: Float64Vector
    owned_center_values: Float64Vector

    def __post_init__(self) -> None:
        for name in (
            "owned_size",
            "cross_size",
            "num_x_faces",
            "num_y_faces",
        ):
            raw = getattr(self, name)
            if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
                raise TypeError(f"{name} must be an integer")
            value = int(raw)
            if value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        n = self.owned_size
        for name, upper in (
            ("x_minus_faces", self.num_x_faces),
            ("x_plus_faces", self.num_x_faces),
            ("y_minus_faces", self.num_y_faces),
            ("y_plus_faces", self.num_y_faces),
            ("center_cross_indices", self.cross_size),
            ("west_cross_indices", self.cross_size),
            ("east_cross_indices", self.cross_size),
            ("south_cross_indices", self.cross_size),
            ("north_cross_indices", self.cross_size),
            ("diagonal_west_slots", 5 * n),
            ("diagonal_center_slots", 5 * n),
            ("diagonal_east_slots", 5 * n),
            ("diagonal_south_slots", 5 * n),
            ("diagonal_north_slots", 5 * n),
            ("vertical_south_slots", 3 * n),
            ("vertical_center_slots", 3 * n),
            ("vertical_north_slots", 3 * n),
            ("horizontal_west_slots", 3 * n),
            ("horizontal_center_slots", 3 * n),
            ("horizontal_east_slots", 3 * n),
        ):
            object.__setattr__(
                self,
                name,
                _readonly_index_vector(
                    name,
                    getattr(self, name),
                    size=n,
                    upper=upper,
                ),
            )
        for name in (
            "divergence_x_minus",
            "divergence_x_plus",
            "divergence_y_minus",
            "divergence_y_plus",
            "divergence_velocity_u_west",
            "divergence_velocity_u_east",
            "divergence_velocity_v_south",
            "divergence_velocity_v_north",
            "owned_center_values",
        ):
            object.__setattr__(
                self,
                name,
                _readonly_float_vector(
                    name,
                    getattr(self, name),
                    size=n,
                ),
            )
        slot_groups = (
            (
                self.diagonal_west_slots,
                self.diagonal_center_slots,
                self.diagonal_east_slots,
                self.diagonal_south_slots,
                self.diagonal_north_slots,
                5 * n,
            ),
            (
                self.vertical_south_slots,
                self.vertical_center_slots,
                self.vertical_north_slots,
                3 * n,
            ),
            (
                self.horizontal_west_slots,
                self.horizontal_center_slots,
                self.horizontal_east_slots,
                3 * n,
            ),
        )
        for *groups, expected_size in slot_groups:
            combined = np.concatenate(groups)
            if not np.array_equal(
                np.sort(combined),
                np.arange(expected_size, dtype=np.int64),
            ):
                raise ValueError(
                    "semantic fixed slots must cover each block exactly once"
                )


@dataclass
class ConvectionFixedJacobianWorkspace:
    """Reusable sequential scratch for direct fixed-data construction."""

    sensitivity: Float64Vector
    face_values: Float64Vector
    cell_values: Float64Vector
    secondary_cell_values: Float64Vector

    @classmethod
    def create(
        cls,
        plan: ConvectionFixedJacobianPlan,
    ) -> "ConvectionFixedJacobianWorkspace":
        face_size = max(plan.num_x_faces, plan.num_y_faces)
        return cls(
            sensitivity=np.empty(face_size, dtype=np.float64),
            face_values=np.empty(face_size, dtype=np.float64),
            cell_values=np.empty(plan.owned_size, dtype=np.float64),
            secondary_cell_values=np.empty(
                plan.owned_size,
                dtype=np.float64,
            ),
        )

    def validate(self, plan: ConvectionFixedJacobianPlan) -> None:
        face_size = max(plan.num_x_faces, plan.num_y_faces)
        _writeable_float_vector(
            "sensitivity",
            self.sensitivity,
            size=face_size,
        )
        _writeable_float_vector(
            "face_values",
            self.face_values,
            size=face_size,
        )
        _writeable_float_vector(
            "cell_values",
            self.cell_values,
            size=plan.owned_size,
        )
        _writeable_float_vector(
            "secondary_cell_values",
            self.secondary_cell_values,
            size=plan.owned_size,
        )


@dataclass(frozen=True)
class _SmoothSplitLinearizationCache:
    """The split values needed by the delayed Jacobian phase."""

    positive: Float64Vector
    negative: Float64Vector
    dpositive_da: Float64Vector
    dnegative_da: Float64Vector

    def __post_init__(self) -> None:
        for name in (
            "positive",
            "negative",
            "dpositive_da",
            "dnegative_da",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, np.ndarray)
                or value.ndim != 1
                or value.dtype != np.float64
                or not value.flags.c_contiguous
            ):
                raise ValueError(f"{name} must be contiguous 1D float64 data")
            value.setflags(write=False)

    @classmethod
    def from_evaluation(
        cls,
        evaluation: SmoothSplitEvaluation,
    ) -> "_SmoothSplitLinearizationCache":
        return cls(
            positive=evaluation.positive,
            negative=evaluation.negative,
            dpositive_da=evaluation.dpositive_da,
            dnegative_da=evaluation.dnegative_da,
        )

    def validate(self, *, size: int, name: str) -> None:
        for field_name in (
            "positive",
            "negative",
            "dpositive_da",
            "dnegative_da",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, np.ndarray):
                raise TypeError(f"{name}.{field_name} must be a NumPy array")
            if value.shape != (size,):
                raise ValueError(
                    f"{name}.{field_name} must have shape ({size},), "
                    f"got {value.shape}"
                )
            if value.dtype != np.float64 or not value.flags.c_contiguous:
                raise ValueError(
                    f"{name}.{field_name} must be contiguous float64 data"
                )


@dataclass(frozen=True)
class ConvectionLinearizationCache:
    """State-dependent values retained from residual to Jacobian assembly."""

    u_owned: Float64Vector
    v_owned: Float64Vector
    velocity_divergence: Float64Vector
    u_left: Float64Vector
    u_right: Float64Vector
    v_left: Float64Vector
    v_right: Float64Vector
    u_bottom: Float64Vector
    u_top: Float64Vector
    v_bottom: Float64Vector
    v_top: Float64Vector
    split_x: _SmoothSplitLinearizationCache
    split_y: _SmoothSplitLinearizationCache

    def __post_init__(self) -> None:
        for name in (
            "u_owned",
            "v_owned",
            "velocity_divergence",
            "u_left",
            "u_right",
            "v_left",
            "v_right",
            "u_bottom",
            "u_top",
            "v_bottom",
            "v_top",
        ):
            value = getattr(self, name)
            if (
                not isinstance(value, np.ndarray)
                or value.ndim != 1
                or value.dtype != np.float64
                or not value.flags.c_contiguous
            ):
                raise ValueError(
                    f"{name} must be contiguous 1D float64 data"
                )
            value.setflags(write=False)
        if not isinstance(self.split_x, _SmoothSplitLinearizationCache):
            raise TypeError("split_x must be _SmoothSplitLinearizationCache")
        if not isinstance(self.split_y, _SmoothSplitLinearizationCache):
            raise TypeError("split_y must be _SmoothSplitLinearizationCache")

    def validate(self, plan: ConvectionFixedJacobianPlan) -> None:
        if not isinstance(plan, ConvectionFixedJacobianPlan):
            raise TypeError("plan must be ConvectionFixedJacobianPlan")
        for name, size in (
            ("u_owned", plan.owned_size),
            ("v_owned", plan.owned_size),
            ("velocity_divergence", plan.owned_size),
            ("u_left", plan.num_x_faces),
            ("u_right", plan.num_x_faces),
            ("v_left", plan.num_x_faces),
            ("v_right", plan.num_x_faces),
            ("u_bottom", plan.num_y_faces),
            ("u_top", plan.num_y_faces),
            ("v_bottom", plan.num_y_faces),
            ("v_top", plan.num_y_faces),
        ):
            value = getattr(self, name)
            if not isinstance(value, np.ndarray):
                raise TypeError(f"cache.{name} must be a NumPy array")
            if value.shape != (size,):
                raise ValueError(
                    f"cache.{name} must have shape ({size},), got {value.shape}"
                )
            if value.dtype != np.float64 or not value.flags.c_contiguous:
                raise ValueError(
                    f"cache.{name} must be contiguous float64 data"
                )
        self.split_x.validate(size=plan.num_x_faces, name="cache.split_x")
        self.split_y.validate(size=plan.num_y_faces, name="cache.split_y")


@dataclass(frozen=True)
class ConvectionEvaluation:
    convection_u: Float64Vector
    convection_v: Float64Vector
    flux_divergence_u: Float64Vector
    flux_divergence_v: Float64Vector
    velocity_divergence: Float64Vector
    face_velocity_x: Float64Vector
    face_velocity_y: Float64Vector
    flux_x_u: Float64Vector
    flux_x_v: Float64Vector
    flux_y_u: Float64Vector
    flux_y_v: Float64Vector
    epsilon_up: float

    def __post_init__(self) -> None:
        for name in (
            "convection_u",
            "convection_v",
            "flux_divergence_u",
            "flux_divergence_v",
            "velocity_divergence",
            "face_velocity_x",
            "face_velocity_y",
            "flux_x_u",
            "flux_x_v",
            "flux_y_u",
            "flux_y_v",
        ):
            value = np.ascontiguousarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 1 or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite one-dimensional array")
            value.setflags(write=False)
            object.__setattr__(self, name, value)
        epsilon = float(self.epsilon_up)
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon_up must be finite and positive")
        object.__setattr__(self, "epsilon_up", epsilon)


@dataclass(frozen=True)
class ConvectionOperator:
    connectivity: FaceConnectivity
    epsilon_up: float
    face_velocity_x_cross: sp.csr_matrix
    face_velocity_y_cross: sp.csr_matrix
    divergence_velocity_u_cross: sp.csr_matrix
    divergence_velocity_v_cross: sp.csr_matrix

    def __post_init__(self) -> None:
        if not isinstance(self.connectivity, FaceConnectivity):
            raise TypeError("connectivity must be FaceConnectivity")
        epsilon = float(self.epsilon_up)
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon_up must be finite and positive")
        object.__setattr__(self, "epsilon_up", epsilon)
        nfx, nfy = self.connectivity.num_x_faces, self.connectivity.num_y_faces
        n, nc = self.connectivity.grid.N, self.connectivity.cross_size
        for name, shape in (
            ("face_velocity_x_cross", (nfx, nc)),
            ("face_velocity_y_cross", (nfy, nc)),
            ("divergence_velocity_u_cross", (n, nc)),
            ("divergence_velocity_v_cross", (n, nc)),
        ):
            matrix = sp.csr_matrix(getattr(self, name), dtype=np.float64, copy=True)
            matrix.sum_duplicates()
            matrix.sort_indices()
            if matrix.shape != shape or not np.all(np.isfinite(matrix.data)):
                raise ValueError(f"{name} must be finite with shape {shape}")
            matrix.data.setflags(write=False)
            matrix.indices.setflags(write=False)
            matrix.indptr.setflags(write=False)
            object.__setattr__(self, name, matrix)

    @classmethod
    def from_connectivity(
        cls, connectivity: FaceConnectivity, *, epsilon_up: float
    ) -> "ConvectionOperator":
        ax = connectivity.central_x.tocsr()
        ay = connectivity.central_y.tocsr()
        du = (connectivity.divergence_x @ ax).tocsr()
        dv = (connectivity.divergence_y @ ay).tocsr()
        return cls(
            connectivity=connectivity,
            epsilon_up=epsilon_up,
            face_velocity_x_cross=ax,
            face_velocity_y_cross=ay,
            divergence_velocity_u_cross=du,
            divergence_velocity_v_cross=dv,
        )

    def _evaluate(
        self,
        u_cross: npt.ArrayLike,
        v_cross: npt.ArrayLike,
    ) -> tuple[ConvectionEvaluation, ConvectionLinearizationCache]:
        c = self.connectivity
        u = np.asarray(u_cross, dtype=np.float64)
        v = np.asarray(v_cross, dtype=np.float64)
        if u.shape != (c.cross_size,) or v.shape != (c.cross_size,):
            raise ValueError(
                f"u_cross and v_cross must have shape ({c.cross_size},)"
            )
        if not np.all(np.isfinite(u)) or not np.all(np.isfinite(v)):
            raise ValueError("cross states contain nonfinite values")

        u_left = np.asarray(c.x_left @ u)
        u_right = np.asarray(c.x_right @ u)
        v_left = np.asarray(c.x_left @ v)
        v_right = np.asarray(c.x_right @ v)
        u_bottom = np.asarray(c.y_bottom @ u)
        u_top = np.asarray(c.y_top @ u)
        v_bottom = np.asarray(c.y_bottom @ v)
        v_top = np.asarray(c.y_top @ v)

        a_x = np.ascontiguousarray(
            self.face_velocity_x_cross @ u,
            dtype=np.float64,
        )
        a_y = np.ascontiguousarray(
            self.face_velocity_y_cross @ v,
            dtype=np.float64,
        )
        split_x = smooth_split(a_x, epsilon_up=self.epsilon_up)
        split_y = smooth_split(a_y, epsilon_up=self.epsilon_up)

        flux_x_u = split_x.positive * u_left + split_x.negative * u_right
        flux_x_v = split_x.positive * v_left + split_x.negative * v_right
        flux_y_u = split_y.positive * u_bottom + split_y.negative * u_top
        flux_y_v = split_y.positive * v_bottom + split_y.negative * v_top

        div_u = c.divergence_x @ flux_x_u + c.divergence_y @ flux_y_u
        div_v = c.divergence_x @ flux_x_v + c.divergence_y @ flux_y_v
        velocity_divergence = (
            c.divergence_x @ a_x + c.divergence_y @ a_y
        )
        u_owned = c.owned @ u
        v_owned = c.owned @ v
        convection_u = div_u - u_owned * velocity_divergence
        convection_v = div_v - v_owned * velocity_divergence

        evaluation = ConvectionEvaluation(
            convection_u=np.asarray(convection_u),
            convection_v=np.asarray(convection_v),
            flux_divergence_u=np.asarray(div_u),
            flux_divergence_v=np.asarray(div_v),
            velocity_divergence=np.asarray(velocity_divergence),
            face_velocity_x=a_x,
            face_velocity_y=a_y,
            flux_x_u=np.asarray(flux_x_u),
            flux_x_v=np.asarray(flux_x_v),
            flux_y_u=np.asarray(flux_y_u),
            flux_y_v=np.asarray(flux_y_v),
            epsilon_up=self.epsilon_up,
        )
        cache = ConvectionLinearizationCache(
            u_owned=np.asarray(u_owned),
            v_owned=np.asarray(v_owned),
            velocity_divergence=np.asarray(velocity_divergence),
            u_left=u_left,
            u_right=u_right,
            v_left=v_left,
            v_right=v_right,
            u_bottom=u_bottom,
            u_top=u_top,
            v_bottom=v_bottom,
            v_top=v_top,
            split_x=_SmoothSplitLinearizationCache.from_evaluation(split_x),
            split_y=_SmoothSplitLinearizationCache.from_evaluation(split_y),
        )
        return evaluation, cache

    def evaluate(
        self,
        u_cross: npt.ArrayLike,
        v_cross: npt.ArrayLike,
    ) -> ConvectionEvaluation:
        """Evaluate the convection residual terms and face quantities."""

        evaluation, _ = self._evaluate(
            u_cross,
            v_cross,
        )
        return evaluation

    def assemble_residual_phase(
        self,
        u_cross: npt.ArrayLike,
        v_cross: npt.ArrayLike,
    ) -> tuple[ConvectionEvaluation, ConvectionLinearizationCache]:
        """Evaluate convection and retain exactly the delayed-Jacobian data."""

        return self._evaluate(u_cross, v_cross)

    def fill_fixed_jacobian_from_cache_into(
        self,
        cache: ConvectionLinearizationCache,
        *,
        plan: ConvectionFixedJacobianPlan,
        uu_out: np.ndarray,
        uv_out: np.ndarray,
        vu_out: np.ndarray,
        vv_out: np.ndarray,
        workspace: ConvectionFixedJacobianWorkspace,
    ) -> None:
        """Fill fixed 5/3/3/5 data without reevaluating the state."""

        if not isinstance(plan, ConvectionFixedJacobianPlan):
            raise TypeError("plan must be ConvectionFixedJacobianPlan")
        if not isinstance(cache, ConvectionLinearizationCache):
            raise TypeError("cache must be ConvectionLinearizationCache")
        if not isinstance(workspace, ConvectionFixedJacobianWorkspace):
            raise TypeError("workspace must be ConvectionFixedJacobianWorkspace")
        cache.validate(plan)
        workspace.validate(plan)
        outputs = (
            _writeable_float_vector("uu_out", uu_out, size=5 * plan.owned_size),
            _writeable_float_vector("uv_out", uv_out, size=3 * plan.owned_size),
            _writeable_float_vector("vu_out", vu_out, size=3 * plan.owned_size),
            _writeable_float_vector("vv_out", vv_out, size=5 * plan.owned_size),
        )
        for index, left in enumerate(outputs):
            for right in outputs[index + 1 :]:
                if np.shares_memory(left, right):
                    raise ValueError("fixed-data outputs must not share memory")
        self._fill_fixed_jacobian_data(
            plan,
            workspace,
            u_owned=cache.u_owned,
            v_owned=cache.v_owned,
            velocity_divergence=cache.velocity_divergence,
            u_left=cache.u_left,
            u_right=cache.u_right,
            v_left=cache.v_left,
            v_right=cache.v_right,
            u_bottom=cache.u_bottom,
            u_top=cache.u_top,
            v_bottom=cache.v_bottom,
            v_top=cache.v_top,
            split_x=cache.split_x,
            split_y=cache.split_y,
            outputs=outputs,
        )

    @staticmethod
    def _take_scaled(
        source: Float64Vector,
        indices: Int64Vector,
        multipliers: Float64Vector,
        out: Float64Vector,
    ) -> None:
        np.take(source, indices, out=out)
        np.multiply(out, multipliers, out=out)

    @staticmethod
    def _sensitivity(
        split: _SmoothSplitLinearizationCache,
        minus_values: Float64Vector,
        plus_values: Float64Vector,
        sensitivity: Float64Vector,
        temporary: Float64Vector,
    ) -> None:
        np.multiply(split.dpositive_da, minus_values, out=sensitivity)
        np.multiply(split.dnegative_da, plus_values, out=temporary)
        np.add(sensitivity, temporary, out=sensitivity)

    @classmethod
    def _fill_fixed_jacobian_data(
        cls,
        plan: ConvectionFixedJacobianPlan,
        workspace: ConvectionFixedJacobianWorkspace,
        *,
        u_owned: Float64Vector,
        v_owned: Float64Vector,
        velocity_divergence: Float64Vector,
        u_left: Float64Vector,
        u_right: Float64Vector,
        v_left: Float64Vector,
        v_right: Float64Vector,
        u_bottom: Float64Vector,
        u_top: Float64Vector,
        v_bottom: Float64Vector,
        v_top: Float64Vector,
        split_x: _SmoothSplitLinearizationCache,
        split_y: _SmoothSplitLinearizationCache,
        outputs: tuple[
            Float64Vector,
            Float64Vector,
            Float64Vector,
            Float64Vector,
        ],
    ) -> None:
        """Write Jacobian coefficients directly in fixed CSR data order."""

        n = plan.owned_size
        nfx = plan.num_x_faces
        nfy = plan.num_y_faces
        sensitivity = workspace.sensitivity
        face_values = workspace.face_values
        cell = workspace.cell_values
        secondary = workspace.secondary_cell_values
        uu, uv, vu, vv = outputs
        dw = plan.diagonal_west_slots
        dc = plan.diagonal_center_slots
        de = plan.diagonal_east_slots
        ds = plan.diagonal_south_slots
        dn = plan.diagonal_north_slots
        vs = plan.vertical_south_slots
        vc = plan.vertical_center_slots
        vn = plan.vertical_north_slots
        hw = plan.horizontal_west_slots
        hc = plan.horizontal_center_slots
        he = plan.horizontal_east_slots

        # uu: D_x(normal-speed + transport) + D_y(transport).
        sx = sensitivity[:nfx]
        fx = face_values[:nfx]
        cls._sensitivity(split_x, u_left, u_right, sx, fx)

        np.multiply(sx, 0.5, out=fx)
        np.add(fx, split_x.negative, out=fx)
        cls._take_scaled(
            fx,
            plan.x_minus_faces,
            plan.divergence_x_minus,
            cell,
        )
        uu[dc] = cell
        cls._take_scaled(
            fx,
            plan.x_plus_faces,
            plan.divergence_x_plus,
            cell,
        )
        uu[de] = cell

        np.multiply(sx, 0.5, out=fx)
        np.add(fx, split_x.positive, out=fx)
        cls._take_scaled(
            fx,
            plan.x_minus_faces,
            plan.divergence_x_minus,
            cell,
        )
        uu[dw] = cell
        cls._take_scaled(
            fx,
            plan.x_plus_faces,
            plan.divergence_x_plus,
            cell,
        )
        uu[dc] += cell

        cls._take_scaled(
            split_y.positive,
            plan.y_minus_faces,
            plan.divergence_y_minus,
            cell,
        )
        uu[ds] = cell
        cls._take_scaled(
            split_y.negative,
            plan.y_plus_faces,
            plan.divergence_y_plus,
            cell,
        )
        uu[dn] = cell
        cls._take_scaled(
            split_y.negative,
            plan.y_minus_faces,
            plan.divergence_y_minus,
            cell,
        )
        cls._take_scaled(
            split_y.positive,
            plan.y_plus_faces,
            plan.divergence_y_plus,
            secondary,
        )
        np.add(cell, secondary, out=cell)
        uu[dc] += cell

        np.multiply(
            u_owned,
            plan.divergence_velocity_u_west,
            out=cell,
        )
        uu[dw] -= cell
        np.multiply(
            u_owned,
            plan.divergence_velocity_u_east,
            out=cell,
        )
        uu[de] -= cell
        np.multiply(
            velocity_divergence,
            plan.owned_center_values,
            out=cell,
        )
        uu[dc] -= cell

        # uv: D_y(normal-speed) - diag(u_owned) D_y A_y.
        sy = sensitivity[:nfy]
        fy = face_values[:nfy]
        cls._sensitivity(split_y, u_bottom, u_top, sy, fy)
        np.multiply(sy, 0.5, out=fy)
        cls._take_scaled(
            fy,
            plan.y_minus_faces,
            plan.divergence_y_minus,
            cell,
        )
        uv[vs] = cell
        cls._take_scaled(
            fy,
            plan.y_plus_faces,
            plan.divergence_y_plus,
            secondary,
        )
        uv[vn] = secondary
        np.add(cell, secondary, out=cell)
        uv[vc] = cell
        np.multiply(
            u_owned,
            plan.divergence_velocity_v_south,
            out=cell,
        )
        uv[vs] -= cell
        np.multiply(
            u_owned,
            plan.divergence_velocity_v_north,
            out=cell,
        )
        uv[vn] -= cell

        # vu: D_x(normal-speed) - diag(v_owned) D_x A_x.
        sx = sensitivity[:nfx]
        fx = face_values[:nfx]
        cls._sensitivity(split_x, v_left, v_right, sx, fx)
        np.multiply(sx, 0.5, out=fx)
        cls._take_scaled(
            fx,
            plan.x_minus_faces,
            plan.divergence_x_minus,
            cell,
        )
        vu[hw] = cell
        cls._take_scaled(
            fx,
            plan.x_plus_faces,
            plan.divergence_x_plus,
            secondary,
        )
        vu[he] = secondary
        np.add(cell, secondary, out=cell)
        vu[hc] = cell
        np.multiply(
            v_owned,
            plan.divergence_velocity_u_west,
            out=cell,
        )
        vu[hw] -= cell
        np.multiply(
            v_owned,
            plan.divergence_velocity_u_east,
            out=cell,
        )
        vu[he] -= cell

        # vv: D_x(transport) + D_y(normal-speed + transport).
        cls._take_scaled(
            split_x.negative,
            plan.x_minus_faces,
            plan.divergence_x_minus,
            cell,
        )
        vv[dc] = cell
        cls._take_scaled(
            split_x.negative,
            plan.x_plus_faces,
            plan.divergence_x_plus,
            cell,
        )
        vv[de] = cell
        cls._take_scaled(
            split_x.positive,
            plan.x_minus_faces,
            plan.divergence_x_minus,
            cell,
        )
        vv[dw] = cell
        cls._take_scaled(
            split_x.positive,
            plan.x_plus_faces,
            plan.divergence_x_plus,
            cell,
        )
        vv[dc] += cell

        sy = sensitivity[:nfy]
        fy = face_values[:nfy]
        cls._sensitivity(split_y, v_bottom, v_top, sy, fy)
        np.multiply(sy, 0.5, out=fy)
        np.add(fy, split_y.negative, out=fy)
        cls._take_scaled(
            fy,
            plan.y_minus_faces,
            plan.divergence_y_minus,
            cell,
        )
        cls._take_scaled(
            fy,
            plan.y_plus_faces,
            plan.divergence_y_plus,
            secondary,
        )
        vv[dn] = secondary

        np.multiply(sy, 0.5, out=fy)
        np.add(fy, split_y.positive, out=fy)
        cls._take_scaled(
            fy,
            plan.y_minus_faces,
            plan.divergence_y_minus,
            secondary,
        )
        vv[ds] = secondary
        cls._take_scaled(
            fy,
            plan.y_plus_faces,
            plan.divergence_y_plus,
            secondary,
        )
        np.add(cell, secondary, out=cell)
        vv[dc] += cell

        np.multiply(
            v_owned,
            plan.divergence_velocity_v_south,
            out=cell,
        )
        vv[ds] -= cell
        np.multiply(
            v_owned,
            plan.divergence_velocity_v_north,
            out=cell,
        )
        vv[dn] -= cell
        np.multiply(
            velocity_divergence,
            plan.owned_center_values,
            out=cell,
        )
        vv[dc] -= cell

        if not all(np.all(np.isfinite(values)) for values in outputs):
            raise FloatingPointError(
                "direct fixed convection Jacobian contains nonfinite values"
            )

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "form": "div(q_outer_q)-q*div(q)",
            "face_normal_velocity": "central_interpolation",
            "x_normal_component": "u",
            "y_normal_component": "v",
            "smooth_upwind": {
                "epsilon_up": self.epsilon_up,
                "split": "a_plus=0.5*(a+sqrt(a^2+epsilon_up^2)); a_minus=0.5*(a-sqrt(a^2+epsilon_up^2))",
            },
            "nonconservative_correction_sign": "minus",
        }


__all__ = [
    "ConvectionEvaluation",
    "ConvectionFixedJacobianPlan",
    "ConvectionFixedJacobianWorkspace",
    "ConvectionLinearizationCache",
    "ConvectionOperator",
]
