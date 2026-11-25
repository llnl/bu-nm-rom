"""Face-centered central gradients and finite-volume diffusion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from .face_maps import FaceConnectivity

Float64Vector = npt.NDArray[np.float64]


@dataclass(frozen=True)
class DiffusionEvaluation:
    gradient_x: Float64Vector
    gradient_y: Float64Vector
    laplacian: Float64Vector

    def __post_init__(self) -> None:
        for name in ("gradient_x", "gradient_y", "laplacian"):
            value = np.ascontiguousarray(getattr(self, name), dtype=np.float64)
            if value.ndim != 1 or not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be a finite one-dimensional array")
            value.setflags(write=False)
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class DiffusionOperator:
    connectivity: FaceConnectivity
    gradient_x_cross: sp.csr_matrix
    gradient_y_cross: sp.csr_matrix
    laplacian_cross: sp.csr_matrix

    def __post_init__(self) -> None:
        if not isinstance(self.connectivity, FaceConnectivity):
            raise TypeError("connectivity must be FaceConnectivity")
        nfx = self.connectivity.num_x_faces
        nfy = self.connectivity.num_y_faces
        nc = self.connectivity.cross_size
        n = self.connectivity.grid.N
        for name, shape in (
            ("gradient_x_cross", (nfx, nc)),
            ("gradient_y_cross", (nfy, nc)),
            ("laplacian_cross", (n, nc)),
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
    def from_connectivity(cls, connectivity: FaceConnectivity) -> "DiffusionOperator":
        grid = connectivity.grid
        gx = (connectivity.x_right - connectivity.x_left) * (1.0 / grid.dx)
        gy = (connectivity.y_top - connectivity.y_bottom) * (1.0 / grid.dy)
        lap = connectivity.divergence_x @ gx + connectivity.divergence_y @ gy
        return cls(
            connectivity=connectivity,
            gradient_x_cross=gx.tocsr(),
            gradient_y_cross=gy.tocsr(),
            laplacian_cross=lap.tocsr(),
        )

    def evaluate(self, q_cross: npt.ArrayLike) -> DiffusionEvaluation:
        q = np.asarray(q_cross, dtype=np.float64)
        if q.shape != (self.connectivity.cross_size,):
            raise ValueError(
                f"q_cross must have shape ({self.connectivity.cross_size},), got {q.shape}"
            )
        if not np.all(np.isfinite(q)):
            raise ValueError("q_cross contains nonfinite values")
        gx = np.ascontiguousarray(self.gradient_x_cross @ q, dtype=np.float64)
        gy = np.ascontiguousarray(self.gradient_y_cross @ q, dtype=np.float64)
        lap = np.ascontiguousarray(self.laplacian_cross @ q, dtype=np.float64)
        return DiffusionEvaluation(gradient_x=gx, gradient_y=gy, laplacian=lap)


__all__ = ["DiffusionEvaluation", "DiffusionOperator"]
