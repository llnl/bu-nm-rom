"""Face connectivity and sparse selection maps for cell-centered finite volume.

The scalar cross state is ordered ``[owned, west, east, south, north]``.
All x-faces are oriented west-to-east and all y-faces south-to-north.  No map
in this module references a corner ghost because corner ghosts do not exist in
the approved discretization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import scipy.sparse as sp

from ..grid import CellCenteredGrid
from ..metadata import sha256_array, stable_json_hash

Float64Vector = npt.NDArray[np.float64]
Int64Vector = npt.NDArray[np.int64]


def _readonly_csr(matrix: sp.spmatrix, shape: tuple[int, int], name: str) -> sp.csr_matrix:
    result = sp.csr_matrix(matrix, dtype=np.float64, copy=True)
    result.sum_duplicates()
    result.eliminate_zeros()
    result.sort_indices()
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {result.shape}")
    if not np.all(np.isfinite(result.data)):
        raise ValueError(f"{name} contains nonfinite entries")
    result.data.setflags(write=False)
    result.indices.setflags(write=False)
    result.indptr.setflags(write=False)
    return result


def _readonly_indices(value: npt.ArrayLike, *, size: int, source_size: int, name: str) -> Int64Vector:
    result = np.ascontiguousarray(value, dtype=np.int64)
    if result.shape != (size,):
        raise ValueError(f"{name} must have shape ({size},), got {result.shape}")
    if result.size and (int(result.min()) < 0 or int(result.max()) >= source_size):
        raise ValueError(f"{name} contains an index outside [0,{source_size})")
    result.setflags(write=False)
    return result


def _selector(indices: Int64Vector, source_size: int) -> sp.csr_matrix:
    rows = np.arange(indices.size, dtype=np.int64)
    data = np.ones(indices.size, dtype=np.float64)
    return sp.csr_matrix((data, (rows, indices)), shape=(indices.size, source_size))


@dataclass(frozen=True)
class FaceConnectivity:
    """Complete scalar face selectors and face-to-cell divergence maps."""

    grid: CellCenteredGrid
    cross_size: int
    x_left_indices: Int64Vector
    x_right_indices: Int64Vector
    y_bottom_indices: Int64Vector
    y_top_indices: Int64Vector
    owned: sp.csr_matrix
    x_left: sp.csr_matrix
    x_right: sp.csr_matrix
    y_bottom: sp.csr_matrix
    y_top: sp.csr_matrix
    divergence_x: sp.csr_matrix
    divergence_y: sp.csr_matrix

    def __post_init__(self) -> None:
        if not isinstance(self.grid, CellCenteredGrid):
            raise TypeError("grid must be CellCenteredGrid")
        expected_cross = self.grid.N + 2 * self.grid.Ny + 2 * self.grid.Nx
        if int(self.cross_size) != expected_cross:
            raise ValueError(f"cross_size must be {expected_cross}, got {self.cross_size}")
        object.__setattr__(self, "cross_size", expected_cross)
        nfx, nfy = self.num_x_faces, self.num_y_faces
        for name, size in (
            ("x_left_indices", nfx),
            ("x_right_indices", nfx),
            ("y_bottom_indices", nfy),
            ("y_top_indices", nfy),
        ):
            object.__setattr__(
                self,
                name,
                _readonly_indices(
                    getattr(self, name), size=size, source_size=expected_cross, name=name
                ),
            )
        object.__setattr__(
            self, "owned", _readonly_csr(self.owned, (self.grid.N, expected_cross), "owned")
        )
        for name, rows in (
            ("x_left", nfx),
            ("x_right", nfx),
            ("y_bottom", nfy),
            ("y_top", nfy),
        ):
            object.__setattr__(
                self,
                name,
                _readonly_csr(getattr(self, name), (rows, expected_cross), name),
            )
        object.__setattr__(
            self,
            "divergence_x",
            _readonly_csr(self.divergence_x, (self.grid.N, nfx), "divergence_x"),
        )
        object.__setattr__(
            self,
            "divergence_y",
            _readonly_csr(self.divergence_y, (self.grid.N, nfy), "divergence_y"),
        )

    @property
    def num_x_faces(self) -> int:
        return self.grid.Ny * (self.grid.Nx + 1)

    @property
    def num_y_faces(self) -> int:
        return (self.grid.Ny + 1) * self.grid.Nx

    @property
    def x_face_shape(self) -> tuple[int, int]:
        return (self.grid.Ny, self.grid.Nx + 1)

    @property
    def y_face_shape(self) -> tuple[int, int]:
        return (self.grid.Ny + 1, self.grid.Nx)

    @property
    def central_x(self) -> sp.csr_matrix:
        return (0.5 * (self.x_left + self.x_right)).tocsr()

    @property
    def central_y(self) -> sp.csr_matrix:
        return (0.5 * (self.y_bottom + self.y_top)).tocsr()

    def x_face_index(self, i_face: int, j: int) -> int:
        if not (0 <= i_face <= self.grid.Nx and 0 <= j < self.grid.Ny):
            raise IndexError("x-face coordinates are outside the grid")
        return i_face + j * (self.grid.Nx + 1)

    def y_face_index(self, i: int, j_face: int) -> int:
        if not (0 <= i < self.grid.Nx and 0 <= j_face <= self.grid.Ny):
            raise IndexError("y-face coordinates are outside the grid")
        return i + j_face * self.grid.Nx

    def extract_x_states(self, q_cross: npt.ArrayLike) -> tuple[Float64Vector, Float64Vector]:
        q = self._cross_vector(q_cross)
        return (
            np.ascontiguousarray(self.x_left @ q, dtype=np.float64),
            np.ascontiguousarray(self.x_right @ q, dtype=np.float64),
        )

    def extract_y_states(self, q_cross: npt.ArrayLike) -> tuple[Float64Vector, Float64Vector]:
        q = self._cross_vector(q_cross)
        return (
            np.ascontiguousarray(self.y_bottom @ q, dtype=np.float64),
            np.ascontiguousarray(self.y_top @ q, dtype=np.float64),
        )

    def owned_values(self, q_cross: npt.ArrayLike) -> Float64Vector:
        q = self._cross_vector(q_cross)
        return np.ascontiguousarray(self.owned @ q, dtype=np.float64)

    def _cross_vector(self, value: npt.ArrayLike) -> Float64Vector:
        result = np.asarray(value, dtype=np.float64)
        if result.shape != (self.cross_size,):
            raise ValueError(
                f"cross vector must have shape ({self.cross_size},), got {result.shape}"
            )
        if not np.all(np.isfinite(result)):
            raise ValueError("cross vector contains nonfinite values")
        return np.ascontiguousarray(result, dtype=np.float64)

    def metadata_hash(self) -> str:
        matrices = {
            name: getattr(self, name)
            for name in (
                "owned",
                "x_left",
                "x_right",
                "y_bottom",
                "y_top",
                "divergence_x",
                "divergence_y",
            )
        }
        return stable_json_hash(
            {
                "grid": self.grid.to_canonical_dict(),
                "cross_size": self.cross_size,
                "indices": {
                    name: sha256_array(getattr(self, name))
                    for name in (
                        "x_left_indices",
                        "x_right_indices",
                        "y_bottom_indices",
                        "y_top_indices",
                    )
                },
                "matrices": {
                    name: {
                        "shape": list(matrix.shape),
                        "indptr": sha256_array(matrix.indptr),
                        "indices": sha256_array(matrix.indices),
                        "data": sha256_array(matrix.data),
                    }
                    for name, matrix in matrices.items()
                },
            }
        )

    def to_canonical_dict(self) -> dict[str, Any]:
        return {
            "orientation": {"x": "west_to_east", "y": "south_to_north"},
            "x_face_shape": list(self.x_face_shape),
            "y_face_shape": list(self.y_face_shape),
            "x_face_flattening": "i_face+j*(Nx+1)",
            "y_face_flattening": "i+j_face*Nx",
            "cross_order": ["owned", "west", "east", "south", "north"],
            "corner_ghosts": False,
            "cross_size": self.cross_size,
            "map_sha256": self.metadata_hash(),
        }


def build_face_connectivity(grid: CellCenteredGrid) -> FaceConnectivity:
    """Construct scalar face selectors and FV divergence maps."""

    if not isinstance(grid, CellCenteredGrid):
        raise TypeError("grid must be CellCenteredGrid")
    nx, ny, n = grid.Nx, grid.Ny, grid.N
    cross_size = n + 2 * ny + 2 * nx
    west0 = n
    east0 = west0 + ny
    south0 = east0 + ny
    north0 = south0 + nx

    owned_indices = np.arange(n, dtype=np.int64)
    owned = _selector(owned_indices, cross_size)

    nfx = ny * (nx + 1)
    x_left_indices = np.empty(nfx, dtype=np.int64)
    x_right_indices = np.empty(nfx, dtype=np.int64)
    for j in range(ny):
        row0 = j * (nx + 1)
        x_left_indices[row0] = west0 + j
        x_right_indices[row0] = j * nx
        if nx > 1:
            faces = np.arange(1, nx, dtype=np.int64)
            x_left_indices[row0 + faces] = (faces - 1) + j * nx
            x_right_indices[row0 + faces] = faces + j * nx
        x_left_indices[row0 + nx] = (nx - 1) + j * nx
        x_right_indices[row0 + nx] = east0 + j
    x_left_indices = np.ascontiguousarray(x_left_indices)
    x_right_indices = np.ascontiguousarray(x_right_indices)
    x_left = _selector(x_left_indices, cross_size)
    x_right = _selector(x_right_indices, cross_size)

    nfy = (ny + 1) * nx
    y_bottom_indices = np.empty(nfy, dtype=np.int64)
    y_top_indices = np.empty(nfy, dtype=np.int64)
    i = np.arange(nx, dtype=np.int64)
    for j_face in range(ny + 1):
        row0 = j_face * nx
        if j_face == 0:
            y_bottom_indices[row0 : row0 + nx] = south0 + i
            y_top_indices[row0 : row0 + nx] = i
        elif j_face == ny:
            y_bottom_indices[row0 : row0 + nx] = i + (ny - 1) * nx
            y_top_indices[row0 : row0 + nx] = north0 + i
        else:
            y_bottom_indices[row0 : row0 + nx] = i + (j_face - 1) * nx
            y_top_indices[row0 : row0 + nx] = i + j_face * nx
    y_bottom_indices = np.ascontiguousarray(y_bottom_indices)
    y_top_indices = np.ascontiguousarray(y_top_indices)
    y_bottom = _selector(y_bottom_indices, cross_size)
    y_top = _selector(y_top_indices, cross_size)

    cell_rows = np.repeat(np.arange(n, dtype=np.int64), 2)
    dx_cols = np.empty(2 * n, dtype=np.int64)
    dy_cols = np.empty(2 * n, dtype=np.int64)
    dx_data = np.empty(2 * n, dtype=np.float64)
    dy_data = np.empty(2 * n, dtype=np.float64)
    for j in range(ny):
        for i_cell in range(nx):
            p = i_cell + j * nx
            k = 2 * p
            dx_cols[k] = i_cell + j * (nx + 1)
            dx_cols[k + 1] = i_cell + 1 + j * (nx + 1)
            dx_data[k] = -1.0 / grid.dx
            dx_data[k + 1] = 1.0 / grid.dx
            dy_cols[k] = i_cell + j * nx
            dy_cols[k + 1] = i_cell + (j + 1) * nx
            dy_data[k] = -1.0 / grid.dy
            dy_data[k + 1] = 1.0 / grid.dy
    divergence_x = sp.csr_matrix((dx_data, (cell_rows, dx_cols)), shape=(n, nfx))
    divergence_y = sp.csr_matrix((dy_data, (cell_rows, dy_cols)), shape=(n, nfy))

    return FaceConnectivity(
        grid=grid,
        cross_size=cross_size,
        x_left_indices=x_left_indices,
        x_right_indices=x_right_indices,
        y_bottom_indices=y_bottom_indices,
        y_top_indices=y_top_indices,
        owned=owned,
        x_left=x_left,
        x_right=x_right,
        y_bottom=y_bottom,
        y_top=y_top,
        divergence_x=divergence_x,
        divergence_y=divergence_y,
    )


__all__ = ["FaceConnectivity", "build_face_connectivity"]
