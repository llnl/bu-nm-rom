"""Exact degree-five RT advection on affine P2/P1 triangles."""

from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from skfem import Basis, ElementTriP1, ElementTriP2

from .fast_loads import FastElementLoads, _read_library, digest
from .fem import ElementLoads, periodic_dofs


SOURCE = Path(__file__).with_suffix(".c")
POINTS = 7
PADDED = 8


def compile_degree5_loads(path):
    """Compile the opt-in affine-element kernel into a caller-selected file."""
    linking = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    compiler = os.environ.get("CC", "cc")
    subprocess.run([compiler, "-O3", "-std=c11", "-ffp-contract=fast", "-fPIC", linking,
                    str(SOURCE), "-o", str(path)], check=True)


@lru_cache(maxsize=1)
def _temporary_library():
    scratch = TemporaryDirectory(prefix="rt-degree5-loads-")
    path = Path(scratch.name) / ("loads.dylib" if sys.platform == "darwin" else "loads.so")
    compile_degree5_loads(path)
    return scratch, path


class DegreeFiveLoads(FastElementLoads):
    """Keep P2 skew momentum and P1 transport exact in physical coordinates."""

    def __init__(self, fem, library):
        velocity = Basis(fem.mesh, ElementTriP2(), intorder=5)
        scalar = velocity.with_element(ElementTriP1())
        _, velocity_nodes = periodic_dofs(velocity, 2*fem.nx, 2*fem.ny, fix_walls=True)
        _, scalar_nodes = periodic_dofs(scalar, fem.nx, fem.ny)
        tables = ElementLoads(velocity, scalar, velocity_nodes, scalar_nodes, fem.n)
        self.velocity_size, self.scalar_size = tables.velocity_size, tables.scalar_size
        self._load_group = _read_library(library)
        self._groups = []
        if velocity.W.shape != (POINTS,):
            raise ValueError("Expected a degree-five seven-point rule on affine triangles")

        for u_ids, c_ids, tab, psi, weighted in tables.groups:
            velocity_shapes = tab.reshape(6, 3, POINTS).transpose(1, 0, 2).reshape(18, POINTS)
            shapes = np.zeros((21, PADDED))
            shapes[:, :POINTS] = np.vstack((velocity_shapes, psi))
            load_weights = np.zeros((20, PADDED))
            load_weights[:18, :POINTS] = np.vstack([matrix.T for matrix in weighted[:3]])
            # P1 gradients are constant. The determinant is carried with the
            # gradients so the scalar flux can use the reference rule once.
            load_weights[18, :6] = np.r_[weighted[3][0], weighted[4][0]] / velocity.W[0]
            load_weights[19, :POINTS] = velocity.W
            self._groups.append((np.ascontiguousarray(u_ids, dtype=np.int32),
                                 np.ascontiguousarray(c_ids, dtype=np.int32), shapes, load_weights))


def install_degree5_loads(fem, library=None):
    """Use polynomial-exact fused advection on one periodic RT FEM instance."""
    path = _temporary_library()[1] if library is None else Path(library).resolve()
    fem._loads = DegreeFiveLoads(fem, path)
    return {"kernel": "degree5-conservative-skew-quadrature", "quadrature_points_per_triangle": POINTS,
            "polynomial_exactness_degree": 5, "source_sha256": digest(SOURCE),
            "wrapper_sha256": digest(Path(__file__)), "library_sha256": digest(path)}
