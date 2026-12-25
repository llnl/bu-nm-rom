"""Fused native quadrature for the existing Rayleigh–Taylor FE loads."""

import ctypes
from functools import lru_cache
from hashlib import file_digest
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


SOURCE = Path(__file__).with_suffix(".c")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def compile_fast_loads(path):
    """Build the native kernel in a caller-selected scratch directory."""
    linking = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    compiler = os.environ.get("CC", "cc")
    subprocess.run([compiler, "-O3", "-std=c11", "-ffp-contract=fast", "-fPIC", linking,
                    str(SOURCE), "-o", str(path)], check=True)


def _read_library(path):
    library = ctypes.CDLL(str(path))
    load = library.rt_element_loads
    index_array = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    real_array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    load.argtypes = [ctypes.c_size_t, ctypes.c_int32, index_array, index_array, *[real_array] * 6]
    load.restype = None
    return load


@lru_cache(maxsize=1)
def _temporary_library():
    scratch = TemporaryDirectory(prefix="rt-fast-loads-")
    path = Path(scratch.name) / ("loads.dylib" if sys.platform == "darwin" else "loads.so")
    compile_fast_loads(path)
    return scratch, path


class FastElementLoads:
    """Apply the same native 12-point rule and gather/scatter maps in C."""

    def __init__(self, native, library):
        self.velocity_size = native.velocity_size
        self.scalar_size = native.scalar_size
        self._load_group = _read_library(library)
        self._groups = []
        for velocity_nodes, scalar_nodes, tab, psi, weights in native.groups:
            points = 12
            if tab.shape != (6, 3 * points) or psi.shape != (3, points):
                raise ValueError("Fast RT loads require a P2/P1 twelve-point affine rule")
            velocity_shapes = tab.reshape(6, 3, points).transpose(1, 0, 2).reshape(18, points)
            shapes = np.ascontiguousarray(np.vstack((velocity_shapes, psi)), dtype=np.float64)
            weighted = np.ascontiguousarray(np.vstack([table.T for table in weights]), dtype=np.float64)
            self._groups.append((np.ascontiguousarray(velocity_nodes, dtype=np.int32),
                                 np.ascontiguousarray(scalar_nodes, dtype=np.int32), shapes, weighted))

    def __call__(self, u, c):
        u = np.ascontiguousarray(u, dtype=np.float64)
        c = np.ascontiguousarray(c, dtype=np.float64)
        if u.shape != (2 * self.velocity_size,) or c.shape != (self.scalar_size,):
            raise ValueError("RT fields do not match the fast load operator dimensions")
        weak_u = np.zeros_like(u)
        weak_c = np.zeros_like(c)
        for indices, scalars, shapes, weighted in self._groups:
            self._load_group(len(indices), self.velocity_size, indices, scalars, shapes, weighted,
                             u, c, weak_u, weak_c)
        # C does not honor NumPy's floating-point warning state. Report a
        # native overflow here, before a condensed solve consumes the loads.
        if not np.isfinite(weak_u).all() or not np.isfinite(weak_c).all():
            raise FloatingPointError("Nonfinite exact RT advection loads")
        return weak_u, weak_c


def install_fast_loads(fem, library=None):
    """Install the exact kernel on one FEM instance and return its provenance."""
    path = _temporary_library()[1] if library is None else Path(library).resolve()
    fem._loads = FastElementLoads(fem._loads, path)
    return {"kernel": "native-fused-quadrature", "quadrature_points_per_triangle": 12,
            "source_sha256": digest(SOURCE), "wrapper_sha256": digest(Path(__file__)),
            "library_sha256": digest(path)}
