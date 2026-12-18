"""Python interface to one serial Athena++ block with caller-supplied halos."""
import ctypes as ct
from functools import cache
from pathlib import Path
import weakref

import numpy as np

BUILD = Path(__file__).resolve().parent / ".build"
HALO = 2
STENCIL = 6 * 4 * 4 + 4 + 4


def athena_input(nx, ny, lx, ly, gamma):
    """An unrefined periodic Cartesian mesh with one block."""
    return f"""<time>
tlim = 1
cfl_number = 0.4
integrator = vl2
xorder = 2
ncycle_out = 1
<mesh>
nx1 = {nx}
nx2 = {ny}
nx3 = 1
x1min = {-lx/2:.17g}
x1max = {lx/2:.17g}
x2min = {-ly/2:.17g}
x2max = {ly/2:.17g}
x3min = -0.5
x3max = 0.5
ix1_bc = periodic
ox1_bc = periodic
ix2_bc = periodic
ox2_bc = periodic
ix3_bc = periodic
ox3_bc = periodic
<hydro>
gamma = {gamma:.17g}
"""


@cache
def _library(vortex):
    path = (BUILD / "vortex" if vortex else BUILD) / "libot.so"
    if not path.is_file():
        option = " --vortex" if vortex else ""
        raise FileNotFoundError(f"Build Athena++ first with python ddrom-mhd/orszag-tang/build.py{option}")
    # Keep the GIL during calls into the serial scratch block and Athena++ globals.
    lib = ct.PyDLL(str(path))
    array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=3, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.ot_create.argtypes = (ct.c_char_p, ct.POINTER(ct.c_void_p))
    lib.ot_create.restype = ct.c_char_p
    lib.ot_eval.argtypes = (ct.c_void_p, array, ct.c_double, ct.c_int, ct.c_int, array)
    lib.ot_eval.restype = ct.c_char_p
    tangent = np.ctypeslib.ndpointer(dtype=np.float64, ndim=4, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.ot_tangent.argtypes = (ct.c_void_p, array, ct.c_double, ct.c_int, ct.c_void_p,
                               ct.c_int, tangent)
    lib.ot_tangent.restype = ct.c_char_p
    lib.ot_destroy.argtypes = (ct.c_void_p,)
    lib.ot_destroy.restype = None
    return lib


class AthenaBlock:
    """Reuse one native mesh for equal-sized tiles. Never run its boundary fill."""

    def __init__(self, nx, ny, lx, ly, gamma, *, vortex=False):
        self._lib = _library(vortex)
        self._ptr = ct.c_void_p()
        params = athena_input(nx, ny, lx, ly, gamma)
        error = self._lib.ot_create(params.encode(), ct.byref(self._ptr))
        if error:
            raise RuntimeError(error.decode())
        weakref.finalize(self, self._lib.ot_destroy, self._ptr)
        self._shape = ny, nx

    def _input(self, padded, dt, order):
        ny, nx = self._shape
        extra = 2 * HALO + 1
        if padded.shape != (6, ny + extra, nx + extra):
            raise ValueError("Wrong shape for ghosted Athena++ state")
        if order not in (1, 2) or not (np.isfinite(dt) and dt > 0):
            raise ValueError("Require order 1 or 2 and a finite positive dt")
        return np.ascontiguousarray(padded, dtype=np.float64)

    def evaluate(self, padded, dt, order, *, direct=False):
        """Return owned Fx, Fy, Ez or Athena++'s direct six-component RHS."""
        ny, nx = self._shape
        q = self._input(padded, dt, order)
        direct = bool(direct)
        out = np.empty((6 if direct else 9, ny, nx))
        error = self._lib.ot_eval(self._ptr, q, dt, int(order), direct, out)
        if error:
            raise ValueError(error.decode())
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite Athena++ output")
        return out

    def tangent(self, padded, dt, order, direction=None):
        """Differentiate the nine owned fluxes and EMF in one or all local directions."""
        q = self._input(padded, dt, order)
        pointer = None
        if direction is not None:
            v = self._input(direction, dt, order)
            pointer = v.ctypes.data_as(ct.c_void_p)
        width = STENCIL if direction is None else 1
        out = np.empty((9, *self._shape, width))
        error = self._lib.ot_tangent(self._ptr, q, dt, int(order), pointer, width, out)
        if error:
            raise ValueError(error.decode())
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite OT flux derivative")
        return out if direction is None else out[..., 0]
