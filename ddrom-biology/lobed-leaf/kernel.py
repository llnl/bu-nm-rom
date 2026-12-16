"""Dense cell products and optional native material kernels."""

import ctypes as ct
import sys

import numpy as np
from scipy.linalg.blas import dgemm as scipy_dgemm

dgemm = None
if sys.platform == "darwin":
    lib = ct.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    dgemm = lib.cblas_dgemm
    int_t, dbl, ptr = ct.c_int, ct.c_double, ct.c_void_p
    dgemm.argtypes = [int_t] * 6 + [dbl, ptr, int_t, ptr, int_t, dbl, ptr, int_t]
    dgemm.restype = None


def product(a, b, trans=False):
    if (
        a.size == 0
        or b.size == 0
        or a.dtype != np.float64
        or b.dtype != np.float64
        or not a.flags.c_contiguous
        or not b.flags.c_contiguous
    ):
        return a @ (b.T if trans else b)
    m, k = a.shape
    kb, n = b.T.shape if trans else b.shape
    if k != kb:
        raise ValueError("Incompatible dimensions")
    if dgemm is None:
        # Column-major BLAS sees the transposes of the row-major operands.
        return scipy_dgemm(1.0, b.T, a.T, trans_a=trans).T
    out = np.empty((m, n))
    dgemm(
        101,
        111,
        112 if trans else 111,
        m,
        n,
        k,
        1.0,
        a.ctypes.data,
        k,
        b.ctypes.data,
        b.shape[1],
        0.0,
        out.ctypes.data,
        n,
    )
    return out


from pathlib import Path

native = None
suffix = ".dylib" if sys.platform == "darwin" else ".so"
path = Path(__file__).resolve().with_name("material" + suffix)
if path.is_file():
    native = ct.CDLL(str(path)).material
    native.argtypes = [ct.c_int, ct.c_int, ct.c_double] + [ct.c_void_p] * 4
    native.restype = ct.c_double


def material(F, lam):
    cells, comp, points = F.shape
    if comp != 4:
        raise ValueError("Expected 2D deformation gradients")
    if (
        native is not None
        and F.flags.c_contiguous
        and F.dtype == np.float64
        and F.flags.writeable
        and F.size < 2**31
    ):
        J = np.empty((cells, points))
        a = np.empty_like(J)
        P = np.empty_like(F)
        minimum = native(
            cells,
            points,
            lam,
            F.ctypes.data,
            P.ctypes.data,
            J.ctypes.data,
            a.ctypes.data,
        )
        if not minimum > 0:
            raise ValueError("Inverted element")
    else:
        F[:, 0] += 1
        F[:, 3] += 1
        J = F[:, 0] * F[:, 3] - F[:, 1] * F[:, 2]
        if J.min() <= 0:
            raise ValueError("Inverted element")
        a = (lam * np.log(J) - 1) / J
        P = F[:, ::-1] * a[:, None, :]
        P[:, 1:3] *= -1
        P += F
    return J, a, P


apply = None
if native is not None:
    apply = ct.CDLL(str(path)).apply_local
    apply.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 4
    apply.restype = None


def grouped(group, A, x):
    if apply is None:
        return (A[group] @ x[:, :, None])[:, :, 0]
    g = np.ascontiguousarray(group, dtype=np.int64)
    A = np.ascontiguousarray(A, dtype=float)
    v = np.ascontiguousarray(x, dtype=float)
    count, m, n = A.shape
    if (
        g.ndim != 1
        or v.shape != (len(g), n)
        or g.min() < 0
        or g.max() >= count
        or max(m * n, len(g) * max(m, n)) >= 2**31
    ):
        raise ValueError("Invalid grouped product")
    y = np.empty((len(g), m))
    apply(len(g), m, n, g.ctypes.data, A.ctypes.data, v.ctypes.data, y.ctypes.data)
    return y
