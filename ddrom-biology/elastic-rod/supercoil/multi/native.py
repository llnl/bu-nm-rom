"""Optional C++17 kernels for the fixed 32-patch half-domain benchmark."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import os
import shlex
import shutil
import sys
import subprocess
import tempfile
import numpy as np
from branch import inv
from rod import DS, N


@lru_cache(None)
def library():
    flags = []
    if sys.platform == "darwin":
        flags = ["-framework", "Accelerate"]
    elif shutil.which("pkg-config"):
        config = subprocess.run(
            ["pkg-config", "--cflags", "--libs", "openblas", "lapacke"],
            capture_output=True, text=True,
        )
        if config.returncode == 0:
            flags = ["-DUSE_OPENBLAS", *shlex.split(config.stdout)]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "kernels.so"
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_name("kernels.cpp")),
                *flags,
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ids = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.chords.argtypes = [arr, arr, ids, ct.c_int, ct.c_int, ct.c_int, arr]
    lib.rod_condense.argtypes = [arr, arr, ct.c_int]
    return lib


def setup(m, contact, condensation):
    if (N, DS, m.np, m.nd, m.width) != (
        64,
        1 / 512,
        32,
        483 if m.reduced else 6147,
        18 if m.reduced else 6,
    ) or not np.array_equal(m.fixed, [0, 1, 2, m.nd - 2, m.nd - 1]):
        raise ValueError(
            "Kernels require the benchmark mesh, basis width and boundary constraints"
        )
    if condensation and not m.reduced:
        raise ValueError("No POD coefficients in full FEM")
    m.lib = library()
    m.native_contact = contact
    m.condensation = condensation
    m.fallbacks = 0
    m.native_basis = np.ascontiguousarray(m.mid_basis) if m.reduced else np.empty(0)
    if m.reduced and m.native_basis.shape != (64, 2, 18):
        raise ValueError("Unexpected basis dimensions")


def jacobian(m, y, i, j, step):
    if (
        y.shape != (2049, 3)
        or i.ndim != 1
        or i.shape != j.shape
        or not 0 < len(i) <= 450
        or not 1 <= step <= 64
        or 64 % step
    ):
        raise ValueError("Invalid contact dimensions")
    ids = np.column_stack((i, j)).astype(np.int32)
    out = np.zeros((len(i), 3, m.nd))
    if m.lib.chords(
        np.ascontiguousarray(y), m.native_basis, ids, len(i), step, int(m.reduced), out
    ):
        raise ValueError("Invalid contact indices")
    return out


def solve(m, K, rhs):
    if (
        K.shape != (18, 483)
        or rhs.ndim != 2
        or rhs.shape[0] != 483
        or not 1 <= rhs.shape[1] <= 1351
    ):
        raise ValueError("Invalid condensed system dimensions")
    z = rhs.copy(order="C")
    if m.lib.rod_condense(K.copy(order="C"), z, z.shape[1]) or not np.isfinite(z).all():
        m.fallbacks += 1
        return inv(m, K, rhs)
    return z


def setup_fused(m):
    from rod import MOD

    if (
        not np.array_equal(MOD, [1.0, 1.0, 18.0])
        or np.any(m.rest)
        or m.B.shape != ((8, 6, 18) if m.reduced else (6, 6))
        or m.indices.shape != ((256,) if m.reduced else (2048,))
        or m.w.shape != m.indices.shape
        or min(m.indices) < 0
        or max(m.indices) >= 2048
        or not np.all(m.force == [m.force[0, 0], 0, 0])
    ):
        raise ValueError("Expected the isotropic straight benchmark with axial force")
    m.fused = True
    m.Bc = np.ascontiguousarray(m.B)
    m.sites = np.ascontiguousarray(m.indices, dtype=np.int32)
    m.pairbuf = np.empty((450, 2), dtype=np.int32)
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ids = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    m.lib.geometry.argtypes = [arr, arr, ct.c_int, ct.c_double, ids]
    m.lib.assemble_rod.argtypes = [
        ct.c_int,
        arr,
        arr,
        arr,
        ids,
        arr,
        ct.c_double,
        arr,
        arr,
    ]
    m.lib.assemble_rod.restype = None


def geometry(m, y, step, radius):
    if (
        y.shape != (2049, 3)
        or not 1 <= step <= 64
        or 64 % step
        or not np.isfinite(radius)
        or not 0 < radius < 1
    ):
        raise ValueError("Invalid geometry")
    x = np.empty((4097, 3))
    n = m.lib.geometry(np.ascontiguousarray(y), x, step, radius, m.pairbuf)
    if n < 0:
        raise ArithmeticError("contact search limit")
    return x, m.pairbuf[:n].copy()


def assemble(m, q, loads):
    if q.shape != (m.nd,) or loads.shape != (2049, 3):
        raise ValueError("Invalid state")
    r = np.zeros(m.nd)
    K = np.zeros((m.width, m.nd))
    m.lib.assemble_rod(
        int(m.reduced),
        np.ascontiguousarray(q),
        m.Bc,
        m.w,
        m.sites,
        loads,
        m.force[0, 0],
        r,
        K,
    )
    return r, K


def setup_packed(m):
    setup_fused(m)
    m.packed = True
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ids = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    m.lib.contact_system.argtypes = [
        ct.c_int,
        arr,
        arr,
        arr,
        ids,
        ct.c_int,
        ct.c_int,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        arr,
        arr,
        arr,
        ids,
        arr,
        arr,
        arr,
        arr,
        arr,
        ct.c_int,
        ids,
        ct.c_int,
        ct.c_int,
    ]
    m.offset = np.empty(1, dtype=np.int32)
    m.rows = 0


def contact_step(m, q, y, x, p, step, radius, stiff):
    if (
        q.shape != (m.nd,)
        or y.shape != (2049, 3)
        or x.shape != (4097, 3)
        or p.shape != (len(p), 2)
        or not 1 <= len(p) <= 450
    ):
        raise ValueError("Invalid contact system dimensions")
    # A reflected pair uses three rows and a self-mirror pair uses two.
    if m.rows < 2 * len(p):
        m.rows = max(32, 2 * len(p))
        m.Gbuf = np.empty((m.rows, m.nd))
        m.Ubuf = np.empty_like(m.Gbuf)
    r = np.zeros(m.nd)
    K = np.zeros((m.width, m.nd))
    f = np.empty(len(p))
    rows = m.lib.contact_system(
        int(m.reduced),
        q,
        y,
        x,
        p,
        len(p),
        step,
        radius,
        stiff,
        m.force[0, 0],
        m.native_basis,
        m.Bc,
        m.w,
        m.sites,
        r,
        K,
        f,
        m.Gbuf,
        m.Ubuf,
        m.rows,
        m.offset,
        m.low if getattr(m, "rank", 12) == 6 else 0,
        getattr(m, "low", 0),
    )
    if rows <= 0:
        raise ArithmeticError("invalid cross-arm contact")
    if hasattr(m, "adapt"):
        r[m.omit] = 0
    torque = r[-1]
    r[m.fixed] = 0
    err = abs(r).max()
    if err < 3e-10:
        return x, p, f, torque, err, None
    if hasattr(m, "rank_step"):
        return x, p, f, torque, err, m.rank_step(m, K, r, rows)
    rhs = np.empty((m.nd, rows + 1), order="C" if m.reduced else "F")
    rhs[:, 0] = -r
    rhs[:, 1:] = m.Gbuf[:rows].T
    if m.reduced:
        # Preserve a pivoted fallback for ill-conditioned patch blocks.
        if m.lib.rod_condense(K.copy(), rhs, rows + 1) or not np.isfinite(rhs).all():
            m.fallbacks += 1
            rhs[:, 0] = -r
            rhs[:, 1:] = m.Gbuf[:rows].T
            rhs = inv(m, K, rhs)
    else:
        rhs = inv(m, K, rhs)
    offset = int(m.offset[0])
    P = m.Ubuf[:rows, offset:] @ rhs[offset:]
    S = P[:, 1:]
    S.flat[:: rows + 1] += 1.0
    dq = rhs[:, 0] - rhs[:, 1:] @ np.linalg.solve(S, P[:, 0])
    return x, p, f, torque, err, dq
