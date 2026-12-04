"""Accelerate backend for the 256 or 512 x 128 density current."""

import os
import subprocess
import ctypes as ct
import time

os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
from prepare import operators
import density as d
from density import here
import numpy as np
from scipy.fft import dst
from functools import lru_cache

lib = here / "single.dylib"
if not lib.exists() or lib.stat().st_mtime < (here / "single.cpp").stat().st_mtime:
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=fast",
            "-dynamiclib",
            str(here / "single.cpp"),
            "-framework",
            "Accelerate",
            "-o",
            str(lib),
        ],
        check=True,
    )
fn = ct.CDLL(str(lib)).solve_grid_v2
arr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
fn.argtypes = [
    arr,
    arr,
    arr,
    ct.c_int,
    ct.c_int,
    ct.c_float,
    arr,
    arr,
    np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
    arr,
    ct.c_int,
    ct.c_float,
    ct.c_int,
    ct.c_void_p,
    ct.c_int,
    ct.c_int,
    ct.c_int,
]
fn.restype = ct.c_int
V = np.load(here / "modes.npy", allow_pickle=False)
if V.shape != (2, 64, 64) or not np.isfinite(V).all():
    raise ValueError("expected two 64 by 64 bases")
V = np.ascontiguousarray(
    V.reshape(2, 8, 8, 64).transpose(0, 2, 1, 3).reshape(2, 64, 64), dtype=np.float32
)


@lru_cache(None)
def setup(rank, ns, dim):
    v = V[:, :, :rank].copy()
    gram = np.load(here / "gram.npy")
    if gram.shape != (2, 64, 64):
        raise ValueError("invalid residual covariance")
    sites, proj = operators(gram, v, ns, dim)
    if sites.shape != (ns,) or proj.shape != (2, ns, rank):
        raise ValueError("inconsistent projection dimensions")
    return v, sites, proj.astype(np.float32)


def run(
    threshold=1e-4,
    ns=16,
    dim=10,
    nz=96,
    tol=1e-3,
    rank=48,
    steps=3,
    trace=False,
    *,
    nx=512,
    end=900,
    method="rk4",
):
    """Steps counts substeps per 5 s. Use method='rk9', steps=1 for wall runs."""
    if method not in ("rk4", "rk9"):
        raise ValueError("expected rk4 or rk9")
    if (
        nx not in (256, 512)
        or not isinstance(end, int)
        or not 5 <= end <= 3000
        or end % 5
    ):
        raise ValueError("expected 256 or 512 columns and 5–3000 s in 5 s intervals")
    intervals = end // 5
    if not (1 <= steps <= 100 and 0 <= rank <= 64 and 1 <= nz <= 128):
        raise ValueError("invalid rank or spectral size")
    v, sites, proj = setup(rank, ns, dim)
    mask = np.zeros((intervals, 16, nx // 8), np.uint8) if trace else None
    t = time.perf_counter()
    q = d.start(nx, 15.0, 4000.0).astype(np.float32)
    sine = np.ascontiguousarray(
        dst(np.eye(128), axis=0, norm="ortho"), dtype=np.float32
    )
    frames = np.empty((intervals + 1, 128, nx), np.float32)
    counts = np.empty((2, intervals), np.float32)
    if q.shape != (2, 128, nx):
        raise ValueError("unexpected grid shape")
    rc = fn(
        q,
        v,
        sine,
        rank,
        steps,
        tol,
        frames,
        counts,
        sites,
        proj,
        ns,
        threshold,
        nz,
        mask.ctypes.data if trace else None,
        nx,
        intervals,
        int(method == "rk9"),
    )
    sec = time.perf_counter() - t
    if rc or not np.isfinite(frames).all():
        raise RuntimeError("native solver failed")
    if trace:
        return frames, sec, counts, mask
    return frames, sec, counts
