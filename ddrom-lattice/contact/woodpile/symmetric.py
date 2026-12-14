"""Use the same symmetric sparse solver for full and reduced matrices."""

import ctypes
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


@lru_cache(None)
def native():
    if sys.platform != "darwin":
        return None
    with TemporaryDirectory() as t:
        lib = Path(t) / "sym.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".c")),
                "-framework",
                "Accelerate",
                "-o",
                str(lib),
            ],
            check=True,
        )
        fun = ctypes.CDLL(str(lib)).solve_symmetric
    fun.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4
    fun.restype = ctypes.c_int
    return fun


def solve(A, b, positive=False):
    fun = native()
    if fun is not None:
        L = sparse.tril(A, format="csc")
        L.sort_indices()
        col = np.ascontiguousarray(L.indptr, dtype=np.int64)
        row = np.ascontiguousarray(L.indices, dtype=np.int32)
        x = b.copy()
        status = fun(
            len(b),
            int(positive),
            col.ctypes.data,
            row.ctypes.data,
            L.data.ctypes.data,
            x.ctypes.data,
        )
        if status == 0 and np.all(np.isfinite(x)):
            return x
        if positive:
            return None
    return spsolve(A, b, permc_spec="MMD_AT_PLUS_A")
