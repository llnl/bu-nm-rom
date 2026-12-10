"""Reuse one sparse factorization across all load cases."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import numpy as np
from scipy.sparse import tril
from scipy.sparse.linalg import splu


@lru_cache(None)
def backend():
    if sys.platform != "darwin":
        return None
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "direct.dylib"
        subprocess.run(
            [
                "clang",
                "-O3",
                "-dynamiclib",
                str(Path(__file__).with_name("cholesky.c")),
                "-framework",
                "Accelerate",
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    lib.factor.argtypes = [ct.c_int, ptr, ptr, ptr]
    lib.factor.restype = ptr
    lib.apply.argtypes = [ptr, ct.c_int, ptr, ptr]
    lib.apply.restype = None
    lib.release.argtypes = [ptr]
    lib.release.restype = None
    return lib


class Factor:
    def __init__(self, k):
        self.lib = backend()
        if self.lib is None:
            self.lu = splu(k.tocsc(), permc_spec="MMD_AT_PLUS_A")
            return
        a = tril(k, format="csc")
        a.sort_indices()
        self.arrays = (
            a.indptr.astype(np.int64),
            a.indices.astype(np.int32, copy=False),
            a.data,
        )
        self.n = k.shape[0]
        self.handle = self.lib.factor(self.n, *(x.ctypes.data for x in self.arrays))
        if not self.handle:
            raise RuntimeError("Cholesky factorization failed")

    def __call__(self, b):
        if self.lib is None:
            return self.lu.solve(b)
        b = np.ascontiguousarray(b, dtype=np.float64)
        if b.shape != (self.n,):
            raise ValueError("wrong RHS size")
        out = np.empty_like(b)
        self.lib.apply(self.handle, self.n, b.ctypes.data, out.ctypes.data)
        return out

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.release(self.handle)
