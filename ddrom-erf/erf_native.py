"""Build native kernels in temporary directories on macOS and Linux."""

import ctypes
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

APPLE = sys.platform == "darwin" and os.getenv("ERF_BACKEND", "apple") == "apple"
CXX = shlex.split(os.environ.get("CXX") or ("clang++" if APPLE else "c++"))


def build(source, *defines, blas=False):
    """Use the site compiler and LP64 CBLAS supplied by the environment."""
    flags = ["-std=c++17", "-O3", "-ffp-contract=fast", *defines]
    flags += shlex.split(os.getenv("CXXFLAGS", ""))
    libs = shlex.split(os.getenv("LDFLAGS", ""))
    if APPLE:
        flags += ["-dynamiclib", "-DERF_APPLE"]
        if blas:
            libs += ["-framework", "Accelerate"]
    else:
        flags += ["-shared", "-fPIC"]
        flags += shlex.split(os.getenv("ERF_OPENMP_FLAGS", "-fopenmp"))
        if blas:
            libs += shlex.split(os.getenv("ERF_BLAS_LIBS", "-lopenblas"))
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / (source.stem + (".dylib" if APPLE else ".so"))
        subprocess.run([*CXX, *flags, str(source), "-o", str(lib), *libs], check=True)
        return ctypes.CDLL(str(lib))
