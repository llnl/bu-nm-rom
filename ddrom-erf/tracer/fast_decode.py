"""Build the optional rank-12 native decoder in a private temporary directory."""

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from erf_native import APPLE, CXX, build

import numpy as np


def make_decoder(model, parallel=True):
    if (
        not shutil.which(CXX[0])
        or model.basis.shape != (64, 12)
        or model.n != 8 * model.bands
    ):
        return model.reconstruct, "NumPy"
    try:
        native = build(Path(__file__).with_name("decode.cpp")).decode_frames
    except (OSError, subprocess.CalledProcessError):
        return model.reconstruct, "NumPy"
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    native.argtypes = [array, array, array, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    native.restype = None
    weights = model.basis.reshape(8, 8, 12).transpose(0, 2, 1).copy()

    def reconstruct(history):
        if history.ndim != 3 or history.shape[::2] != (model.bands, model.bands * 12):
            raise ValueError(
                "Expected a complete reduced trajectory for all height bands"
            )
        frames = history.shape[1]
        fields = np.empty((frames, model.n, model.n))
        native(
            np.ascontiguousarray(history),
            weights,
            fields,
            model.bands,
            frames,
            parallel,
        )
        return fields

    backend = "macOS dispatch" if APPLE else "OpenMP"
    return reconstruct, f"C++ with {backend}" if parallel else "serial C++"
