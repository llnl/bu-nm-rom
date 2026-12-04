"""Build the optional rank-12 macOS decoder in a private temporary directory."""

import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


def make_decoder(model, parallel=True):
    if (
        sys.platform != "darwin"
        or not shutil.which("clang++")
        or model.basis.shape != (64, 12)
        or model.n != 8 * model.bands
    ):
        return model.reconstruct, "NumPy"
    with TemporaryDirectory() as tmp:
        library = Path(tmp) / "decoder.dylib"
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=fast",
                "-dynamiclib",
                str(Path(__file__).with_name("decode.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        native = ctypes.CDLL(str(library)).decode_frames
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

    return reconstruct, "C++ with macOS dispatch" if parallel else "serial C++"
