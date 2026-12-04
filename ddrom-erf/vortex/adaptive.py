"""Dynamically select the conserved means or the full 64-mode smooth basis."""

import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from functools import lru_cache
import numpy as np
from hyper import Accelerated
from reduced import operators
from vortex import ROOT, WIND, GAMMA


@lru_cache(None)
def compile_adaptive(k, blocked=False, local=False):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "adaptive.dylib"
        subprocess.run(
            [
                "clang++",
                *(["-DBLOCKED"] if blocked else []),
                "-std=c++17",
                "-O3",
                "-ffp-contract=fast",
                f"-DNUM_SAMPLES={k}",
                "-dynamiclib",
                str(ROOT / ("local.cpp" if local else "adaptive.cpp")),
                "-framework",
                "Accelerate",
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    a = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    i = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    lib.stage.argtypes = (
        [ct.c_int] + [a] * 7 + [i] + [ct.c_double] * 4 + [a, ct.c_double, i, i, a, i]
    )
    if local:
        lib.stage.argtypes += [ct.c_void_p, i, a]
    lib.stage.restype = ct.c_int
    lib.choose.argtypes = [ct.c_int, a, i, ct.c_double]
    lib.choose.restype = None
    return lib


class Adaptive(Accelerated):
    def __init__(
        self, basis, modes, n=256, k=32, cutoff=0.002, tol=0.005, blocked=False
    ):
        if n not in (48, 256, 512, 1024, 2048) or k not in (20, 24, 28, 32, 40, 48):
            raise ValueError("Unsupported grid or QDEIM rank")
        super().__init__(basis, 64, 48, modes, k, None, tol)
        self.count = b = n // 8
        p = b * b
        np.testing.assert_allclose(self.basis.T @ self.basis, np.eye(64), atol=1e-11)
        self.blocks, self.lift, self.edges = operators(self.basis, self.idx, self.W)
        self.means = self.blocks[:, :, :3].copy()
        self.cutoff = cutoff
        self.lib = compile_adaptive(k, blocked)
        if blocked:
            assert not self.blocks[0].any()
        self.scratch = np.empty((p, 481 + 4 * k))
        self.metadata = np.empty(6 * p, dtype=np.int32)
        a = np.arange(p, dtype=np.int32).reshape(b, b)
        self.neighbors = np.array(
            [np.roll(a, (x, y), (0, 1)) for x in (-1, 0, 1) for y in (-1, 0, 1)]
        )

    def advance(self, z, base, alpha, ranks, out=None):
        p = self.count**2
        if z.shape != (p, 64) or base.shape != z.shape or ranks.shape != (p,):
            raise ValueError("Invalid coefficient dimensions")
        if out is None:
            out = np.empty_like(z)
        active = self.lib.stage(
            self.count,
            z,
            self.decoder,
            self.blocks,
            self.lift,
            self.edges,
            self.scratch,
            out,
            self.idx,
            *WIND,
            GAMMA,
            self.tol,
            base,
            alpha,
            ranks,
            self.neighbors,
            self.means,
            self.metadata,
        )
        self.active.append(active)
        return out

    def solve(self, q, steps, all_frames=True):
        b = self.count
        if q.shape != (3, b * 8, b * 8):
            raise ValueError("Unexpected grid")
        self.active.clear()
        self.ranks = np.empty((steps + 1, b * b), dtype=np.int32)
        states = np.empty((steps + 1 if all_frames else 1, 3, b * 8, b * 8))
        z = self.encode(q)
        first = np.empty_like(z)
        second = np.empty_like(z)
        for t, ranks in enumerate(self.ranks):
            self.lib.choose(b * b, z, ranks, self.cutoff)
            if all_frames or t == steps:
                fields = self.multiply(z, self.decoder).reshape(b, b, 3, 8, 8)
                np.add(
                    fields.transpose(2, 0, 3, 1, 4),
                    self.background.reshape(3, 1, 1, 1, 1),
                    out=states[t if all_frames else 0].reshape(3, b, 8, b, 8),
                )
            if t < steps:
                self.advance(z, z, 1 / 3, ranks, first)
                self.advance(first, z, 0.5, ranks, second)
                self.advance(second, z, 1.0, ranks, first)
                first, z = z, first
        return states
