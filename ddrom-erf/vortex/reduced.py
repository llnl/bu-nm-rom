"""Offline Galerkin stencil and conservative sampled-flux lifting for the vortex."""

import ctypes as ct
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from hyper import Accelerated
from vortex import DT, DX, SOUND, WIND, GAMMA, ROOT, average, divergence, flux

SCALE = -DT * SOUND / DX


def operators(basis, ids, W):
    # Apply the linearization to each basis vector on the central patch.
    # A 3 by 3 patch box contains the complete support of its response.
    rank = basis.shape[1]
    k = W.shape[0]
    q = np.zeros((3, 24, 24, rank))
    q[:, 8:16, 8:16] = basis.reshape(3, 8, 8, rank)
    d = q[0]
    inc = [divergence(q[1], q[2])]
    for a in range(2):
        v = q[a + 1] - WIND[a] * average(d, a)
        faces = [
            WIND[a] * average(q[b + 1], a)
            + flux(v, WIND[b], b)
            + (np.roll(d, 1, a) if a == b else 0)
            for b in range(2)
        ]
        inc.append(divergence(*faces))
    blocks = (
        SCALE
        * np.array(inc)
        .reshape(3, 3, 8, 3, 8, rank)
        .transpose(1, 3, 5, 0, 2, 4)
        .reshape(9, rank, 192)
        @ basis
    )
    # A lower face contributes -scale at its own cell and +scale at the
    # preceding cell. Pack the two outgoing edge traces after the local lift.
    P = np.zeros((k, 64))
    P[:, ids[:k]] = np.eye(k)
    P[:, ids[k:]] = W
    B = basis.reshape(3, 8, 8, rank)[1:]
    lift = np.zeros((4, k, rank + 32))
    edges = np.empty((2, 16, rank))
    for a in range(2):
        for b in range(2):
            neighbor = np.roll(B[a], 1, b)
            first = (0, slice(None)) if b == 0 else (slice(None), 0)
            edges[b, 8 * a : 8 * a + 8] = SCALE * neighbor[first]
            neighbor[first] = 0
            lift[2 * a + b, :, :rank] = SCALE * P @ (neighbor - B[a]).reshape(64, rank)
            j = rank + 16 * b + 8 * a
            lift[2 * a + b, :, j : j + 8] = P.reshape(k, 8, 8)[(slice(None),) + first]
    return tuple(
        np.ascontiguousarray(x) for x in (blocks, lift.reshape(4 * k, rank + 32), edges)
    )


def build():
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "stage.dylib"
        subprocess.run(
            [
                "clang++",
                "-std=c++17",
                "-O3",
                "-ffp-contract=fast",
                "-dynamiclib",
                str(ROOT / "stage.cpp"),
                "-framework",
                "Accelerate",
                "-o",
                str(lib),
            ],
            check=True,
        )
        f = ct.CDLL(str(lib)).stage
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = [
        ct.c_int,
        arr,
        arr,
        arr,
        arr,
        arr,
        arr,
        arr,
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        ct.c_double,
        ct.c_double,
        ct.c_double,
        ct.c_double,
        arr,
        ct.c_double,
    ]
    f.restype = ct.c_int
    return f


class Reduced(Accelerated):
    def __init__(self, basis, n, modes, stage, tol=0.005):
        # The fixed-rank stage has workspace for at most 32 x 32 patches.
        if n not in (48, 256):
            raise ValueError("Reduced supports only 48x48 and 256x256 grids")
        super().__init__(basis, 80, n, modes, 48, None, tol)
        if self.basis.shape != (192, 80):
            raise ValueError("Expected 80 joint modes")
        np.testing.assert_allclose(self.basis.T @ self.basis, np.eye(80), atol=1e-11)
        self.blocks, self.lift, self.edges = operators(self.basis, self.idx, self.W)
        self.stage = stage
        self.scratch = np.empty((self.count**2, 864))
        self.decoded = []

    def rhs(self, z, base=None, alpha=0.0):
        if z.shape != (self.count**2, 80):
            raise ValueError("Invalid patch dimensions")
        if base is None:
            base = z
        if base.shape != z.shape:
            raise ValueError("Invalid RK base")
        out = np.empty(z.shape)
        counts = self.stage(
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
        )
        if counts < 0:
            raise ValueError("Unsupported patch grid for the fixed-rank stage")
        self.active.append(counts % 2048)
        self.decoded.append(counts // 2048)
        return out

    def solve(self, q, steps):
        """Fused RK update. Decode directly into the requested output array."""
        b = self.count
        states = np.empty((steps + 1, 3, b * 8, b * 8))
        z = self.encode(q)
        for step in range(steps + 1):
            fields = self.multiply(z, self.decoder).reshape(b, b, 3, 8, 8)
            np.add(
                fields.transpose(2, 0, 3, 1, 4),
                self.background.reshape(3, 1, 1, 1, 1),
                out=states[step].reshape(3, b, 8, b, 8),
            )
            if step < steps:
                first = self.rhs(z, z, 1 / 3)
                second = self.rhs(first, z, 0.5)
                z = self.rhs(second, z, 1.0)
        return states
