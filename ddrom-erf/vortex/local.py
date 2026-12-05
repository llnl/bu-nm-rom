"""Parallel patch batches and local nonlinear sampling for smooth vortices."""

import numpy as np
from adaptive import Adaptive, compile_adaptive
from sampler_study import sampler
from reduced import operators


class Local(Adaptive):
    def __init__(self, basis, modes, n, k=28, cutoff=0.002, tol=0.024, oversample=True):
        super().__init__(basis, modes, n, k, cutoff, tol, blocked=True)
        if k > 32:
            raise ValueError("At most 32 samples in the local kernel")
        self.lib = compile_adaptive(k, local=True)
        if oversample:
            ids, P = sampler(modes, k, "oversampled")
            order = np.arange(64, dtype=np.int32)
            _, lift, _ = operators(self.basis, order, np.empty((64, 0)))
            self.idx = np.r_[ids, np.setdiff1d(order, ids)].astype(np.int32)
            self.lift = np.ascontiguousarray(
                (P.T @ lift.reshape(4, 64, 96)).reshape(4 * k, 96)
            )

        self.lib.unpack.argtypes = [self.lib.choose.argtypes[j] for j in (0, 1, 2, 1)]
        self.lib.unpack.restype = None

    def advance(self, z, base, alpha, ranks, out=None):
        raise NotImplementedError("Use solve for packed three-stage updates")

    def solve(self, q, steps, all_frames=True, history=True):
        b = self.count
        p = b * b
        if q.shape != (3, 8 * b, 8 * b):
            raise ValueError("Unexpected grid")
        self.active.clear()
        self.ranks = np.empty((steps + 1, p), np.int32)
        states = np.empty((steps + 1 if all_frames else 1, 3, 8 * b, 8 * b))
        z = np.empty(67 * p)
        dense = self.encode(q)
        z[3 * p :] = dense.ravel()
        first, second = np.empty_like(z), np.empty_like(z)
        last = np.empty_like(z)
        anchor = np.empty_like(z)
        from vortex import WIND, GAMMA

        for t, ranks in enumerate(self.ranks):
            ranks[:] = self.ranks[t - 1] if t else 64
            self.lib.choose(p, z, ranks, self.cutoff)
            if all_frames or t == steps:
                self.lib.unpack(p, z, ranks, dense)
                fields = self.multiply(dense, self.decoder).reshape(b, b, 3, 8, 8)
                np.add(
                    fields.transpose(2, 0, 3, 1, 4),
                    self.background.reshape(3, 1, 1, 1, 1),
                    out=states[t if all_frames else 0].reshape(3, b, 8, b, 8),
                )
            if t < steps:
                two = history and t > 0
                stages = (
                    ((1 / 3, z, first, z), (0.75, first, second, anchor))
                    if two
                    else (
                        (1 / 3, z, first, z),
                        (0.5, first, second, z),
                        (1.0, second, first, z),
                    )
                )
                for a, y, out, base in stages:
                    n = self.lib.stage(
                        b,
                        y,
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
                        a,
                        ranks,
                        self.neighbors,
                        self.means,
                        self.metadata,
                        last.ctypes.data if two and a < 0.4 else None,
                        self.ranks[t - 1] if t else ranks,
                        anchor,
                    )
                    self.active.append(n)
                if two:
                    last, z, second = z, second, last
                else:
                    last, z, first = z, first, last
        return states
