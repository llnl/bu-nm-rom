"""Bandwise exact operator assembly and output for orthogonal joint LSPG."""

from copy import copy
from functools import lru_cache

import numpy as np
from numba import njit
from scipy import fft

try:
    from scipy.fft._pocketfft.pypocketfft import c2r
except ImportError:  # scipy.fft public fallback
    c2r = None


def unpack(c, work):
    """Invert the patch shifts directly into (time, x patch, z patch, mode)."""
    target = work.transpose(2, 1, 0, 3)
    if c2r is None:
        target[:] = fft.irfft(c, n=work.shape[1], axis=1)
    else:
        c2r(
            c,
            axes=(1,),
            lastsize=work.shape[1],
            forward=False,
            inorm=2,
            out=target,
            nthreads=1,
        )


class Accelerated:
    """Reorder the exact block applications and decode contiguous groups of frames."""

    def __init__(self, parent):
        if parent.form != "lspg":
            raise ValueError("Requires disjoint, orthonormal POD or modal patches")
        self.s = parent.s
        self.zones = parent.zones
        self.dofs, self.patches = parent.dofs, sum(z.patches for z in self.zones)

    def run(self, initial):
        s = self.s
        out = np.empty((s.frames, s.n, s.n))
        for z in self.zones:
            self.write(z, z.rollout(z.encode(initial)), out)
        return out

    @staticmethod
    def write(z, c, out):
        nt, q, h, r, b = len(out), z.q, z.nz, z.r, z.b
        dest = out[:, :, z.lo : z.hi].reshape(nt, q, b, h, b)
        size = min(nt, max(4, 262144 // (q * h * b * b)))
        work = np.empty((size, q, h, r))
        decoded = np.empty((size * q * h, b * b))
        for t in range(0, nt, size):
            n = min(size, nt - t)
            unpack(c[:, :, t : t + n], work[:n])
            block = decoded[: n * q * h]
            np.matmul(work[:n].reshape(-1, r), z.D.T, out=block)
            dest[t : t + n] = block.reshape(n, q, h, b, b).transpose(0, 1, 3, 2, 4)


@njit
def _split(block, active, slots, cutoff):
    count = 0
    for i in range(block.shape[0]):
        squared = 0.0
        for j in range(1, block.shape[1]):
            squared += block[i, j] ** 2
        if squared > cutoff:
            slots[i] = count
            for j in range(block.shape[1]):
                active[count, j] = block[i, j]
            count += 1
        else:
            slots[i] = -1
    return count


class Bounded(Accelerated):
    """Keep every mean mode. Omit only a norm-bounded POD fluctuation at output."""

    def __init__(self, parent, budget=1e-7):
        super().__init__(parent)
        if parent.kind != "pod" or not 0 <= budget <= 1:
            raise ValueError(
                "Use the mean-preserving POD with a finite nonnegative tolerance"
            )
        self.budget = budget

    def run(self, initial):
        s = self.s
        out = np.empty((s.frames, s.n, s.n))
        scale = np.sum(initial**2) * self.budget**2 / s.n**2
        for z in self.zones:
            self.write_bounded(z, z.rollout(z.encode(initial)), out, scale * z.b * z.b)
        return out

    @staticmethod
    def write_bounded(z, c, out, cutoff):
        nt, q, h, r, b = len(out), z.q, z.nz, z.r, z.b
        size = min(nt, max(4, 524288 // (q * h * b * b)))
        work = np.empty((size, q, h, r))
        decoded = np.empty((size * q * h, b * b))
        active = np.empty((size * q * h, r))
        slots = np.empty(size * q * h, np.int64)
        for t in range(0, nt, size):
            n = min(size, nt - t)
            unpack(c[:, :, t : t + n], work[:n])
            block = work[:n].reshape(-1, r)
            rows = _split(block, active, slots, cutoff)
            np.matmul(active[:rows], z.D.T, out=decoded[:rows])
            EMIT[b](block, decoded, slots, out[t : t + n], z.lo, h, q)


def _emitter(b):
    @njit
    def emit(block, values, slots, dest, base, h, q):
        # Traverse the complete output in row order. Positive slots share
        # one dense fluctuation map, every other patch retains its mean.
        i = 0
        for t in range(dest.shape[0]):
            for p in range(q):
                for j in range(b):
                    for l in range(h):
                        a = slots[i + l]
                        z = base + l * b
                        if a >= 0:
                            for k in range(b):
                                dest[t, p * b + j, z + k] = values[a, j * b + k]
                        else:
                            c = block[i + l, 0] / b
                            for k in range(b):
                                dest[t, p * b + j, z + k] = c
                i += h

    return emit


EMIT = {b: _emitter(b) for b in (4, 8, 16)}


@lru_cache(None)
def _fuse(b, r):
    @njit
    def decode(block, D, out, base, cutoff):
        nt, q, h, _ = block.shape
        for t in range(nt):
            for p in range(q):
                for a in range(h):
                    mode = block[t, p, a]
                    squared = 0.0
                    for k in range(1, r):
                        squared += mode[k] * mode[k]
                    z = base + b * a
                    if squared <= cutoff:
                        c = mode[0] / b
                        for j in range(b):
                            for l in range(b):
                                out[t, p * b + j, z + l] = c
                    else:
                        for j in range(b):
                            for l in range(b):
                                v = mode[0] / b
                                for k in range(1, r):
                                    v += mode[k] * D[k, j, l]
                                out[t, p * b + j, z + l] = v

    return decode


class Fused(Bounded):
    """Short POD sums write to each patch directly. Use packed GEMM at high rank."""

    def __init__(self, parent, budget=1.0e-6):
        super().__init__(parent, budget)
        self.maps = [
            np.ascontiguousarray(z.D.T.reshape(z.r, z.b, z.b)) for z in self.zones
        ]

    def run(self, initial):
        s = self.s
        out = np.empty((s.frames, s.n, s.n))
        scale = np.sum(initial**2) * self.budget**2 / s.n**2
        for z, D in zip(self.zones, self.maps):
            c = z.rollout(z.encode(initial))
            if z.r > 16 or z.b == 4:
                self.write_bounded(z, c, out, scale * z.b * z.b)
            else:
                work = np.empty((s.frames, z.q, z.nz, z.r))
                unpack(c, work)
                _fuse(z.b, z.r)(work, D, out, z.lo, scale * z.b * z.b)
        return out


class Blocked(Bounded):
    """Keep the entire lower dictionary, pack upper POD tails in small groups.

    Band boundaries are defined by the rank and FP64 reduced storage required
    for the RK3 powers and mode histories. Every band is advanced in full.
    """

    def __init__(self, parent, budget, capacity=6 * 1024 * 1024):
        super().__init__(parent, budget)
        self.groups = []
        for zone in self.zones:
            per_band = (
                sum(a[0].nbytes for a in zone.powers)
                + self.s.frames * zone.r * (zone.q + 1) * 16
            )
            width = max(1, capacity // per_band)
            for a in range(0, zone.nz, width):
                end = min(a + width, zone.nz)
                group = copy(zone)
                group.lo = zone.lo + a * zone.b
                group.hi = zone.lo + end * zone.b
                group.nz = end - a
                group.powers = [A[a:end] for A in zone.powers]
                self.groups.append(group)

    def run(self, initial):
        s = self.s
        out = np.empty((s.frames, s.n, s.n))
        scale = np.sum(initial**2) * self.budget**2 / s.n**2
        for group in self.groups:
            c = group.rollout(group.encode(initial))
            if group.b == 4:
                self.write(group, c, out)
            else:
                self.write_bounded(group, c, out, scale * group.b**2)
            del c
        return out
