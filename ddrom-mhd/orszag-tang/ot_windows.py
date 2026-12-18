"""Sampled Athena++ updates and strict admissibility on the full DD grid."""
import ctypes as ct

import numpy as np

from athena_ot import AthenaBlock, _library


class Windows:
    """Origins are periodic global (y, x) indices of 4x4 windows."""

    def __init__(self, model, origins):
        if (model.nx != model.ny or model.nsub_x != model.nsub_y or model.lx != model.ly
                or not model.vortex):
            raise ValueError("Expected a square MHD partition")
        self.model = model
        self.n, self.p = model.nx, model.shape[2]
        a = np.asarray(origins)
        if (a.ndim != 2 or a.shape[1] != 2 or not len(a) or a.dtype.kind not in "iu"
                or np.any(a < 0) or np.any(a >= self.n)):
            raise ValueError("Expected nonempty window origins inside the grid")
        self.origins = np.ascontiguousarray(a, dtype=np.int32)
        h = model.lx / self.n
        self.pred, self.corr = [AthenaBlock(k, k, k*h, k*h, model.gamma, vortex=True)
                                for k in (9, 4)]
        self.lib = _library(True)
        real = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
        ints = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
        self.lib.ot_windows.argtypes = [ct.c_void_p, ct.c_void_p, real, ct.c_int, ct.c_int,
                                        ints, ct.c_int, ct.c_double, real]
        self.lib.ot_windows.restype = ct.c_char_p
        self.lib.ot_minimum.argtypes = [real, ct.c_int, ct.c_int, ct.c_double, real]
        self.lib.ot_minimum.restype = ct.c_int

    def _state(self, q):
        if q.shape != self.model.shape:
            raise ValueError("Wrong state shape")
        return np.ascontiguousarray(q, dtype=float)

    def rhs(self, q, dt):
        out = np.empty((len(self.origins), 6, 4, 4))
        error = self.lib.ot_windows(self.pred._ptr, self.corr._ptr, self._state(q), self.n,
                                    self.p, self.origins, len(out), dt, out)
        if error:
            raise ValueError(error.decode())
        if not np.isfinite(out).all():
            raise FloatingPointError("Nonfinite sampled VL2 step")
        return out

    def minima(self, q):
        out = np.empty(2)
        ok = self.lib.ot_minimum(self._state(q), self.n, self.p, self.model.gamma, out)
        return out if ok else np.full(2, -np.inf)


class PositiveStep:
    """Backtrack in coordinates, re-decoding the nonlinear manifold at every trial."""

    def __init__(self, windows, density=.1, pressure=.04, halvings=12, refinements=5):
        if (not np.isfinite([density, pressure]).all() or min(density, pressure) <= 0
                or min(halvings, refinements) < 0):
            raise ValueError("Invalid positivity parameters")
        self.windows = windows
        self.lower = np.array([density, pressure])
        self.halvings = halvings
        self.refinements = refinements
        self.limited = 0
        self.min_factor = 1.
        self.minima = np.full(2, np.inf)

    def check_initial(self, q):
        if not np.all(self.windows.minima(q) >= self.lower):
            raise ValueError("Initial condition violates positivity bounds")

    def accept(self, decode, previous, candidate, state=None):
        if not np.isfinite(candidate).all():
            raise FloatingPointError("Nonfinite reduced proposal")
        for backtrack in range(self.halvings+1):
            factor = 2.**(-backtrack)
            trial = previous + factor*(candidate-previous) if backtrack else candidate
            q = state if backtrack == 0 and state is not None else decode(trial)
            minima = self.windows.minima(q)
            if np.all(minima >= self.lower):
                if backtrack:
                    # Recover some of the discarded step. No convexity assumption
                    # on the graph: only retain endpoints verified on every cell.
                    high = factor*2
                    for _ in range(self.refinements):
                        mid = .5*(factor+high)
                        x = previous+mid*(candidate-previous)
                        proposal = decode(x)
                        bounds = self.windows.minima(proposal)
                        if np.all(bounds >= self.lower):
                            factor, trial, q, minima = mid, x, proposal, bounds
                        else:
                            high = mid
                self.minima = np.minimum(self.minima, minima)
                self.limited += int(backtrack > 0)
                self.min_factor = min(self.min_factor, factor)
                return q, trial
        raise RuntimeError("No positive reduced update within backtracking limit")
