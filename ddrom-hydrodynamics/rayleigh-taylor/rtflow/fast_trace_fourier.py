"""Exact horizontal block diagonalization of periodic RT trace systems."""

from functools import partial
from hashlib import file_digest
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import splu


PIVOT_THRESHOLD = 1e-6


def _column_indices(model):
    """Order each horizontal tile column by the same fields and coordinates."""
    fem, tile = model.fem, model.tile
    velocity_size = model.n_u // 2
    trace = model._trace_dofs
    velocity = trace[trace < model.n_u]
    scalar = trace[trace >= model.n_u] - model.n_u
    pressure = np.r_[model.p_nodes[1:], model.p_nodes[0]]
    v_dof = velocity % velocity_size
    width = 2 * fem.nx
    x = np.r_[v_dof % width, 2*(scalar % fem.nx), 2*(pressure % fem.nx)]
    y = np.r_[v_dof // width + 1, 2*(scalar // fem.nx), 2*(pressure // fem.nx)]
    field = np.r_[velocity // velocity_size, np.full(len(scalar), 2), np.full(len(pressure), 3)]
    stride = 2 * tile.m
    columns = fem.nx // tile.m
    indices = np.lexsort((x % stride, y, field, x // stride)).reshape(columns, -1)
    if not np.array_equal((x // stride)[indices], np.broadcast_to(np.arange(columns)[:, None], indices.shape)):
        raise ValueError("Each horizontal RT tile column must have the same trace size")
    for values in (x % stride, y, field):
        if not np.array_equal(values[indices], np.broadcast_to(values[indices[0]], indices.shape)):
            raise ValueError("RT trace maps must repeat on every horizontal tile column")
    return indices


class FourierTraceFactor:
    """Factor the independent horizontal frequencies of a block-circulant trace operator."""

    def __init__(self, matrix, *, columns, pressure_start):
        count, size = columns.shape
        self.columns = columns
        self.inverse = np.argsort(columns.ravel())
        self.pressure_start = pressure_start
        gauge_global = matrix.shape[0]
        self.gauge = int(np.flatnonzero(columns[0] == gauge_global)[0])
        self.gauge_free = np.arange(size) != self.gauge

        # Column two and both its neighbors contain every pressure DOF. The
        # one missing coordinate belongs to column zero in the pinned input.
        anchor = 2
        rows = matrix[columns[anchor], :]
        center = rows[:, columns[anchor]].tocsc()
        before = rows[:, columns[anchor - 1]].tocsc()
        after = rows[:, columns[anchor + 1]].tocsc()
        self.operator_relative_defect = self._check_operator(matrix, center, before, after)

        zero = center + before + after
        zero = zero[self.gauge_free, :][:, self.gauge_free]
        self.zero = self._factor(zero)
        self.wave_factors = []
        for k in range(1, count//2 + 1):
            if 2*k == count:
                self.wave_factors.append((True, self._factor(center-before-after)))
            else:
                phase = np.exp(2j*np.pi*k/count)
                block = center + phase.conjugate()*before + phase*after
                self.wave_factors.append((False, self._factor(block)))

    def _check_operator(self, matrix, center, before, after):
        """Verify the reconstruction on the original gauge-pinned coordinates."""
        probe = np.random.default_rng(614031).standard_normal((matrix.shape[0] + 1, 3))
        probe[-1] = 0.
        field = probe[self.columns]
        count, size, count_probes = field.shape
        x = field.transpose(1, 0, 2).reshape(size, -1)
        previous = np.roll(field, 1, axis=0).transpose(1, 0, 2).reshape(size, -1)
        following = np.roll(field, -1, axis=0).transpose(1, 0, 2).reshape(size, -1)
        action = center @ x + before @ previous + after @ following
        action = action.reshape(size, count, count_probes).transpose(1, 0, 2).reshape(-1, count_probes)
        gauge_pinned = action[self.inverse[:-1]]
        original = matrix @ probe[:-1]
        defect = np.linalg.norm(gauge_pinned-original) / np.linalg.norm(original)
        if not np.isfinite(defect) or defect > 2e-12:
            raise ValueError(f"RT trace operator failed horizontal translation check ({defect:.6g})")
        return float(defect)

    @staticmethod
    def _factor(operator):
        return splu(operator.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=PIVOT_THRESHOLD,
                    options={"SymmetricMode": True})

    def solve(self, rhs):
        """Restore the gauge equation, solve frequencies, and recover the pinned result."""
        full = np.r_[rhs, -np.sum(rhs[self.pressure_start:])]
        wave = np.fft.rfft(full[self.columns], axis=0)
        # The constant pressure nullspace lives at frequency zero. Its
        # compatible right-hand side follows from the restored equation.
        wave[0, self.gauge_free] = self.zero.solve(wave[0, self.gauge_free].real)
        wave[0, self.gauge] = 0.
        for k, (real, factor) in enumerate(self.wave_factors, start=1):
            wave[k] = factor.solve(wave[k].real if real else wave[k])
        reconstructed = np.fft.irfft(wave, n=len(self.columns), axis=0).ravel()[self.inverse]
        reconstructed[self.pressure_start:-1] -= reconstructed[-1]
        return reconstructed[:-1]


def fourier_trace_provider(model):
    """Build a trace-factor factory after the DDModel has assembled its maps."""
    columns = _column_indices(model)
    return partial(FourierTraceFactor, columns=columns, pressure_start=model.n_trace)


def trace_factor_metadata():
    """Return settings for the exact spectral block trace benchmark."""
    with Path(__file__).open("rb") as stream:
        sha = file_digest(stream, "sha256").hexdigest()
    return {"kernel": "fourier-periodic-tile-column-trace", "diagonal_pivot_threshold": PIVOT_THRESHOLD,
            "ordering": "MMD_AT_PLUS_A", "source_sha256": sha}
