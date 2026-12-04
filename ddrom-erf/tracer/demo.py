"""Standalone DD-LS-ROM for the y-invariant ERF ScalarAdvectionShearedU regression."""

from pathlib import Path
import tempfile
import json
import numpy as np
import scipy.sparse as sp
import matplotlib

matplotlib.use("Agg")
import sys

# Reuse the existing POD trainer and its block ordering in this checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ddrom-ns"))
from ddrom.train.train_pod import train_pod_cov

ROOT = Path(__file__).resolve().parent
GOLD = ROOT.parent / "reference/erf.npz"
DX = 0.125
STEPS = 80
with np.load(GOLD, allow_pickle=False) as data:
    END = float(data["tracer_time"])
DT = END / STEPS
BLOCK = 8


def read_gold():
    """Return the y-invariant ERF rhoadv_0 plane."""
    with np.load(GOLD, allow_pickle=False) as data:
        return data["tracer"]


def initial(n, radius, x0, z0):
    c = (np.arange(n) + 0.5) * DX
    r = np.hypot(c[:, None] - x0, c[None, :] - z0)
    return 0.25 * (1 + np.cos(np.pi * np.minimum(r / radius, 1)))


STENCIL = [
    (shift, coefficient / (6 * DX))
    for shift, coefficient in [(2, 1), (1, -6), (0, 3), (-1, 2)]
]


def wind_profile(z, speed):
    return speed * np.log1p(z / 0.1) / np.log1p(80 / 0.1)


def transport(n, speed):
    """Periodic third-order upwind flux divergence in x, one wind per height."""
    z = (np.arange(n) + 0.5) * DX
    wind = wind_profile(z, speed)
    identity = sp.eye(n, format="csr")
    i = np.arange(n)
    derivative = sum(weight * identity[(i - shift) % n] for shift, weight in STENCIL)
    return sp.kron(-derivative, sp.diags(wind), format="csr")


def integrate(operator, state):
    history = [state]
    for _ in range(STEPS):
        stage = state + (DT / 3) * (operator @ state)
        stage = state + (DT / 2) * (operator @ stage)
        state = state + DT * (operator @ stage)
        history.append(state)
    return np.array(history)


def train():
    # The upstream scalar slot is named pressure. Here it carries rhoadv_0.
    with tempfile.TemporaryDirectory() as tmp:
        cases = []
        for k, (speed, radius, x, z) in enumerate(
            [
                (6, 1.1, 1.7, 1.6),
                (9, 1.3, 2.2, 2.4),
                (7, 1.5, 2.0, 2.0),
                (10, 1.2, 1.5, 2.1),
            ]
        ):
            case = Path(tmp) / str(k)
            case.mkdir()
            cases.append(str(case))
            n = 32
            snapshots = integrate(transport(n, speed), initial(n, radius, x, z).ravel())
            np.savez(
                case / "snapshots.npz",
                pressure=snapshots.reshape(-1, n, n),
                velocity=np.zeros((len(snapshots), n, n, 2)),
                nx=n,
                ny=n,
                nsub_x=n // BLOCK,
                nsub_y=n // BLOCK,
            )
        _, _, modes, _, count = train_pod_cov(cases, "p")
    return modes, count


def wide_modes():
    modes = np.load(ROOT / "wide_pod_12.npy", allow_pickle=False)
    if modes.shape != (BLOCK**2, 11):
        raise ValueError("Expected 11 learned modes plus the constant direction")
    return modes


def local_basis(modes, rank):
    # Include a constant local mode so the projected flux balance preserves mass.
    return np.linalg.qr(np.column_stack((np.ones(BLOCK**2), modes[:, : rank - 1])))[0]


class TracerROM:
    """Shared-basis Galerkin operator for periodic x transport at fixed wind."""

    def __init__(self, modes, rank, n=64):
        if n % BLOCK or n < BLOCK or not 1 <= rank <= BLOCK**2:
            raise ValueError(
                "Use complete patches and a rank between 1 and the patch size"
            )
        self.n = n
        self.bands = n // BLOCK
        self.rank = rank
        self.basis = local_basis(modes, rank)
        self.powers = self._time_maps()

    def _time_maps(self):
        # Each height band evolves independently. Within one band the operator
        # is block circulant in x, so only one block row needs to be projected.
        bands, rank = self.bands, self.rank
        z = (np.arange(self.n) + 0.5) * DX
        wind = wind_profile(z, 8).reshape(bands, 1, BLOCK, 1)
        local = self.basis.reshape(BLOCK, BLOCK, rank)
        padded = np.pad(local, ((BLOCK, BLOCK), (0, 0), (0, 0)))
        gradient = sum(
            weight * np.roll(padded, shift, axis=0) for shift, weight in STENCIL
        )
        tendencies = gradient.reshape(3, 1, BLOCK, BLOCK, rank) * (-DT * wind)
        blocks = self.basis.T @ tendencies.reshape(3, bands, BLOCK**2, rank)

        # Row vectors evolve by right multiplication. A source patch affects
        # its left neighbor, itself and its right neighbor, with periodic wrap.
        row = np.zeros((bands, rank, bands, rank))
        for offset, block in zip((-1, 0, 1), blocks):
            row[:, :, offset % bands, :] += block.transpose(0, 2, 1)
        # A real FFT diagonalizes the cyclic shifts between patches. Each
        # frequency now needs only a rank-by-rank matrix per height band.
        matrix = np.fft.rfft(row, axis=2).transpose(0, 2, 1, 3).copy()
        square = matrix @ matrix
        step = np.eye(rank) + matrix + square / 2 + (square @ matrix) / 6
        powers = [step]
        while 2 ** len(powers) <= STEPS:
            powers.append(powers[-1] @ powers[-1])
        return powers

    def project(self, field):
        b = self.bands
        patches = field.reshape(b, BLOCK, b, BLOCK).transpose(2, 0, 1, 3)
        return (patches.reshape(b * b, BLOCK**2) @ self.basis).reshape(b, -1)

    def _advance_bands(self, coefficients, active):
        # Apply P^k to the first k states to generate the next k at once.
        b = self.bands
        history = np.empty(
            (len(coefficients), b // 2 + 1, STEPS + 1, self.rank), complex
        )
        history[:, :, 0] = np.fft.rfft(coefficients.reshape(-1, b, self.rank), axis=1)
        for level, power in enumerate(self.powers):
            k = 2**level
            count = min(k, STEPS + 1 - k)
            np.matmul(
                history[:, :, :count], power[active], out=history[:, :, k : k + count]
            )
        states = np.fft.irfft(history.transpose(0, 2, 1, 3), n=b, axis=2)
        return states.reshape(len(coefficients), STEPS + 1, b * self.rank)

    def advance(self, initial_coefficients):
        return self._advance_bands(initial_coefficients, slice(None))

    def _decode_bands(self, history, indices):
        fields = np.zeros((STEPS + 1, self.n, self.n))
        for band, coefficients in zip(indices, history):
            values = coefficients.reshape(-1, self.rank) @ self.basis.T
            start = band * BLOCK
            fields[:, :, start : start + BLOCK] = values.reshape(
                STEPS + 1, self.n, BLOCK
            )
        return fields

    def reconstruct(self, history):
        return self._decode_bands(history, range(self.bands))

    def predict(self, field):
        # With no vertical transport, an exactly empty band stays empty.
        coefficients = self.project(field)
        indices = np.flatnonzero(np.any(coefficients, axis=1))
        if not len(indices):
            return np.zeros((STEPS + 1, self.n, self.n))
        active = indices
        if indices[-1] - indices[0] + 1 == len(indices):
            active = slice(indices[0], indices[-1] + 1)
        history = self._advance_bands(coefficients[active], active)
        return self._decode_bands(history, indices)


def solve(modes, rank, n=64):
    return TracerROM(modes, rank, n).predict(initial(n, 2, 4, 4))


def rel(pred, ref):
    return float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))


def main():
    modes = wide_modes()
    full = integrate(transport(64, 8), initial(64, 2, 4, 4).ravel()).reshape(-1, 64, 64)
    gold = read_gold()
    full_error = rel(full[-1], gold)
    assert full_error < 1e-11, "Full-grid transport fails the ERF regression check"
    rom = solve(modes, 12)
    final_error = rel(rom[-1], gold)
    mass = rom.sum(axis=(1, 2))
    drift = float(np.max(abs(mass / full[0].sum() - 1)))
    np.testing.assert_allclose(final_error, 0.018981679876014068, atol=1e-11)
    assert drift < 1e-12
    summary = dict(
        training_grid=48,
        basis_file="wide_pod_12.npy",
        area_ratio=(64 / 48) ** 2,
        seconds=END,
        steps=STEPS,
        local_rank=12,
        independent_cells=4096,
        coordinates=768,
        max_relative_mass_drift=drift,
        full_vs_erf_final=full_error,
        rom_vs_erf_final_by_rank={12: final_error},
        rom_vs_full_space_time=rel(rom, full),
        peak_absolute_error=float(abs(rom[-1] - gold).max()),
    )
    print(json.dumps(summary, indent=2))
    (ROOT / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    from render import present
    from benchmark import main as benchmark

    present(full, rom, gold, DT, benchmark())


if __name__ == "__main__":
    main()
