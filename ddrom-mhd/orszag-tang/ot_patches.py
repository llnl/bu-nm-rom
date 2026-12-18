"""Shared curl POD on a regular grid of patches independent of the vortex layout."""
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk

from ot_pod import SharedPOD, _curl_features, _spacing


def fit_patch_pod(cases, rank, stride=5):
    """Accumulate X.T @ X one native frame at a time, with a separate IC per case."""
    if not cases or stride < 1:
        raise ValueError("Need training cases and a positive frame stride")
    model = cases[0].model
    sy, sx = model.shape[2:]
    features = 5*sy*sx
    if not 1 <= rank <= features:
        raise ValueError("Invalid patch POD rank")
    gram = np.zeros((features, features), order="F")
    samples = 0
    for case in cases:
        m = case.model
        if m.shape[2:] != (sy, sx) or _spacing(m) != _spacing(model):
            raise ValueError("All cases must use the same patches and cell spacing")
        initial = case.frame(0)
        for j in range(stride, case.frames, stride):
            delta = case.frame(j) - initial
            block = _curl_features(m, delta).reshape(m.shape[0], features)
            gram = dsyrk(1., block.T, beta=1., c=gram, lower=1, overwrite_c=1)
            samples += len(block)
    if not samples:
        raise ValueError("No frames selected for POD")
    values, vectors = eigh(gram, lower=True, overwrite_a=True,
                           subset_by_index=[features-rank, features-1])
    if values[0] <= np.finfo(float).eps * features * values[-1]:
        raise ValueError("Rank exceeds resolved patch covariance rank")
    return SharedPOD((sy, sx), _spacing(model), "curl", vectors[:, ::-1], np.sqrt(values[::-1]))


class PatchDecoder:
    """Apply the same global curl as SharedPOD.decoder without replicating its matrix."""

    def __init__(self, model, initial, pod):
        nt, _, sy, sx = model.shape
        if (pod.representation != "curl" or pod.tile_shape != (sy, sx)
                or not np.allclose(pod.spacing, _spacing(model), rtol=1e-13, atol=0)):
            raise ValueError("Need a curl basis matching patch dimensions and cell spacing")
        self.fom, self.pod = model, pod
        self.reference = model._state(initial).flatten()
        self.reference.setflags(write=False)
        self.grid = (model.nsub_y, model.nsub_x)
        self.width = 6*sy*sx
        self.size = nt * pod.rank

        # The upper Bx row and rightmost By column each use a potential
        # from the adjacent patch. Keep just those neighbor contributions.
        dx, dy = pod.spacing
        h = np.sqrt(dx*dy)
        modes = pod.basis.reshape(5, sy, sx, pod.rank)
        az = modes[4]
        own = np.empty((6, sy, sx, pod.rank))
        own[:4] = modes[:4]
        own[4] = np.diff(az, axis=0, append=np.zeros_like(az[:1])) * (h/dy)
        own[5] = -np.diff(az, axis=1, append=np.zeros_like(az[:, :1])) * (h/dx)
        self.local = own.reshape(self.width, pod.rank)
        rows = np.arange(self.width).reshape(6, sy, sx)
        self.edges = ((0, rows[4, -1, :], az[0]*(h/dy)),
                      (1, rows[5, :, -1], -az[:, 0]*(h/dx)))

    def _shift(self, matrix, shift, axis):
        return np.roll(matrix.reshape(*self.grid, -1), shift, axis=axis).reshape(matrix.shape)

    def decode_global(self, z):
        z = np.asarray(z, dtype=float)
        if z.shape != (self.size,) or not np.isfinite(z).all():
            raise ValueError("Invalid reduced patch vector")
        coeff = z.reshape(-1, self.pod.rank)
        delta = coeff @ self.local.T
        for axis, rows, block in self.edges:
            delta[:, rows] += self._shift(coeff, -1, axis) @ block.T
        result = delta.ravel()
        result += self.reference
        return result

    def adjoint(self, delta):
        fields = delta.reshape(-1, self.width)
        rhs = fields @ self.local
        for axis, rows, block in self.edges:
            rhs += self._shift(fields[:, rows] @ block, 1, axis)
        return rhs.ravel()


class PatchProjection:
    """Exact periodic least-squares projection via the patch-grid Fourier modes.

    With shared local decoder D and high-edge contributions E_x, E_y, each
    frequency has decoder D + exp(i k_x) E_x + exp(i k_y) E_y. Its Gram
    matrix is rank-by-rank. The two edge blocks occupy disjoint field rows.
    """

    def __init__(self, rom):
        self.rom = rom
        ny, nx = rom.grid
        ky = np.fft.fftfreq(ny)[:, None]
        kx = np.fft.rfftfreq(nx)[None, :]
        local = rom.local
        diag = local.T @ local
        for _, _, edge in rom.edges:
            diag += edge.T @ edge
        shape = (ny, nx//2+1, rom.pod.rank, rom.pod.rank)
        symbol = np.broadcast_to(diag, shape).astype(complex)
        for axis, rows, edge in rom.edges:
            cross = local[rows].T @ edge
            phase = np.exp(2j*np.pi*(ky, kx)[axis])[..., None, None]
            symbol += phase*cross + phase.conj()*cross.T
        self.inverse = np.linalg.inv(symbol)

    def solve_gram(self, rhs):
        """Apply the inverse patch Gram, also used as a graph preconditioner."""
        rom = self.rom
        rhs = rhs.reshape(*rom.grid, rom.pod.rank)
        modes = np.fft.rfft2(rhs, axes=(0, 1))
        zhat = (self.inverse @ modes[..., None])[..., 0]
        return np.fft.irfft2(zhat, s=rom.grid, axes=(0, 1)).ravel()

    def project(self, state):
        rom = self.rom
        delta = rom.fom._state(state).ravel() - rom.reference
        z = self.solve_gram(rom.adjoint(delta))
        return rom.decode_global(z).reshape(rom.fom.shape), z
