"""A shared local POD basis for changes from each trajectory's initial state."""
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np
from scipy import sparse

from ddom_burgers.ddrom.manifolds import AffinePODManifold


def _spacing(model):
    return model.lx / model.nx, model.ly / model.ny


def _curl_features(model, delta):
    """Recover the zero-mean periodic corner potential of a face-field change."""
    dx, dy = _spacing(model)
    bx, by = model.to_fom_state(delta)[4:]
    # Symbols of the forward differences in OTDDFOMModel.div_b.
    gx = np.expm1(2j * np.pi * np.fft.fftfreq(model.nx))[None, :] / dx
    gy = np.expm1(2j * np.pi * np.fft.fftfreq(model.ny))[:, None] / dy
    denom = abs(gx)**2 + abs(gy)**2
    denom[0, 0] = 1.0
    spectrum = (gy.conj() * np.fft.fft2(bx) - gx.conj() * np.fft.fft2(by)) / denom
    potential = np.fft.ifft2(spectrum).real
    reconstructed = ((np.roll(potential, -1, 0) - potential) / dy,
                     (potential - np.roll(potential, -1, 1)) / dx)
    if not np.allclose(reconstructed, (bx, by), atol=1e-11, rtol=1e-10):
        raise ValueError("Curl POD needs changes with zero mean magnetic flux and zero div B")
    nt, _, sy, sx = model.shape
    tiles = potential.reshape(model.nsub_y, sy, model.nsub_x, sx).transpose(0, 2, 1, 3)
    # Scale by one cell width to give this feature magnetic field units.
    return np.concatenate((delta[:, :4], tiles.reshape(nt, 1, sy, sx) / np.sqrt(dx*dy)), axis=1)


@dataclass(frozen=True)
class SharedPOD:
    """One orthonormal basis for every tile, transferable at fixed cell spacing."""

    tile_shape: tuple
    spacing: tuple
    representation: str
    basis: np.ndarray
    singular_values: np.ndarray

    def __post_init__(self):
        if self.representation not in ("state", "curl"):
            raise ValueError("representation must be 'state' or 'curl'")
        ncell = int(np.prod(self.tile_shape))
        n = (5 if self.representation == "curl" else 6) * ncell
        # Use the repository's POD checks and immutable, owned storage.
        pod = AffinePODManifold(np.zeros(n), self.basis)
        object.__setattr__(self, "basis", pod.Phi)
        if self.representation == "curl":
            # One global constant in Az maps to zero on every magnetic face.
            gauge = np.zeros(n)
            gauge[-ncell:] = 1 / np.sqrt(ncell)
            if np.linalg.norm(gauge - pod.Phi @ (pod.Phi.T @ gauge)) < 1e-10:
                raise ValueError("Basis contains a constant potential gauge mode. Reduce the rank.")

    @property
    def rank(self):
        return self.basis.shape[1]

    def truncate(self, rank):
        if not isinstance(rank, Integral) or isinstance(rank, bool) or not 1 <= rank <= self.rank:
            raise ValueError("rank must be between 1 and the stored POD rank")
        return replace(self, basis=self.basis[:, :rank])

    def save(self, path):
        np.savez_compressed(path, tile_shape=self.tile_shape, spacing=self.spacing,
                            representation=self.representation, basis=self.basis,
                            singular_values=self.singular_values)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            return cls(tuple(f["tile_shape"]), tuple(f["spacing"]), f["representation"].item(),
                       f["basis"], f["singular_values"])

    def decoder(self, model):
        """Return the sparse linear map from tile coefficients to physical DD increments."""
        nt, _, sy, sx = model.shape
        if self.tile_shape != (sy, sx) or not np.allclose(
                self.spacing, _spacing(model), rtol=1e-13, atol=0):
            raise ValueError("POD tile shape and cell spacing must match the target mesh")
        local = sparse.kron(sparse.eye(nt), self.basis, format="csr")
        if self.representation == "state":
            return local

        # The existing CT matrix maps Ez to (-Dy Ez, Dx Ez). Insert -Az in
        # the corner slots so neighboring tiles use the same potential.
        n = sy * sx
        hydro = sparse.block_diag((sparse.eye(4*n), sparse.csr_matrix((2*n, n))), format="csr")
        insert = sparse.block_diag((sparse.csr_matrix((8*n, 4*n)), sparse.eye(n)), format="csr")
        h = np.sqrt(np.prod(self.spacing))
        cells = sparse.kron(sparse.eye(nt), hydro, format="csr")
        corners = sparse.kron(sparse.eye(nt), insert, format="csr")
        return (cells - h * (model._difference_matrix @ corners)) @ local


def fit_shared_pod(model, snapshots, rank, *, representation="curl"):
    """Pool all training tiles. Input shape is ([case,] time, tile, 6, sy, sx)."""
    data = np.asarray(snapshots, dtype=np.float64)
    if data.ndim == 5:
        data = data[None]
    if (data.ndim != 6 or data.shape[2:] != model.shape or data.shape[0] == 0
            or data.shape[1] < 2 or not np.isfinite(data).all()):
        raise ValueError("Expected finite DD trajectories with at least two snapshots each")
    if representation not in ("state", "curl"):
        raise ValueError("representation must be 'state' or 'curl'")
    if not isinstance(rank, Integral) or isinstance(rank, bool) or rank < 1:
        raise ValueError("rank must be a positive integer")

    rows = []
    for case in data:
        for snapshot in case[1:]:
            delta = snapshot - case[0]
            features = _curl_features(model, delta) if representation == "curl" else delta
            rows.append(features.reshape(model.shape[0], -1))
    samples = np.vstack(rows)
    _, sigma, vt = np.linalg.svd(samples, full_matrices=False)
    tol = np.finfo(float).eps * max(samples.shape) * sigma[0]
    numerical_rank = np.count_nonzero(sigma > tol)
    if rank > numerical_rank:
        raise ValueError(f"Requested rank {rank} exceeds training rank {numerical_rank}")
    return SharedPOD(model.shape[2:], _spacing(model), representation, vt[:rank].T, sigma)
