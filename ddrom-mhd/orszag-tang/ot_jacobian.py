"""Sparse assembly in DD order. Both rows and columns use C-order flattening."""
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import sparse

from athena_ot import HALO, STENCIL


class ResidualPhase(NamedTuple):
    residual: np.ndarray
    phase_seconds: float
    metadata: dict


class JacobianPhase(NamedTuple):
    jacobian: sparse.csr_matrix
    phase_seconds: float
    metadata: dict


@dataclass
class LinearizationCache:
    model_token: object = field(repr=False)
    generation: int
    trial: np.ndarray = field(repr=False)
    dt: float
    consumed: bool = False


def _flux_rows(derivatives, owners):
    """Scatter each local derivative slot to the corresponding DD unknown."""
    _, sy, sx, _ = derivatives.shape
    # Four cells in each direction plus Bx on the right and By on top.
    windows = sliding_window_view(owners, (4, 4), axis=(1, 2))
    cells = windows[:, :sy, :sx].transpose(1, 2, 0, 3, 4).reshape(sy, sx, 96)
    right = windows[4, :sy, 1:sx+1, :, -1]
    top = windows[5, 1:sy+1, :sx, -1, :]
    columns = np.concatenate((cells, right, top), axis=-1).reshape(-1, STENCIL)

    # Compact before scattering. Limiter branches change the numerical support.
    local = sparse.csr_matrix(derivatives.reshape(-1, STENCIL))
    cell = np.repeat(np.arange(local.shape[0]) % (sy * sx), np.diff(local.indptr))
    return local.data, columns[cell, local.indices], local.indptr


def flux_jacobian_blocks(model, q, dt, order):
    """Yield derivatives of owned fluxes and EMFs in global DD columns."""
    nt, _, sy, sx = model.shape
    owners = np.arange(q.size, dtype=np.int32).reshape(model.shape)
    for sid in range(nt):
        state = model._window(q, sid, HALO, HALO + 1)
        ids = model._window(owners, sid, HALO, HALO + 1)
        derivatives = model._block.tangent(state, dt, order)
        block = sparse.csr_matrix(_flux_rows(derivatives, ids), shape=(9*sy*sx, q.size))
        block.sum_duplicates()  # periodic aliases on small grids
        del derivatives
        yield block


def spatial_jacobian(model, q, dt, order):
    """Differentiate each owned face and EMF once, then take the signed differences."""
    blocks = list(flux_jacobian_blocks(model, q, dt, order))
    flux = sparse.vstack(blocks, format="csr")
    del blocks
    result = model._difference_matrix @ flux
    result.sort_indices()
    if not np.isfinite(result.data).all():
        raise FloatingPointError("Nonfinite OT spatial Jacobian")
    return result


def difference_matrix(model):
    """Map owned [Fx, Fy, Ez] to the six conservative rates including periodic CT."""
    nt, _, sy, sx = model.shape
    ids = np.arange(nt * 9 * sy * sx, dtype=np.int32).reshape(nt, 9, sy, sx)
    idx, idy = model.nx / model.lx, model.ny / model.ly
    # Four flux entries per cell equation, two EMFs per magnetic face.
    n = sy * sx
    counts = np.repeat([4, 4, 4, 4, 2, 2], n)
    indptr = np.r_[0, np.cumsum(np.tile(counts, nt))]
    data = np.tile(np.concatenate((np.tile([idx, -idx, idy, -idy], 4*n),
                                   np.tile([idy, -idy], n), np.tile([-idx, idx], n))), nt)
    columns = []
    for sid in range(nt):
        f = model._window(ids, sid, 0, 1)
        columns.extend((
            np.stack((f[:4, :-1, :-1], f[:4, :-1, 1:],
                      f[4:8, :-1, :-1], f[4:8, 1:, :-1]), axis=-1).ravel(),
            np.stack((f[8, :-1, :-1], f[8, 1:, :-1]), axis=-1).ravel(),
            np.stack((f[8, :-1, :-1], f[8, :-1, 1:]), axis=-1).ravel(),
        ))
    return sparse.csr_matrix((data, np.concatenate(columns), indptr),
                             shape=(nt*6*sy*sx, ids.size))
