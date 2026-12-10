"""Small-strain compression of an open simple-cubic lattice. SI units."""

from itertools import product
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


def mesh(cells=2, resolution=6, pitch=0.01):
    """Union of three intersecting square struts per cell, with shared nodes."""
    if cells < 1 or resolution < 6 or resolution % 3:
        raise ValueError("use positive cell count and a resolution divisible by 3 >= 6")
    n = cells * resolution
    voxels = np.indices((n, n, n)).reshape(3, -1).T
    inside = (voxels % resolution) // (resolution // 3) == 1
    solid = voxels[inside.sum(axis=1) >= 2]
    corners = np.array(list(product((0, 1), repeat=3)))
    xyz, connectivity = np.unique(
        (solid[:, None] + corners).reshape(-1, 3), axis=0, return_inverse=True
    )
    return xyz * (pitch / resolution), connectivity.reshape(-1, 8)


def stiffness(h, young, poisson):
    """Trilinear hexahedron with 2 x 2 x 2 Gauss integration."""
    mu = young / (2 * (1 + poisson))
    lam = 2 * mu * poisson / (1 - 2 * poisson)
    signs = np.array(list(product((-1, 1), repeat=3)))
    ke = np.zeros((24, 24))
    for point in signs / np.sqrt(3):
        f = 1 + signs * point
        grad = signs * f[:, [1, 2, 0]] * f[:, [2, 0, 1]] / (4 * h)
        # Each row of grad is the physical gradient of one shape function.
        eps = np.einsum("ij,ak->aijk", np.eye(3), grad).reshape(24, 3, 3)
        eps = (eps + eps.swapaxes(1, 2)) / 2
        div = eps.trace(axis1=1, axis2=2)
        e = eps.reshape(24, 9)
        ke += (2 * mu * (e @ e.T) + lam * np.outer(div, div)) * (h / 2) ** 3
    return ke


def solve(cells=2, resolution=6, pitch=0.01, young=1e9, poisson=0.3, strain=0.001):
    xyz, conn = mesh(cells, resolution, pitch)
    ke = stiffness(pitch / resolution, young, poisson)
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(-1, 24)
    k = coo_matrix(
        (
            np.tile(ke.ravel(), len(conn)),
            (dofs.repeat(24, axis=1).ravel(), np.tile(dofs, (1, 24)).ravel()),
        ),
        shape=(xyz.size, xyz.size),
    ).tocsr()
    bottom = np.flatnonzero(xyz[:, 2] == 0)
    top = np.flatnonzero(xyz[:, 2] == xyz[:, 2].max())
    # Frictionless platens. Remove two translations and one rotation in plane.
    first = bottom[0]
    second = bottom[np.argmax(xyz[bottom, 0])]
    pinned = [3 * first, 3 * first + 1, 3 * second + 1]
    free = np.ones(xyz.size, dtype=bool)
    free[np.r_[3 * bottom + 2, 3 * top + 2, pinned]] = False
    u = np.zeros(xyz.size)
    shortening = strain * cells * pitch
    u[3 * top + 2] = -shortening
    u[free] = spsolve(k[free][:, free], -(k @ u)[free])
    reaction = k @ u
    load = -reaction[3 * top + 2].sum()
    energy = 0.5 * u @ reaction
    assert np.isfinite(u).all() and load > 0
    assert np.linalg.norm(reaction[free]) < 1e-9 * load
    assert abs(load - reaction[3 * bottom + 2].sum()) < 1e-9 * load
    assert abs(2 * energy - load * shortening) < 1e-9 * load * shortening
    return xyz, conn, u.reshape(-1, 3), load, energy


if __name__ == "__main__":
    xyz, conn, u, load, energy = solve()
    print(f"{len(conn)} hex elements, {xyz.size} displacement DOFs")
    print(f"Compressive force {load:.6g} N, strain energy {energy:.6g} J")
