"""Conforming face POD for a lattice assembled from identical solid cells."""

from itertools import product
import numpy as np
from scipy.linalg import block_diag, solve, null_space
from scipy.sparse import coo_matrix, issparse
from compression import mesh, stiffness
from direct import Factor

PITCH = 0.01
R = 6
E = 1e9
NU = 0.3


def dofs(nodes):
    return (3 * nodes[..., None] + np.arange(3)).reshape(*nodes.shape[:-1], -1)


def assemble(size, parts):
    """Scatter repeated local stiffness matrices into a common sparse system."""
    i, j, v = [], [], []
    for ids, k in parts:
        if issparse(k):
            entries = k.tocoo()
            a, b, values = entries.row, entries.col, entries.data
        else:
            a, b = np.nonzero(k)
            values = k[a, b]
        i.append(ids[:, a].ravel())
        j.append(ids[:, b].ravel())
        v.append(np.tile(values, len(ids)))

    def join(blocks):
        return blocks[0] if len(blocks) == 1 else np.concatenate(blocks)

    mat = coo_matrix((join(v), (join(i), join(j))), shape=(size, size))
    del i, j, v
    mat = mat.tocsr()
    mat.eliminate_zeros()
    return mat


class Cell:
    def __init__(self, resolution=R):
        self.resolution = resolution
        self.face_width = resolution // 3 + 1
        self.face_size = 3 * self.face_width**2
        xyz, conn = mesh(1, resolution, PITCH)
        self.elements = len(conn)
        self.x = np.rint(xyz * resolution / PITCH).astype(int)
        self.k = assemble(
            xyz.size, [(dofs(conn), stiffness(PITCH / resolution, E, NU))]
        )
        # Same tangential coordinates and component order on both sides.
        faces = []
        for a in range(3):
            t = [(a + 1) % 3, (a + 2) % 3, a]
            for end in (0, resolution):
                ids = np.flatnonzero(self.x[:, a] == end)
                order = np.lexsort(self.x[ids][:, t[:2]].T[::-1])
                faces.append((3 * ids[order, None] + t).ravel())
        self.faces = np.array(faces)
        boundary = self.faces.ravel()
        interior = np.setdiff1d(np.arange(xyz.size), boundary)
        H = np.zeros((xyz.size, len(boundary)))
        H[boundary] = np.eye(len(boundary))
        H[interior] = -solve(
            self.k[np.ix_(interior, interior)].toarray(),
            self.k[np.ix_(interior, boundary)].toarray(),
            assume_a="pos",
        )
        self.H = H
        self.schur = H.T @ (self.k @ H)

    def operators(self, basis):
        blocks = []
        for plate in (-1, 0, 1):
            T = block_diag(
                *[
                    np.eye(self.face_size) if j == plate + 4 and plate >= 0 else basis
                    for j in range(6)
                ]
            )
            blocks.append((T.T @ self.schur @ T, self.H @ T))
        return blocks


class Geometry:
    def __init__(self, n, cell):
        if n < 2:
            raise ValueError("at least two cells per side")
        resolution = cell.resolution
        self.n = n
        self.pos = np.array(list(product(range(n), repeat=3)))
        x = self.pos[:, None, :] * resolution + cell.x
        flat = np.ravel_multi_index(x.reshape(-1, 3).T, (n * resolution + 1,) * 3)
        labels, ids = np.unique(flat, return_inverse=True)
        self.xyz = (
            np.array(np.unravel_index(labels, (n * resolution + 1,) * 3)).T
            * PITCH
            / resolution
        )
        self.ids = dofs(ids.reshape(len(x), -1)).astype(np.int32)
        self.size = self.xyz.size
        centers = (
            self.pos[:, None, :] * 2
            + 1
            + np.repeat(np.eye(3, dtype=int), 2, axis=0) * np.tile([-1, 1], 3)[:, None]
        )
        self.centers, ix = np.unique(
            centers.reshape(-1, 3), axis=0, return_inverse=True
        )
        self.ports = ix.reshape(-1, 6)
        self.which = np.where(
            self.pos[:, 2] == 0, 1, np.where(self.pos[:, 2] == n - 1, 2, 0)
        )
        self.layers = [np.flatnonzero(self.which == i) for i in range(3)]
        self.bottom = np.flatnonzero(self.xyz[:, 2] == 0)
        self.top = np.flatnonzero(self.xyz[:, 2] == self.xyz[:, 2].max())
        self.pins = np.array(
            [
                3 * self.bottom[0],
                3 * self.bottom[0] + 1,
                3 * self.bottom[np.argmax(self.xyz[self.bottom, 0])] + 1,
            ]
        )
        self.fixed = np.r_[3 * self.bottom + 2, 3 * self.top + 2, self.pins]

    def profile(self, case):
        x, y = (self.xyz[self.top, :2] / (self.n * PITCH)).T
        if case == "uniform":
            shape = np.ones_like(x)
        elif case == "eccentric":
            shape = 0.6 + 0.9 * np.exp(-((x - 0.72) ** 2 + (y - 0.38) ** 2) / 0.065)
        else:
            raise ValueError(case)
        return -self.n * PITCH * 0.001 * shape


def full_matrix(g, c):
    return assemble(g.size, [(g.ids, c.k)])


def train(c):
    """Use only interior face traces of 2^3 full-order training solutions."""
    g = Geometry(2, c)
    k = full_matrix(g, c)
    nodes = np.r_[g.bottom, g.top]
    fixed = dofs(nodes)
    free = np.setdiff1d(np.arange(g.size), fixed)
    lu = Factor(k[free][:, free])
    x, y = (g.xyz[g.top, :2] / PITCH - 1).T
    snapshots = []
    interior = g.pos[:, [0, 1, 2]] == 0
    # Independent normal/tangential drives, including shear, bending and twist.
    for profile in (np.ones_like(x), x, y, x * y, x * x, y * y):
        for axis in range(3):
            u = np.zeros(g.size)
            u[3 * g.top + axis] = 1e-5 * profile
            u[free] = lu(-(k @ u)[free])
            faces = u[g.ids[:, c.faces[1::2]]]
            snapshots.append(faces[interior])
    data = np.vstack(snapshots).T
    xy = np.array(list(product(np.linspace(-1.0, 1.0, c.face_width), repeat=2)))
    x, y = xy.T
    rigid = np.zeros((len(xy), 3, 6))
    rigid[:, :, :3] = np.eye(3)
    rigid[:, 0, 3] = -y
    rigid[:, 1, 3] = x
    rigid[:, 2, 4:] = xy
    Q = np.linalg.qr(rigid.reshape(c.face_size, 6))[0]
    W = null_space(Q.T)
    U, s, _ = np.linalg.svd(W.T @ data, full_matrices=False)
    return np.column_stack((Q, W @ U)), s


class System:
    def __init__(self, g, c, ops=None):
        self.g = g
        self.parts = []
        if ops is None:
            mat = full_matrix(g, c)
            self.fixed = g.fixed
        else:
            rank = ops[0][0].shape[0] // 6
            dims = np.where(np.isin(g.centers[:, 2], [0, 2 * g.n]), c.face_size, rank)
            start = np.cumsum(dims) - dims
            # Bottom and top faces retain all nodal degrees of freedom.
            plate_map = np.full(g.size, -1, dtype=np.int32)
            for layer, idx in enumerate(g.layers):
                if not len(idx):
                    continue
                k, lift = ops[layer]
                port = g.ports[idx]
                ids = np.hstack(
                    [
                        start[port[:, j], None] + np.arange(dims[port[0, j]])
                        for j in range(6)
                    ]
                ).astype(np.int32)
                self.parts.append((idx, ids, k, lift))
                if layer:
                    j = layer + 3
                    plate_map[g.ids[idx][:, c.faces[j]]] = start[
                        port[:, j], None
                    ] + np.arange(c.face_size)
            self.fixed = plate_map[g.fixed]
            assert (self.fixed >= 0).all()
            mat = assemble(int(dims.sum()), [(ids, k) for _, ids, k, _ in self.parts])
        self.size = mat.shape[0]
        self.free = np.setdiff1d(np.arange(self.size), self.fixed)
        self.coupling = mat[self.free][:, self.fixed]
        k = mat[self.free][:, self.free]
        del mat
        self.lu = Factor(k)

    def solve(self, case):
        g = self.g
        a = np.zeros(self.size)
        a[self.fixed[len(g.bottom) : -3]] = g.profile(case)
        a[self.free] = self.lu(-(self.coupling @ a[self.fixed]))
        if not self.parts:
            return a
        u = np.empty(g.size)
        for idx, ids, _, lift in self.parts:
            u[g.ids[idx]] = a[ids] @ lift.T
        return u


def metrics(g, c, ref, u):
    delta = (u - ref)[g.ids]
    local = u[g.ids]

    def force(x):
        f = np.bincount(g.ids.ravel(), (x @ c.k).ravel(), minlength=g.size)
        return -f[g.top * 3 + 2].sum()

    f = force(local)
    f0 = force(ref[g.ids])
    energy = np.sum((local @ c.k) * local)
    energy0 = np.sum((ref[g.ids] @ c.k) * ref[g.ids])
    return dict(
        displacement=float(np.linalg.norm(u - ref) / np.linalg.norm(ref)),
        energy_norm=float(np.sqrt(max(0, np.sum((delta @ c.k) * delta) / energy0))),
        force_N=float(f),
        reaction=float(abs(f / f0 - 1)),
        strain_energy_J=float(energy / 2),
    )
