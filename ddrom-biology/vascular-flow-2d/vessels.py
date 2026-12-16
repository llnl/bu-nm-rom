"""Nonconforming linear velocity and cell pressure on triangular vessel meshes."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu


@dataclass
class Mesh:
    xy: np.ndarray
    tri: np.ndarray
    mid: np.ndarray
    edges: np.ndarray
    inner: np.ndarray
    ports: list
    normals: np.ndarray
    width: float

    @property
    def trace(self):
        return np.concatenate(self.ports)

    @property
    def active(self):
        return np.r_[self.trace, self.inner]


def mesh(kind, n, width=1.0, bend=0.42, shear=0.0):
    """Map a structured grid to a tube, a curved segment or a T-junction."""
    fork = kind == "fork"
    nx, ny = {"tube": (3 * n, n), "bend": (2 * n, n), "fork": (2 * n, 3 * n)}[kind]
    y, x = np.mgrid[: ny + 1, : nx + 1]
    index = np.arange(x.size).reshape(x.shape)
    a = index[:-1, :-1].ravel()
    if fork:
        a = a[
            ((x[:-1, :-1] >= n) | ((y[:-1, :-1] >= n) & (y[:-1, :-1] < 2 * n))).ravel()
        ]
    b, c, d = a + 1, a + nx + 2, a + nx + 1
    tri = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    pairs = np.sort(tri[:, [[1, 2], [2, 0], [0, 1]]], axis=-1)
    edge, inv, count = np.unique(
        pairs.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True
    )
    xy = np.column_stack([x.ravel(), y.ravel()]) / n
    mid = xy[edge].mean(axis=1)
    ports = [np.flatnonzero(np.isclose(mid[:, 0], 0))]
    if fork:
        ports.extend([np.flatnonzero(np.isclose(mid[:, 1], v)) for v in [3, 0]])
        normals = np.array([[-1.0, 0], [0, 1], [0, -1]])
        xy -= [1.5, 1.5]
        xy[:, 0] += shear * np.maximum(abs(xy[:, 1]) - 0.5, 0)
        xy *= width
    else:
        ports.append(np.flatnonzero(np.isclose(mid[:, 0], nx / n)))
        normals = np.array([[-1.0, 0], [1, 0]])
        xy[:, 1] = (xy[:, 1] - 0.5) * width
        if kind == "bend":
            xy[:, 1] += bend * np.sin(xy[:, 0] * np.pi / 2) ** 2
    return Mesh(
        xy,
        tri,
        xy[edge].mean(axis=1),
        inv.reshape(-1, 3),
        np.flatnonzero(count == 2),
        ports,
        normals,
        width,
    )


def dofs(ids):
    return (2 * np.asarray(ids)[:, None] + [0, 1]).ravel()


class Element:
    """Crouzeix–Raviart velocity basis 1 - 2 lambda_i, with diagonal mass."""

    def __init__(self, grid, dt, nu):
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("Time step must be finite and positive")
        self.dt = dt
        self.grid = grid
        xyz = grid.xy[grid.tri]
        u, v = (xyz[:, 1:] - xyz[:, :1]).transpose(1, 0, 2)
        area = (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
        assert area.min() > 0
        self.area = area
        sides = xyz[:, [2, 0, 1]] - xyz[:, [1, 2, 0]]
        grad = sides[:, :, [1, 0]] * [1, -1] / area[:, None, None]
        self.grad = grad
        edges = grid.edges
        ne = len(grid.mid)
        self.indices = dofs(edges.ravel())
        self.mass = np.repeat(
            np.bincount(
                edges.ravel(), weights=np.repeat(area / (3 * dt), 3), minlength=ne
            ),
            2,
        )
        K = (nu * area[:, None, None]) * (grad @ grad.transpose(0, 2, 1))
        row = np.repeat(edges, 3, axis=1).ravel()
        col = np.tile(edges, (1, 3)).ravel()
        scalar = sp.coo_matrix((K.ravel(), (row, col)), shape=(ne, ne)).tocsr()
        self.A = sp.kron(scalar, sp.eye(2), format="csr") + sp.diags(self.mass)
        self.D = sp.csr_matrix(
            (
                (area[:, None, None] * grad).ravel(),
                (np.arange(len(area)).repeat(6), dofs(edges.ravel())),
            ),
            shape=(len(area), 2 * ne),
        )
        self.free = dofs(grid.active)
        self.nt = 2 * len(grid.trace)
        self.load = np.zeros((2 * ne, len(grid.ports)))
        for j, port in enumerate(grid.ports):
            self.load[dofs(port), j] = np.tile(
                -grid.normals[j] * grid.width / len(port), len(port)
            )

    def convection(self, u):
        """Integrate (u dot grad)u against each edge function by midpoint quadrature."""
        val = u.reshape(-1, 2)[self.grid.edges]
        grad = self.grad.transpose(0, 2, 1) @ val
        force = (self.area[:, None, None] / 3) * (val @ grad)
        return np.bincount(self.indices, weights=force.ravel(), minlength=len(u))

    def isolated(self, drives):
        ids = self.free
        D = self.D[:, ids]
        solve = splu(
            sp.bmat([[self.A[ids][:, ids], -D.T], [D, None]], format="csc")
        ).solve
        u = np.zeros(len(self.mass))
        rhs = np.zeros(len(ids) + D.shape[0])
        for pressure in drives:
            rhs[: len(ids)] = (
                self.mass * u - self.convection(u) + self.load @ pressure
            )[ids]
            u[ids] = solve(rhs)[: len(ids)]
            yield u.copy()


def network():
    """(component, local origin, quarter turns) in a three-fork tree."""
    tiles = [("tube", (-4.5, 0), 0), ("fork", (0, 0), 0)]
    for s in [1, -1]:
        tiles.extend(
            [
                ("bend", (0, 1.5 * s), s),
                ("fork", (0, 5 * s), s),
                ("tube", (-1.5, 5 * s), 2),
                ("tube", (1.5, 5 * s), 0),
            ]
        )
    return tiles


def rotation(turns):
    return np.linalg.matrix_power(np.array([[0.0, -1.0], [1.0, 0.0]]), turns)


def port_map(elements, tiles):
    """Identify coincident edge midpoints. Each local vector is rotated to its own axes."""
    registry = {}
    maps = []
    openings = {}
    for j, (kind, start, turns) in enumerate(tiles):
        e = elements[kind]
        R = rotation(turns)
        points = e.grid.mid[e.grid.trace] @ R.T + start
        ids = np.array(
            [registry.setdefault(tuple(np.round(x, 10)), len(registry)) for x in points]
        )
        maps.append((ids, R))
        for k, port in enumerate(e.grid.ports):
            key = tuple(sorted(ids[k * len(port) : (k + 1) * len(port)]))
            openings.setdefault(key, []).append((j, k))
    assert all(len(v) <= 2 for v in openings.values())
    return maps, len(registry), [v[0] for v in openings.values() if len(v) == 1]


def assembly_maps(elements, tiles, interiors):
    maps, count, openings = port_map(elements, tiles)
    total = 2 * count + sum(interiors[k] for k, _, _ in tiles)
    offset = 2 * count
    blocks = []
    for (kind, _, _), (ids, R) in zip(tiles, maps):
        k = interiors[kind]
        T = sp.kron(sp.eye(len(ids)), R.T, format="csr")
        L = sp.block_diag([T, sp.eye(k)], format="csr")
        ids = np.r_[dofs(ids), np.arange(offset, offset + k)]
        offset += k
        blocks.append(
            L
            @ sp.csr_matrix(
                (np.ones(len(ids)), (np.arange(len(ids)), ids)), shape=(len(ids), total)
            )
        )
    return blocks, openings


def forcing(times):
    """Inlet and four outlet pressures. Smooth start and two harmonics."""
    t = np.asarray(times)
    pulse = (
        1.85
        + 0.85 * np.sin(2 * np.pi * t / 1.6)
        + 0.28 * np.sin(4 * np.pi * t / 1.6 - 0.9)
    )
    return (1 - np.exp(-4 * t[:, None])) * np.column_stack(
        [pulse, np.tile([0.03, 0.31, 0.16, 0.02], (len(t), 1))]
    )


class Full:
    def __init__(self, elements, tiles):
        self.parts = [elements[k] for k, _, _ in tiles]
        blocks, self.openings = assembly_maps(
            elements, tiles, {k: 2 * len(e.grid.inner) for k, e in elements.items()}
        )
        self.blocks = blocks
        H = sum(T.T @ e.A[e.free][:, e.free] @ T for T, e in zip(blocks, self.parts))
        D = sp.vstack([e.D[:, e.free] @ T for T, e in zip(blocks, self.parts)])
        self.nv = H.shape[0]
        self.size = self.nv + D.shape[0]
        self.solve = splu(sp.bmat([[H, -D.T], [D, None]], format="csc")).solve
        self.load = np.column_stack(
            [
                blocks[i].T @ self.parts[i].load[self.parts[i].free, j]
                for i, j in self.openings
            ]
        )
        self.scatter = sp.vstack(blocks, format="csr")
        self.gather = self.scatter.T.tocsr()
        self.breaks = np.cumsum([len(e.free) for e in self.parts])[:-1]

    def run(self, drives, save=1):
        rhs = np.zeros(self.size)
        fields = [np.zeros(len(e.mass)) for e in self.parts]
        out = []
        for step, pressure in enumerate(drives, 1):
            history = np.concatenate(
                [
                    (e.mass * u - e.convection(u))[e.free]
                    for e, u in zip(self.parts, fields)
                ]
            )
            rhs[: self.nv] = self.gather @ history + self.load @ pressure
            sol = self.solve(rhs)
            for e, u, v in zip(
                self.parts, fields, np.split(self.scatter @ sol[: self.nv], self.breaks)
            ):
                u[e.free] = v
            if step % save == 0:
                out.append((np.concatenate(fields), sol[self.nv :].copy()))
        return tuple(np.stack(x) for x in zip(*out))
