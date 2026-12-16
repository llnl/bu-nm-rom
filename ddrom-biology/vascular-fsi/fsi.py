"""Small-displacement two-way FSI on the reference mesh of the 2D flow example."""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu

__all__ = [
    "Coupled",
    "Full",
    "Local",
    "Material",
    "Wall",
    "dofs",
    "elements",
    "network",
    "pressure",
    "rotation",
    "single",
    "training_data",
]

FLOW = Path(__file__).resolve().parent.parent / "vascular-flow-2d"
sys.path.insert(0, str(FLOW))
try:
    from reduced import Local, training_data
    from vessels import (
        Element,
        Full,
        assembly_maps,
        dofs,
        forcing,
        mesh,
        network,
        rotation,
    )
finally:
    sys.path.pop(0)


@dataclass
class Material:
    stiffness: float = 1.0
    thickness: float = 0.08
    contrast: float = 0.0


class Wall:
    """Continuous scalar P1 wall on each vessel side, supported at port ends."""

    def __init__(self, e):
        grid = e.grid
        self.element = e
        self.ids = np.setdiff1d(np.arange(len(grid.mid)), grid.active)
        # In each CCW triangle the outward normal is the clockwise edge rotation.
        pairs = np.empty((len(grid.mid), 2), int)
        pairs[grid.edges.ravel()] = grid.tri[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2)
        ij = pairs[self.ids]
        self.ends = ij
        x = grid.xy[ij]
        delta = x[:, 1] - x[:, 0]
        h = np.linalg.norm(delta, axis=1)
        self.h = h
        normals = delta[:, [1, 0]] * [1, -1] / h[:, None]
        self.normals = normals
        nn = len(grid.xy)
        counts = np.bincount(ij.ravel(), minlength=nn)
        self.nodes = nodes = np.flatnonzero(counts == 2)
        normal = np.zeros((nn, 2))
        np.add.at(normal, ij.ravel(), normals.repeat(2, axis=0))
        normal[nodes] /= np.linalg.norm(normal[nodes], axis=1)[:, None]
        self.normal = normal[nodes]
        self.xy = grid.xy[nodes]
        self.length = len(nodes)
        # Midpoint interpolation is the exact interface trace for the CR test space.
        row = np.repeat(dofs(self.ids), 2)
        col = np.repeat(ij, 2, axis=0).ravel()
        val = normal[ij].transpose(0, 2, 1).ravel() / 2
        self.W = sp.csr_matrix((val, (row, col)), shape=(len(e.mass), nn))[:, nodes]
        self.port = sp.eye(len(e.mass), format="csr")[:, e.free[: e.nt]]
        self.interior = sp.eye(len(e.mass), format="csr")[:, e.free[e.nt :]]
        self.weights = np.bincount(
            ij.ravel(), weights=np.repeat(h / 2, 2), minlength=nn
        )[nodes]
        self.gradient = sp.csr_matrix(
            (
                (np.array([-1, 1]) / h[:, None]).ravel(),
                (np.arange(len(h)).repeat(2), ij.ravel()),
            ),
            shape=(len(h), nn),
        )[:, nodes]
        self.flux = np.asarray((e.D @ self.W).sum(axis=0)).ravel()

    def operators(self, material):
        # Dimensionless hoop stress = E d/R, pressure = thickness * stress/R.
        E = (
            material.stiffness
            * 280.0
            * (1 + material.contrast * np.exp(-(((self.xy[:, 0] - 1.42) / 0.49) ** 2)))
        )
        thickness = material.thickness
        mass = sp.diags(self.weights * thickness)
        damping = sp.diags(self.weights * 0.65)
        elastic = sp.diags(self.weights * E * thickness / 0.5**2)
        elastic += self.gradient.T @ sp.diags(self.h * thickness * 8.0) @ self.gradient
        return mass, damping, elastic, E / 0.5


def elements(n, dt, nu, kinds=("tube", "bend", "fork")):
    return {kind: Wall(Element(mesh(kind, n), dt, nu)) for kind in kinds}


def single():
    return [("tube", (0.0, 0.0), 0)]


def pressure(t, tiles):
    if len(tiles) == 1:
        x = forcing(t)
        return np.column_stack([x[:, 0] * 0.43, x[:, 1]])
    return forcing(t)


class Coupled:
    """Monolithic backward Euler step. Wall motion enters incompressibility."""

    def __init__(self, walls, tiles, materials, dt, models=None):
        self.dt = dt
        self.tiles = tiles
        self.parts = [walls[k] for k, _, _ in tiles]
        elements = {k: w.element for k, w in walls.items()}
        self.models = None if models is None else [models[k] for k, _, _ in tiles]
        if any(w.element.dt != dt for w in self.parts) or (
            self.models is not None and any(m.fluid.dt != dt for m in self.models)
        ):
            raise ValueError("Coupled time step must match the assembled fluid operators")
        widths = {
            k: w.length + w.interior.shape[1]
            if models is None
            else models[k].fluid.B.shape[1] - w.element.nt
            for k, w in walls.items()
        }
        blocks, self.openings = assembly_maps(elements, tiles, widths)
        self.nv = blocks[0].shape[1]
        self.stress = []
        self.vmaps = []
        self.wmaps = []
        H, K, M, D, loads = [], [], [], [], []
        for j, (w, block, mat) in enumerate(
            zip(self.parts, blocks, materials, strict=True)
        ):
            e = w.element
            mass, damping, elastic, coeff = w.operators(mat)
            self.stress.append(coeff)
            if models is None:
                V = sp.hstack([w.port, w.W, w.interior], format="csr") @ block
                wall = block[e.nt : e.nt + w.length]
                H.append(V.T @ e.A @ V)
                D.append(e.D @ V)
                M.append(V.T @ sp.diags(e.mass) @ V)
                loads.append(V.T @ e.load)
            else:
                part = self.models[j]
                m = part.fluid
                V = block
                W = part.wall
                wall = sp.csr_matrix(W) @ block[e.nt : e.nt + W.shape[1]]
                H.append(V.T @ sp.csr_matrix(m.H) @ V)
                M.append(V.T @ sp.csr_matrix(m.M) @ V)
                D.append(sp.csr_matrix(m.G) @ V)
                loads.append(V.T @ m.L)
            H.append(wall.T @ (mass / dt + damping + dt * elastic) @ wall)
            M.append(wall.T @ (mass / dt) @ wall)
            K.append(wall.T @ elastic @ wall)
            self.vmaps.append(V)
            self.wmaps.append(wall)
        self.M = sum(M).tocsr()
        self.K = sum(K).tocsr()
        self.wall_ids = np.unique(self.K.nonzero()[0])
        self.K = self.K[:, self.wall_ids]
        D = sp.vstack(D)
        A = sp.bmat([[sum(H), -D.T], [D, None]], format="csc")
        self.size = A.shape[0]
        self.solve = splu(A).solve
        self.load = np.column_stack([loads[i][:, j] for i, j in self.openings])
        self.scatter = sp.vstack(self.vmaps, format="csr")
        self.gather = self.scatter.T.tocsr()
        self.wallmap = sp.vstack(self.wmaps, format="csr")[:, self.wall_ids]
        self.breaks = np.cumsum([v.shape[0] for v in self.vmaps])[:-1]

    def run(self, drive, save=1):
        if drive.shape[1] != len(self.openings) or save < 1 or save > len(drive):
            raise ValueError("Check pressure histories and save stride")
        rhs = np.zeros(self.size)
        x = np.zeros(self.nv)
        disp = np.zeros(len(self.wall_ids))
        local = np.split(self.scatter @ x, self.breaks)
        history = []
        for step, load in enumerate(drive, 1):
            if self.models is None:
                conv = [w.element.convection(v) for w, v in zip(self.parts, local)]
                force = np.concatenate(conv)
            else:
                conv = [m.fluid.nonlinear(v) for m, v in zip(self.models, local)]
                force = np.concatenate(
                    [m.fluid.C @ c for m, c in zip(self.models, conv)]
                )
            rhs[: self.nv] = (
                self.M @ x - self.K @ disp - self.gather @ force + self.load @ load
            )
            y = self.solve(rhs)
            x = y[: self.nv]
            disp += self.dt * x[self.wall_ids]
            new = np.split(self.scatter @ x, self.breaks)
            if step % save == 0:
                history.append((new, local, conv, y[self.nv :], disp.copy()))
            local = new
        fields = []
        p = np.stack([h[3] for h in history])
        displacement = (self.wallmap @ np.stack([h[4] for h in history]).T).T
        if self.models is None:
            u = np.stack([np.concatenate(h[0]) for h in history])
        else:
            cell = []
            for j, part in enumerate(self.models):
                m = part.fluid
                v, z, f = (np.stack([row[k][j] for row in history]) for k in range(3))
                fields.append(v @ m.B.T)
                cell.append(
                    v @ m.pressure.T + z @ m.history.T - f @ m.Cp.T + p[:, j, None]
                )
            u = np.hstack(fields)
            p = np.hstack(cell)
        return u, p, displacement
