"""Conforming interface and interior POD for finite-strain lattice compression."""

import ctypes as ct
from functools import lru_cache
from itertools import product
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.linalg import block_diag

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "linear"))
from compression import mesh
from ddfem import Cell, Geometry, E, NU, PITCH, assemble, train
from direct import Factor

OUT = HERE / "results"


@lru_cache(None)
def kernel():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "material.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-std=c99",
                "-fPIC",
                "-shared",
                str(HERE / "material.c"),
                "-lm",
                "-o",
                str(path),
            ],
            check=True,
        )
        fn = ct.CDLL(str(path)).evaluate
    p, d = ct.c_void_p, ct.c_double
    fn.argtypes = [ct.c_int] * 3 + [p, p, d, d, d, p, p, p, p]
    fn.restype = d
    return fn


class Material:
    def __init__(self, cell):
        h = PITCH / cell.resolution
        self.nd = cell.x.size
        self.conn = mesh(1, cell.resolution)[1].astype(np.int32, order="C")
        signs = np.array(list(product((-1, 1), repeat=3)))
        f = 1 + signs[None] * signs[:, None] / np.sqrt(3)
        self.grad = np.ascontiguousarray(
            signs * f[:, :, [1, 2, 0]] * f[:, :, [2, 0, 1]] / (4 * h)
        )
        self.weight = (h / 2) ** 3
        self.fn = kernel()

    def __call__(self, u, du=None):
        u = np.ascontiguousarray(u, dtype=float)
        if u.ndim != 2 or u.shape[1] != self.nd or u.size > np.iinfo(np.int32).max:
            raise ValueError("expected one row of nodal displacements per cell")
        if du is not None:
            du = np.ascontiguousarray(du, dtype=float)
            if du.shape != u.shape:
                raise ValueError("tangent direction shape mismatch")
        force = np.zeros_like(u)
        j = ct.c_double()
        mu = E / (2 * (1 + NU))
        energy = self.fn(
            len(u),
            self.nd,
            len(self.conn),
            self.conn.ctypes.data,
            self.grad.ctypes.data,
            self.weight,
            mu,
            2 * mu * NU / (1 - 2 * NU),
            u.ctypes.data,
            None if du is None else du.ctypes.data,
            force.ctypes.data,
            ct.byref(j),
        )
        return energy, force, j.value


class Model:
    """Use the undeformed stiffness as a reusable inverse preconditioner."""

    def __init__(self, g, cell, basis=None):
        self.g, self.cell = g, cell
        self.material = Material(cell)
        self.parts = []
        if basis is None:
            self.fixed, self.size = g.fixed, g.size
            blocks = [(g.ids, cell.k)]
        else:
            face, bubble = basis
            dims = np.where(
                np.isin(g.centers[:, 2], [0, 2 * g.n]), cell.face_size, face.shape[1]
            )
            start = np.cumsum(dims) - dims
            self.size = int(dims.sum() + len(g.ids) * bubble.shape[1])
            plate = np.full(g.size, -1)
            blocks = []
            for layer, idx in enumerate(g.layers):
                if not len(idx):
                    continue
                ports = g.ports[idx]
                T = block_diag(
                    *[
                        np.eye(cell.face_size) if layer and j == layer + 3 else face
                        for j in range(6)
                    ]
                )
                lift = np.ascontiguousarray(np.column_stack((cell.H @ T, bubble)))
                ids = np.hstack(
                    [
                        start[ports[:, j], None] + np.arange(dims[ports[0, j]])
                        for j in range(6)
                    ]
                    + [
                        dims.sum()
                        + idx[:, None] * bubble.shape[1]
                        + np.arange(bubble.shape[1])
                    ]
                ).astype(np.int32)
                self.parts.append((idx, ids, lift))
                blocks.append((ids, lift.T @ (cell.k @ lift)))
                if layer:
                    j = layer + 3
                    plate[g.ids[idx][:, cell.faces[j]]] = start[
                        ports[:, j], None
                    ] + np.arange(cell.face_size)
            self.fixed = plate[g.fixed]
            assert np.all(self.fixed >= 0)
        self.free = np.setdiff1d(np.arange(self.size), self.fixed)
        self.setup_solver(blocks)

    def setup_solver(self, blocks):
        K = assemble(self.size, blocks)
        self.lu = Factor(K[self.free][:, self.free])
        self.coupling = K[self.free][:, self.fixed]

    def local(self, a):
        if not self.parts:
            return a[self.g.ids]
        u = np.empty(self.g.ids.shape)
        for idx, ids, lift in self.parts:
            u[idx] = a[ids] @ lift.T
        return u

    def project(self, force):
        if not self.parts:
            return np.bincount(self.g.ids.ravel(), force.ravel(), minlength=self.size)
        f = np.zeros(self.size)
        for idx, ids, lift in self.parts:
            f += np.bincount(
                ids.ravel(), (force[idx] @ lift).ravel(), minlength=self.size
            )
        return f

    def evaluate(self, a):
        energy, f, j = self.material(self.local(a))
        return energy, self.project(f), j

    history_size = 10
    retain = 0
    extrapolation = 0

    def solve(self, profile, strains, tol=1e-8):
        """Displacement continuation with preconditioned limited-memory BFGS."""
        g = self.g
        drive = np.zeros(self.size)
        drive[self.fixed[len(g.bottom) : -3]] = -g.n * PITCH * profile
        drive[self.free] = self.lu(-(self.coupling @ drive[self.fixed]))
        a = np.zeros(self.size)
        states, rows = [], []
        previous = 0.0
        history = []
        recent = [a]
        last_increment = None
        for strain in strains:
            delta = strain - previous
            if (
                self.extrapolation
                and last_increment is not None
                and np.isclose(delta, last_increment, rtol=1e-12, atol=0)
            ):
                # Equal-step polynomial extrapolation on converged states only.
                from math import comb

                k = len(recent)
                a = sum(
                    (-1) ** (i + 1) * comb(k, i) * recent[-i] for i in range(1, k + 1)
                )
                a[self.fixed] = strain * drive[self.fixed]
            else:
                recent = [a]
                a = a + delta * drive
                history = []
            previous, last_increment = strain, delta
            history = history[-self.retain :] if self.retain else []
            energy, residual, j = self.evaluate(a)
            if not np.isfinite(energy):
                raise RuntimeError("invalid predictor, decrease load increment")
            calls = 1
            for it in range(151):
                r = residual[self.free]
                load = -residual[self.fixed[len(g.bottom) : -3]].sum()
                rel = np.linalg.norm(r) / max(abs(load), 1.0)
                if rel < tol:
                    break
                q = r.copy()
                coeff = []
                for s, y, rho in reversed(history):
                    alpha = rho * (s @ q)
                    q -= alpha * y
                    coeff.append(alpha)
                p = self.lu(q)
                for (s, y, rho), alpha in zip(history, reversed(coeff)):
                    p += s * (alpha - rho * (y @ p))
                slope = r @ p
                if slope <= 0:
                    raise RuntimeError("non-descent direction")
                for back in range(24):
                    step = -p * 0.5**back
                    trial = a.copy()
                    trial[self.free] += step
                    en, ft, jt = self.evaluate(trial)
                    calls += 1
                    if en <= energy - 1e-4 * 0.5**back * slope + 1e-12 * max(
                        1.0, abs(energy)
                    ):
                        break
                else:
                    raise RuntimeError("line search failed")
                residual = ft
                y = residual[self.free] - r
                sy = step @ y
                if sy > 0:
                    history.append((step, y, 1 / sy))
                    history = history[-self.history_size :]
                a, energy, j = trial, en, jt
            else:
                raise RuntimeError(f"no convergence at {strain}, residual {rel}")
            if self.extrapolation:
                recent = (recent + [a])[-self.extrapolation :]
            u = np.empty(g.size)
            u[g.ids] = self.local(a)
            states.append(u)
            rows.append(
                dict(
                    strain=float(strain),
                    force_N=float(load),
                    energy_J=energy,
                    min_J=j,
                    iterations=it,
                    evaluations=calls,
                    relative_residual=float(rel),
                )
            )
        return np.array(states), rows
