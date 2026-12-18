"""Anchored POD graph decoder and coupled nonlinear VL2 least-squares projection."""
import json

import numpy as np
from scipy.special import expit
from scipy.sparse.linalg import LinearOperator, cg

from ot_patches import PatchDecoder, PatchProjection


class Graph:
    """Online form of the fixed-POD graph, verified against Torch at export."""

    def __init__(self, scale, layers, meta):
        self.scale = scale
        self.layers = layers
        self.meta = meta
        self.activation = meta.get("activation", "silu")
        if self.activation not in {"silu", "tanh", "sigmoid"}:
            raise ValueError("Unsupported graph activation")
        self.rank = len(scale)
        if np.any(scale <= 0) or not np.all(np.isfinite(scale)):
            raise ValueError("Expected positive train RMS values")
        self.offset = self._net(np.zeros((1, self.rank)), False)[0]

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(f["meta"].item())
            layers = [(f[f"w{i}"], f[f"b{i}"]) for i in range(meta.get("depth", 2)+1)]
            return cls(f["scale"], layers, meta)

    def _net(self, z, jacobian):
        a = z / self.scale
        slopes = []
        for w, b in self.layers[:-1]:
            u = a @ w.T + b
            if self.activation == "tanh":
                a = np.tanh(u)
                if jacobian:
                    slopes.append(1-a*a)
            elif self.activation == "sigmoid":
                a = expit(u)
                if jacobian:
                    slopes.append(a*(1-a))
            else:
                s = expit(u)
                a = u*s
                if jacobian:
                    slopes.append(s + a*(1-s))
        w, b = self.layers[-1]
        deriv = None
        if jacobian:
            deriv = w
            for (weight, _), slope in zip(reversed(self.layers[:-1]), reversed(slopes)):
                deriv = (deriv * slope[:, None, :]) @ weight
            deriv /= self.scale
        return a @ w.T + b, deriv

    def lift(self, z, jacobian=False):
        """Return [z, g(z/s)-g(0)] and optionally the correction derivative."""
        extra, deriv = self._net(z, jacobian)
        lifted = np.concatenate((z, extra-self.offset), axis=1)
        return (lifted, deriv) if jacobian else lifted


class GraphProjection:
    """Gauss–Newton for the full VL2 defect in physical DD coordinates.

    V includes both the leading POD and the orthogonal correction modes.
    For F(z) = [z, g(z/s)-g(0)] and target b the objective is
    0.5 ||V F(z) - b||². Only G=V.T V and V.T b enter the iterations.
    """

    def __init__(self, model, initial, basis, graph, *, tol=1e-4, maxiter=10):
        if graph.rank + len(graph.layers[-1][1]) != basis.rank:
            raise ValueError("POD and graph dimensions disagree")
        self.graph = graph
        self.rom = PatchDecoder(model, initial, basis)
        self.linear = PatchProjection(PatchDecoder(model, initial, basis.truncate(graph.rank)))
        self.tol, self.maxiter = tol, maxiter
        self.diag = self.rom.local.T @ self.rom.local
        self.cross = []
        for axis, rows, edge in self.rom.edges:
            self.diag += edge.T @ edge
            self.cross.append((axis, self.rom.local[rows].T @ edge))
        self.steps = self.iterations = self.cg_iterations = 0
        self.max_rel_gradient = 0.

    def gram(self, y):
        result = y @ self.diag
        for axis, block in self.cross:
            result += self.rom._shift(y @ block.T, -1, axis)
            result += self.rom._shift(y @ block, 1, axis)
        return result

    def tangent(self, jac, v):
        v = v.reshape(-1, self.graph.rank)
        return np.concatenate((v, (jac @ v[..., None])[..., 0]), axis=1)

    def transpose(self, jac, v):
        r = self.graph.rank
        return (v[:, :r] + (v[:, None, r:] @ jac)[:, 0, :]).ravel()

    def _count(self, _):
        self.cg_iterations += 1

    def decode(self, z):
        y = self.graph.lift(z.reshape(-1, self.graph.rank))
        return self.rom.decode_global(y.ravel()).reshape(self.rom.fom.shape)

    def project(self, state, previous):
        """Warm start at the previous step. Backtrack on the exact objective change."""
        delta = self.rom.fom._state(state).ravel() - self.rom.reference
        b = self.rom.adjoint(delta).reshape(-1, self.rom.pod.rank)
        z = previous.reshape(-1, self.graph.rank)
        n = self.linear.rom.size
        precond = LinearOperator((n, n), matvec=self.linear.solve_gram, dtype=float)
        for i in range(self.maxiter+1):
            y, jac = self.graph.lift(z, jacobian=True)
            reduced = self.gram(y) - b
            gradient = self.transpose(jac, reduced)
            norm = np.linalg.norm(gradient)
            if i == 0:
                initial_norm = max(norm, 1e-12)
            if norm <= self.tol*initial_norm + 1e-12:
                self.steps += 1
                self.iterations += i
                self.max_rel_gradient = max(self.max_rel_gradient, float(norm/initial_norm))
                return self.rom.decode_global(y.ravel()).reshape(state.shape), z.ravel()
            if i == self.maxiter:
                break

            def normal(v):
                return self.transpose(jac, self.gram(self.tangent(jac, v)))

            system = LinearOperator((n, n), matvec=normal, dtype=float)
            dz, status = cg(system, -gradient, M=precond, rtol=1e-5, maxiter=80,
                            callback=self._count)
            if status:
                raise RuntimeError(f"Graph normal solve failed with status {status}")
            for alpha in (1., .5, .25, .125, .0625, .03125, .015625):
                trial = z + alpha*dz.reshape(z.shape)
                diff = self.graph.lift(trial) - y
                change = np.sum(diff * (reduced + .5*self.gram(diff)))
                if change <= 1e-4*alpha*(gradient @ dz):
                    z = trial
                    break
            else:
                raise RuntimeError("Graph line search failed")
        raise RuntimeError(f"Graph Gauss–Newton failed, relative gradient {norm/initial_norm:g}")
