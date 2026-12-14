"""Compression with coupon-trained material cubature and local Schur elimination."""

import ctypes as ct


import numpy as np
from scipy import sparse
from finite import Specimen

from simulate import ipc
from solid import LAM, MU

from woodpile_schur import InterfaceSolver


class FastSpecimen(Specimen):
    def __init__(
        self,
        n,
        T,
        rule=None,
        *,
        condense=False,
        refresh=8,
        exact_forces=False,
        mixed=False,
        deferred=False,
        metis=False,
        densification=False,
    ):
        super().__init__(n)
        if condense or rule is not None:
            raise ValueError("Use DirectModel for sampled volume blocks")
        self.T = self.tangent_trial = T
        self.refresh = refresh
        self.exact_forces = exact_forces
        self.mixed, self.deferred, self.metis = mixed, deferred, metis
        self.densification = densification
        self.contact_cache = None
        self.full_weights = self.rule = self.body.w
        self.correction = self.projector = self.partition = None
        self.fused = False
        self.trace_trial = T
        self.contact_trial = (
            sparse.eye(self.x.size, format="csr")[self.dofs][:, self.free]
            if T is None
            else T[self.dofs]
        )
        self.profile.update(
            factorizations=0,
            material_updates=0,
            contact_tangents=0,
            condensations=0,
            eliminated_coordinates=0,
            interior_blocks=0,
        )
        self.interface = self.anchor = None
        self.age = 0
        self.schur = {}
        self.previous_residual = np.inf

    def project(self, vector):
        if getattr(self, "modal_forces", False):
            return vector
        return vector[self.free] if self.T is None else self.T.T @ vector

    def material(self, u, tangent, raw_stiffness=False):
        self.body.w = (
            self.full_weights if self.exact_forces and not tangent else self.rule
        )
        W, f, K, J, _ = self.body.eval(u, tangent)
        if (
            self.correction is not None
            and (tangent or not self.exact_forces)
            and np.isfinite(W)
        ):
            if tangent and not raw_stiffness:
                K += self.correction
            if self.exact_forces:
                self.body.w = self.full_weights
                W, f, _, J, _ = self.body.eval(u, False)
            else:
                linear = self.correction @ u
                W += 0.5 * (u @ linear)
                f += linear
        return W, f, K, J

    def predict(self, u, prev, rows, strain, depth):
        ordinary = super().predict(u, prev, rows, strain, depth)
        if not self.densification or len(rows) < 3:
            return ordinary
        # Keep the original continuation through first contact and snap-through.
        # After an observed load drop in established self-contact, compare
        # the secant with a gap-preserving affine compression and a CCD-limited
        # extrapolation from that configuration. All candidates lie in the trial
        # space; the smallest current potential selects the initial iterate.
        dropped = any(
            a["parallel_stencils_in_quarter"]
            and b["parallel_stencils_in_quarter"]
            and b["load_N"] < 0.97 * a["load_N"]
            for a, b in zip(rows, rows[1:])
        )
        if not dropped:
            return ordinary
        y = self.x + u.reshape(-1, 3)
        affine = u.copy()
        affine[2::3] -= (
            (strain - rows[-1]["strain"]) / (1 - rows[-1]["strain"]) * y[:, 2]
        )
        ds = (strain - rows[-1]["strain"]) / (rows[-1]["strain"] - rows[-2]["strain"])
        delta = u + min(1.5, ds) * (u - prev) - affine
        initial = (self.x + affine.reshape(-1, 3))[self.nodes]
        bound = ipc.compute_collision_free_stepsize(
            self.cm, initial, initial + delta.reshape(-1, 3)[self.nodes]
        )
        corrected = affine + min(1.0, 0.95 * bound) * delta
        return min((ordinary, affine, corrected), key=lambda v: self.energy(v, depth))

    def collisions(self, surface):
        if self.deferred and self.contact_cache is not None:
            old, col = self.contact_cache
            if np.array_equal(surface, old):
                return col
        col = ipc.NormalCollisions()
        col.build(self.cm, surface, self.dhat)
        if self.deferred:
            self.contact_cache = surface, col
        return col

    def energy(self, u, depth):
        extra = 0.0
        if getattr(self, "guard_enabled", False):
            from corner_guard import evaluate

            extra = evaluate(self, u, depth, False)[0]
            if not np.isfinite(extra):
                return np.inf
        body = self.body
        quadrature = self.full_weights if self.exact_forces else self.rule
        local = np.empty(len(self.e))
        min_j = ct.c_double()
        W = body.fn(
            len(self.e),
            body.e.ctypes.data,
            body.G.ctypes.data,
            quadrature.ctypes.data,
            u.ctypes.data,
            MU,
            LAM,
            None,
            None,
            local.ctypes.data,
            ct.byref(min_j),
        )
        if not np.isfinite(W):
            return np.inf
        if self.correction is not None and not self.exact_forces:
            W += 0.5 * (u @ (self.correction @ u))
        y = (self.x + u.reshape(-1, 3))[self.nodes]
        violation = np.stack((y[:, 2] - (self.height - depth), -y[:, 2]))
        force = np.maximum(self.dual + self.ktool * violation, 0.0)
        W += np.sum((force - self.dual) * (force + self.dual)) / (2 * self.ktool)
        col = self.collisions(y)
        return W + extra + (self.B(col, self.cm, y) if len(col) else 0.0)

    def evaluate(self, u, depth, tangent, *, q=None):
        # All surface contact terms are current. Reuse only the material tangent.
        # The anchored tangent is an inexact Newton matrix, while the force and
        # convergence criterion use the current material state.
        refresh = tangent and (
            self.anchor is None
            or self.age >= self.refresh
            or np.max(np.abs(u - self.anchor)) > 0.008
        )
        if getattr(self, "modal_forces", False):
            W, f, K, J = self.material(u, refresh, q=q)
        else:
            W, f, K, J = self.material(
                u, refresh, raw_stiffness=self.projector is not None
            )
        if not np.isfinite(W):
            return np.inf, None, None, None
        if getattr(self, "guard_enabled", False):
            from corner_guard import evaluate

            barrier, guard_force, self.guard_tangent = evaluate(self, u, depth)
            if not np.isfinite(barrier):
                raise ValueError("Inverted Q1 corner in trial state")
            if guard_force is not None:
                W += barrier
                f += (
                    self.T.T @ guard_force
                    if getattr(self, "modal_forces", False)
                    else guard_force
                )
        if refresh:
            if getattr(self, "modal_forces", False):
                self.bulk = K
            elif self.projector is not None:
                self.bulk = self.projector.apply(K.data)
            elif self.T is None:
                self.bulk = K[self.free][:, self.free].tocsr()
            else:
                self.bulk = (self.tangent_trial.T @ (K @ self.tangent_trial)).tocsr()
            self.anchor = u.copy()
            self.age = 0
            self.schur.clear()
            self.profile["material_updates"] += 1
        y = (self.x + u.reshape(-1, 3))[self.nodes]
        E, r, H, tool, pen, ground = self.wall(y, depth, tangent)
        col = self.collisions(y)
        if len(col):
            E += self.B(col, self.cm, y)
            r += self.B.gradient(col, self.cm, y)
        if getattr(self, "modal_forces", False):
            f += self.contact_trial.T @ r
        else:
            f[self.dofs] += r
        if tangent:
            self.current_surface = y
            residual = np.linalg.norm(self.project(f)) / max(1.0, tool.sum())
            if len(col) and (not self.deferred or residual >= 2e-7):
                H += self.B.hessian(
                    col,
                    self.cm,
                    y,
                    ipc.PSDProjectionMethod.NONE
                    if residual < 0.002
                    else ipc.PSDProjectionMethod.CLAMP,
                )
            self.age += 1
            if not refresh and residual > 0.85 * self.previous_residual:
                self.age = self.refresh
            self.previous_residual = residual
            self.profile["contact_tangents"] += 1
        return W + E, f, H, (J, tool, pen, ground, None, col)

    def solve_interface(self, S, contact, rhs, backsolve):
        factor = self.interface.factor(S, contact)
        return factor.solve(rhs) if backsolve is None else backsolve(rhs, factor)

    def shifted_bulk(self, shift):
        return self.bulk + sparse.eye(self.bulk.shape[0], format="csr") * shift

    def direction(self, H, trial, r, damping):
        C = self.contact_trial
        contact = (C.T @ (H @ C)).tocsr()
        if getattr(self, "guard_tangent", None) is not None:
            if trial is not None or self.partition is not None:
                raise ValueError("Use full coordinates or direct 3D POD with the guard")
            contact += self.guard_tangent[self.free][:, self.free]
        rhs = -r
        shift = damping
        while shift <= 2e4:
            try:
                if shift not in self.schur:
                    A = self.bulk if shift == 0 else self.shifted_bulk(shift)
                    S, backsolve = A, None
                    if len(self.schur) >= 3:
                        self.schur.clear()
                    self.schur[shift] = S, backsolve
                S, backsolve = self.schur[shift]
                if self.interface is None:
                    self.interface = InterfaceSolver(
                        S, self.mixed, deferred=self.deferred, metis=self.metis
                    )
                step = self.solve_interface(S, contact, rhs, backsolve)
                self.profile["symbolic_analyses"] = self.interface.analyses
                p = step
                slope = r @ p
                if np.isfinite(slope) and slope < 0:
                    self.profile["factorizations"] += 1
                    if self.deferred:
                        self.profile["corrected_graph_solves"] = (
                            self.interface.corrected
                        )
                        self.profile["rebuilt_after_correction"] = (
                            self.interface.rebuilt_after_correction
                        )
                    return p, shift, slope
            except (np.linalg.LinAlgError, RuntimeError):
                pass
            shift = 0.1 if shift == 0 else 4 * shift
        raise RuntimeError("No positive definite descent direction")
