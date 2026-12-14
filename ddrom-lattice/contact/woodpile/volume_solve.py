"""Flat-platen test with vector volume modes, empirical quadrature and condensation."""

import hashlib
import heapq
import json

import numpy as np
from scipy import sparse

from finite import GRID, mesh

from simulate import ipc, PITCH
from volume_pod import ROOT
from volume_projection import Projector

from woodpile_fast import FastSpecimen


def buckle_steps(x, T, six_stop=0.5, lift6_stop=None):
    """Prolong unusually large pre-contact motion from the 6-pitch coupon."""
    path = ROOT / ("lift6" if lift6_stop is not None else "coupon6")
    if lift6_stop is not None:
        six_stop = lift6_stop
    source = mesh(6)[0]
    index = {tuple(p): i for i, p in enumerate(np.round(source, 10))}
    local = x.copy()
    local[:, :2] -= PITCH
    # Anchor at the free edges and reflect the extra pitch at the center.
    signs = np.ones_like(local)
    signs[:, :2] = np.where(local[:, :2] < 0, -x[:, :2] / PITCH, 1.0)
    local[:, :2] = np.abs(local[:, :2])
    ids = [index[tuple(p)] for p in np.round(local, 10)]
    if (ROOT / "motion.npz").exists():
        with np.load(ROOT / "motion.npz") as file:
            return {
                tuple(pair): T @ (T.T @ (file[f"jump{i}"][ids] * signs).ravel())
                for i, pair in enumerate(file["levels"])
            }
    history = json.loads((path / "history.json").read_text())["states"]
    movements = {}
    for j, (a, b) in enumerate(zip(history, history[1:])):
        if a["parallel_stencils_in_quarter"] or b["strain"] > six_stop:
            break
        delta = np.load(path / f"u{j + 1:03d}.npy") - np.load(path / f"u{j:03d}.npy")
        if abs(delta[:, :2]).max() > 0.25 * PITCH:
            movements[(a["strain"], b["strain"])] = T @ (
                T.T @ (delta[ids] * signs).ravel()
            )
    return movements


class VolumeModel(FastSpecimen):
    def __init__(self, n, T, blocks, mask, strict=False, condense=True):
        FastSpecimen.__init__(
            self,
            n,
            T,
            None,
            condense=False,
            mixed=True,
            deferred=True,
            metis=True,
            densification=True,
        )
        # A reduced rolling contact can need additional multiplier sweeps.
        # Keep the same stopping tolerance as the full-order platen solve.
        self.max_platen_iterations = 160 if GRID != "original" and n == 8 else 24
        self.blocks = blocks
        self.center = self.candidates = self.diagonal_slots = self.previous_factor = (
            None
        )
        self.after_contact = not strict
        self.inexact = False
        self.margin = 0.0015
        self.halo = False
        self.profile.update(
            saved_searches=0,
            certified_steps=0,
            recycled_solves=0,
            inexact_solves=0,
            strict_solves=0,
        )
        self.rule = self.full_weights * mask
        self.rule *= (self.full_weights.sum(1) / self.rule.sum(1))[:, None]
        u = np.zeros(self.body.nd)
        K = self.body.eval(u)[2]
        self.body.w = self.rule
        Ksub = self.body.eval(u)[2]
        assert np.array_equal(K.indices, Ksub.indices)
        correction = K.data - Ksub.data
        self.correction = (K - Ksub).tocsr()
        del K, Ksub
        self.projector = Projector(self.body, blocks, correction, packed_only=True)
        self.predictors = {}
        self.padding = 3.0
        self.profile.update(streamed_tangents=0, streamed_forces=0)

    def collisions(self, surface):
        if self.contact_cache is not None and np.array_equal(
            self.contact_cache[0], surface
        ):
            return self.contact_cache[1]
        # Each primitive lies within the padded box of its vertices. The two
        # extra half-barrier widths cover any pair entering the activation gap.
        if self.center is None or np.max(abs(surface - self.center)) > self.margin:
            self.center = surface.copy()
            self.candidates = ipc.Candidates()
            self.candidates.build(
                self.cm, surface, self.margin + 0.5 * self.dhat + 1e-12
            )
        else:
            self.profile["saved_searches"] += 1
        col = ipc.NormalCollisions()
        col.build(self.candidates, self.cm, surface, self.dhat)
        self.contact_cache = surface, col
        return col

    def safe_step(self, y, delta, contacts):
        # Each point on each triangle moves by at most the largest vertex
        # motion. A pair can therefore close by at most twice that distance.
        motion2 = np.einsum("ij,ij->i", delta, delta).max()
        if 5 * motion2 < self.dhat**2:
            if not len(contacts) or 5 * motion2 < contacts.compute_minimum_distance(
                self.cm, y
            ):
                self.profile["certified_steps"] += 1
                return 1.0
        if self.after_contact and self.inexact and self.center is not None:
            # Trajectories are straight during the step. If both endpoints
            # lie inside the expansion of the original bounding boxes, every
            # potential intersection is covered by this candidate list.
            end = y + delta
            bound = self.margin + 0.5 * self.dhat
            if (
                np.max(abs(end - self.center)) < bound
                and np.max(abs(y - self.center)) < bound
            ):
                self.profile["local_ccd"] = self.profile.get("local_ccd", 0) + 1
                return self.candidates.compute_collision_free_stepsize(self.cm, y, end)
        return super().safe_step(y, delta, contacts)

    def predict(self, u, prev, rows, strain, depth):
        if getattr(self, "row_modes", None):
            from refined_predict import row_predict

            guess = row_predict(self, u, prev, rows, strain, depth)
            if guess is not None:
                return guess
        if self.after_contact:
            self.inexact = bool(rows and rows[-1]["parallel_stencils_in_quarter"])
            if self.inexact:
                self.profile.setdefault("inexact_after", rows[-1]["strain"])
        ordinary = super().predict(u, prev, rows, strain, depth)
        # Scaling the vertical coordinate alone need not preserve a coupled
        # vector space. Retract to the trial space and check the actual sweep.
        if len(rows) > 1 and self.densification:
            projected = self.T @ (self.T.T @ ordinary)
            if np.linalg.norm(projected - ordinary) > 1e-10:
                y = (self.x + u.reshape(-1, 3))[self.nodes]
                end = (self.x + projected.reshape(-1, 3))[self.nodes]
                bound = ipc.compute_collision_free_stepsize(self.cm, y, end)
                ordinary = u + min(1.0, 0.95 * bound) * (projected - u)
                if not np.isfinite(self.energy(ordinary, depth)):
                    ordinary = u
        key = (rows[-1]["strain"], strain) if rows else None
        if key not in self.predictors:
            return ordinary
        du = self.predictors[key]
        y = (self.x + u.reshape(-1, 3))[self.nodes]
        bound = ipc.compute_collision_free_stepsize(
            self.cm, y, y + du.reshape(-1, 3)[self.nodes]
        )
        alpha = min(1.0, 0.95 * bound)
        self.profile["coupon_predictor_fraction"] = alpha
        while alpha > 0.01:
            guess = u + alpha * du
            if (
                np.isfinite(self.energy(guess, depth))
                and self.bounds(self.x + guess.reshape(-1, 3))[0].min() > 0
            ):
                self.profile["coupon_predictor_fraction"] = alpha
                return guess
            alpha *= 0.5
        self.profile["coupon_predictor_fraction"] = 0.0
        return ordinary

    def reserve_contacts(self, blocks_only=False):
        radius = self.padding * self.dhat
        col = ipc.NormalCollisions()
        col.build(self.cm, self.current_surface, radius)
        if not len(col):
            return None
        H = (
            ipc.BarrierPotential(radius, 1.0)
            .hessian(col, self.cm, self.current_surface, ipc.PSDProjectionMethod.NONE)
            .tocsr()
        )
        H.data[:] = 1.0
        labels = np.full(self.body.nd, -1, np.int32)
        for i, b in enumerate(self.blocks):
            labels[b.dofs] = i
        contact = labels[self.dofs]
        rows = np.flatnonzero(contact >= 0)
        G = sparse.csr_matrix(
            (np.ones(len(rows)), (rows, contact[rows])),
            shape=(len(contact), len(self.blocks)),
        )
        adjacency = (G.T @ (H @ G)).tocsr()
        if blocks_only:
            return adjacency
        groups = np.repeat(
            np.arange(len(self.blocks)), [b.vectors.shape[1] for b in self.blocks]
        )
        return adjacency[groups][:, groups]

    def interior_order(self, upper):
        # Every block free of other component-interior couplings has a local
        # Schur update. A new cross-component contact can move it into the trace.
        blocks = self.blocks
        sizes = [b.vectors.shape[1] for b in blocks]
        m = len(blocks)
        n = sum(b.piece.owner >= 0 for b in blocks)
        group = np.repeat(np.arange(m, dtype=np.int32), sizes)
        adjacency = [set() for _ in blocks]
        for i, b in enumerate(blocks):
            lo = upper.indptr[b.offset]
            hi = upper.indptr[b.offset + sizes[i]]
            for j in np.unique(group[upper.indices[lo:hi]]).tolist():
                if j == i:
                    continue
                adjacency[i].add(j)
                adjacency[j].add(i)
        return self.block_order(adjacency, sizes, n)

    def block_order(self, adjacency, sizes, n):
        blocks = self.blocks
        m = len(blocks)
        interior = [i for i in range(n) if all(j >= n for j in adjacency[i])]
        sequence = []

        def eliminate(i):
            remaining = adjacency[i]
            for j in remaining:
                adjacency[j].discard(i)
                adjacency[j].update(remaining)
                adjacency[j].discard(j)
            adjacency[i] = None
            sequence.append(i)
            return remaining

        for i in interior:
            eliminate(i)

        # Block minimum weighted degree on the Schur trace.
        def degree(i):
            return sum(sizes[j] for j in adjacency[i])

        queue = [(degree(i), i) for i in range(m) if adjacency[i] is not None]
        heapq.heapify(queue)
        while queue:
            d, i = heapq.heappop(queue)
            if adjacency[i] is None or degree(i) != d:
                continue
            for j in eliminate(i):
                heapq.heappush(queue, (degree(j), j))
        assert len(sequence) == m
        self.profile["interior_blocks"] = len(interior)
        self.profile["eliminated_coordinates"] = sum(sizes[i] for i in interior)
        self.profile.setdefault("local_eliminations", []).append(
            self.profile["eliminated_coordinates"]
        )
        order = np.concatenate(
            [np.arange(sizes[i]) + blocks[i].offset for i in sequence]
        )
        return np.argsort(order).astype(np.int32)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
