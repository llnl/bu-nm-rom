"""Finite, free-edge woodpile. Lengths in mm, forces in N."""

import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from parallel_woodpile import configure_body
from symmetric import solve as symmetric_solve, native
from simulate import Woodpile, Solid, geometry, FACES, HALF_HEIGHT, PITCH, HERE, ipc

# Configure once per process. Component and template caches are mesh-specific.
BASE = HERE / "runs"
GRIDS = {
    "original": (1, 2, 4),
    "width2": (2, 2, 4),
    "span2": (1, 4, 4),
    "depth2": (1, 2, 8),
    "uniform2": (2, 4, 8),
}
GRID = os.environ.get("WOODPILE_GRID", "uniform2")
if GRID not in GRIDS:
    raise ValueError(f"Unknown WOODPILE_GRID. Choose from {list(GRIDS)}")
case_name = os.environ.get("WOODPILE_CASE", GRID)
if not case_name or Path(case_name).name != case_name or case_name == "..":
    raise ValueError("WOODPILE_CASE must be one directory name")
OUT = BASE / case_name
STRAINS = np.linspace(0, 0.5, 21)


def mesh(n, grid=GRID):
    """Assemble a quarter of a centered square or rectangular finite specimen."""
    nx, ny = n if isinstance(n, tuple) else (n, n)
    if min(nx, ny) < 1:
        raise ValueError("The number of pitches must be positive")
    width, span, depth = GRIDS[grid]
    x, e, _, _, _ = geometry(1, width_cells=width, span_cells=span, depth_cells=depth)
    tile = []
    flips = []
    for i in range(nx):
        for j in range(ny):
            sign = np.array([(-1) ** i, (-1) ** j, 1])
            tile.append(x * sign + (PITCH / 2) * np.array([i + i % 2, j + j % 2, 0]))
            flips.append(sign)
    coords = np.concatenate(tile)
    _, first, mapping = np.unique(
        coords.round(12), axis=0, return_index=True, return_inverse=True
    )
    ids = mapping.reshape(nx * ny, len(x))
    E = np.array(ids[:, e])
    neg = np.prod(flips, axis=1) < 0
    E[neg] = E[neg][:, :, [4, 5, 6, 7, 0, 1, 2, 3]]
    return coords[first], E.reshape(-1, 8).astype(np.int32), ids, np.array(flips)


class Specimen(Woodpile):
    def __init__(self, n):
        # Only the two middle symmetry planes constrain motion. The outer sides are free.
        self.n = n
        self.x, self.e, self.ids, self.flips = mesh(n)
        self.body = Solid(self.x, self.e)
        configure_body(self.body)
        faces = self.e[:, FACES].reshape(-1, 4)
        _, idx, count = np.unique(
            np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
        )
        assert count.max() == 2
        q = faces[idx[count == 1]]
        q = q[~np.any(np.all(abs(self.x[q, :2]) < 1e-10, axis=1), axis=1)]
        self.nodes, t = np.unique(q, return_inverse=True)
        t = t.reshape(-1, 4)
        self.tri = np.asfortranarray(
            np.vstack([t[:, [0, 1, 2]], t[:, [0, 2, 3]]]), dtype=np.int32
        )
        self.edges = np.asfortranarray(
            np.unique(
                np.sort(self.tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1),
                axis=0,
            ),
            dtype=np.int32,
        )
        self.cm = ipc.CollisionMesh(self.x[self.nodes], self.edges, self.tri)
        self.dofs = (3 * self.nodes[:, None] + np.arange(3)).ravel()
        self.free = np.setdiff1d(
            np.arange(self.x.size),
            np.r_[
                3 * np.where(abs(self.x[:, 0]) < 1e-10)[0],
                3 * np.where(abs(self.x[:, 1]) < 1e-10)[0] + 1,
            ],
        )
        self.height = 12 * HALF_HEIGHT
        self.dual = np.zeros((2, len(self.nodes)))
        self.dhat = 0.0015
        self.B = ipc.BarrierPotential(self.dhat, 30 / self.dhat**3)
        self.ktool = 4e4
        self.grad = Woodpile(1).grad
        self.ref_bounds = self.bounds(self.x)
        assert self.ref_bounds[0].min() > 0
        layers = np.floor(self.x[self.e, 2].mean(axis=1) / (2 * HALF_HEIGHT)).astype(
            int
        )
        mask = np.zeros(len(self.x), int)
        for k in range(6):
            mask[np.unique(self.e[layers == k])] |= 1 << k
        self.tag = mask[self.nodes]
        self.profile = dict(
            tangent=0.0, projection_and_factorization=0.0, ccd_and_search=0.0
        )
        self.steps = 0
        native()

    def evaluate(self, u, d, tangent):
        W, f, K, J, _ = self.body.eval(u, tangent)
        if not np.isfinite(W):
            return np.inf, None, None, None
        y = (self.x + u.reshape(-1, 3))[self.nodes]
        E, r, H, tool, pen, ground = self.wall(y, d, tangent)
        col = ipc.NormalCollisions()
        col.build(self.cm, y, self.dhat)
        if len(col):
            E += self.B(col, self.cm, y)
            r += self.B.gradient(col, self.cm, y)
            if tangent:
                g = f.copy()
                g[self.dofs] += r
                projected = g[self.free] if self.trial is None else self.trial.T @ g
                near = np.linalg.norm(projected) < 0.002 * max(1.0, tool.sum())
                method = (
                    ipc.PSDProjectionMethod.NONE
                    if near
                    else ipc.PSDProjectionMethod.CLAMP
                )
                H += self.B.hessian(col, self.cm, y, method)
        if tangent:
            h = H.tocoo()
            K += sparse.coo_matrix(
                (h.data, (self.dofs[h.row], self.dofs[h.col])), shape=K.shape
            ).tocsr()
        f[self.dofs] += r
        return W + E, f, K, (J, tool, pen, ground, None, col)

    def predict(self, u, prev, rows, strain, d):
        start = u
        if len(rows) >= 2:
            ratio = (strain - rows[-1]["strain"]) / (
                rows[-1]["strain"] - rows[-2]["strain"]
            )
            du = (u - prev) * min(1.5, ratio)
            y = (self.x + u.reshape(-1, 3))[self.nodes]
            bound = ipc.compute_collision_free_stepsize(
                self.cm, y, y + du.reshape(-1, 3)[self.nodes]
            )
            guess = u + min(1.0, 0.95 * bound) * du
            if self.energy(guess, d) < self.energy(u, d):
                start = guess
        return start

    def energy(self, u, depth):
        return self.evaluate(u, depth, False)[0]

    def direction(self, K, trial, r, damping):
        A = (
            K[self.free][:, self.free] if trial is None else trial.T @ (K @ trial)
        ).tocsc()
        shift = damping
        while shift <= 2e4:
            mat = A if shift == 0 else A + shift * sparse.eye(len(r), format="csc")
            p = symmetric_solve(mat, -r, positive=True)
            if p is not None:
                slope = r @ p
                if np.isfinite(slope) and slope < 0:
                    break
            shift = 0.1 if shift == 0 else 4 * shift
        else:
            raise RuntimeError("No positive definite descent direction")
        return p, shift, slope

    def safe_step(self, y, delta, contacts):
        return ipc.compute_collision_free_stepsize(self.cm, y, y + delta)

    def solve(self, u, depth, trial=None, *, predictor=None, tolerance=2e-7):
        u = u.copy()
        modal = getattr(self, "modal_forces", False)
        if predictor is not None and not modal:
            raise ValueError("The rolling predictor needs reduced forces")
        if modal:
            q = trial.T @ u
            u = trial @ q
        damping = 0.0
        # A single snap-through can require more than 350 contact iterations
        # on refined grids, including the six-pitch training specimen.
        long_snap = (GRID != "original" and self.n == 8) or (
            getattr(self, "long_snap", False)
        )
        max_newton = getattr(self, "max_newton", 1600 if long_snap else 350)
        for it in range(max_newton):
            self.steps += 1
            timer = perf_counter()
            if modal:
                E, f, K, info = self.evaluate(u, depth, True, q=q)
            else:
                E, f, K, info = self.evaluate(u, depth, True)
            self.profile["tangent"] += perf_counter() - timer
            r = f if modal else (f[self.free] if trial is None else trial.T @ f)
            if predictor is not None:
                # Temporary linear potential for a feasible initial guess only.
                # No multiplier updates and no equilibrium acceptance here.
                bias, target = predictor
                if bias @ q <= target or it >= 100:
                    return u
                r = r + bias
            residual = np.linalg.norm(r) / max(1, info[1].sum())
            if it and it % 100 == 0 and GRID != "original":
                print(
                    "iteration",
                    it,
                    "strain",
                    depth / self.height,
                    "energy",
                    E,
                    "residual",
                    residual,
                    flush=True,
                )
            if residual < tolerance:
                if predictor is not None:
                    return u
                return u, info, it, residual, f
            timer = perf_counter()
            p, shift, slope = self.direction(K, trial, r, damping)
            if trial is None:
                du = np.zeros_like(u)
                du[self.free] = p
            else:
                du = trial @ p
            self.profile["projection_and_factorization"] += perf_counter() - timer
            timer = perf_counter()
            y = (self.x + u.reshape(-1, 3))[self.nodes]
            alpha = min(1.0, self.safe_step(y, du.reshape(-1, 3)[self.nodes], info[-1]))
            if predictor is not None:
                alpha = min(alpha, 0.015 / np.max(np.abs(du)))
            work = bias @ p if predictor is not None else 0.0
            for _ in range(40):
                v = u + alpha * du
                if self.energy(
                    v, depth
                ) + alpha * work <= E + 1e-4 * alpha * slope + 1e-12 * max(1, E):
                    u = v
                    if modal:
                        q += alpha * p
                    break
                alpha *= 0.5
            else:
                raise RuntimeError("Backtracking failed")
            self.profile["ccd_and_search"] += perf_counter() - timer
            if alpha > 0.6:
                damping = shift * 0.25 if shift > 0.05 else 0.0
            elif alpha < 0.04:
                damping = max(0.1, shift * 2)
            else:
                damping = shift
        raise RuntimeError(f"Newton limit at {depth}, residual {residual:g}")


def parallel_contact(m, u, col, *, records=None):
    """Count load-bearing contact stencils strictly between distinct parallel plies."""
    y = (m.x + u.reshape(-1, 3))[m.nodes]
    count = 0
    minimum = None
    pairs = set()
    for key in ("vv_collisions", "ev_collisions", "ee_collisions", "fv_collisions"):
        for st in getattr(col, key):
            ids = np.asarray(st.vertex_ids(m.edges, m.tri))[: st.num_vertices()]
            # Most contacts near fused joints cannot connect nonadjacent layers.
            heights = m.x[m.nodes[ids], 2]
            if np.ptp(heights) < 2 * HALF_HEIGHT - 1e-8:
                continue
            c = np.asarray(st.compute_coefficients(y, m.edges, m.tri)).ravel()
            a = c > 1e-8
            b = c < -1e-8
            la = int(np.bitwise_and.reduce(m.tag[ids[a]]))
            lb = int(np.bitwise_and.reduce(m.tag[ids[b]]))
            if (
                la.bit_count() != 1
                or lb.bit_count() != 1
                or abs(la.bit_length() - lb.bit_length()) != 2
            ):
                continue
            delta = c @ y[ids]
            gap = np.linalg.norm(delta)
            g = m.B.gradient(st, y[ids].ravel()).reshape(-1, 3)
            force = -g[c > 0].sum(axis=0) @ delta / gap
            if force > 1e-5:
                count += 1
                minimum = gap if minimum is None else min(gap, minimum)
                pair = tuple(sorted((la.bit_length(), lb.bit_length())))
                pairs.add(pair)
                if records is not None:
                    # The two sides of the closest-point stencil have signed
                    # barycentric weights. Plot the midpoint of their gap.
                    midpoint = 0.5 * (np.abs(c) @ y[ids])
                    records.append((*pair, *midpoint, gap, force))
    return count, minimum, sorted(pairs)


def advance(
    n,
    dest,
    trial=None,
    strains=STRAINS,
    resume=False,
    model_factory=Specimen,
    enrichment=None,
    corrector=None,
    restart_cost_s=0.0,
):
    t0 = perf_counter()
    m = model_factory(n)
    m.trial = trial
    setup = perf_counter() - t0
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    u = np.zeros(m.x.size)
    total = 0.0
    steps = 0
    pending = list(strains[::-1])
    prev = None
    if resume:
        old = json.loads((dest / "history.json").read_text())
        if (
            old.get("grid", "original") != GRID
            or old["pitches"] != (list(n) if isinstance(n, tuple) else n)
            or old["coordinates"] != (len(m.free) if trial is None else trial.shape[1])
        ):
            raise ValueError("Restart mesh or trial space differs from the saved path")
        setup = old["model_setup_s"]
        m.profile.update(old.get("phase_totals_s", {}))
        rows = old["states"]
        i = len(rows) - 1
        u = np.load(dest / f"u{i:03d}.npy").ravel()
        prev = np.load(dest / f"u{i - 1:03d}.npy").ravel() if i else None
        depth = rows[-1]["travel_mm"]
        # A prescribed change of basis is online work even if it happens at
        # a checkpoint. The already accepted prefix keeps its original times.
        total = rows[-1]["online_s"] + restart_cost_s
        pending = [s for s in pending if s > rows[-1]["strain"] + 1e-10]
        if (dest / f"dual{i:03d}.npy").is_file():
            m.dual = np.load(dest / f"dual{i:03d}.npy")
        elif (dest / "dual.npy").is_file():
            m.dual = np.load(dest / "dual.npy")
        elif trial is not None:
            raise ValueError("Reduced restart needs the platen multipliers")
        else:
            y = (m.x + u.reshape(-1, 3))[m.nodes]
            _, f, _, _ = m.evaluate(u, depth, False)
            _, wall, _, _, _, _ = m.wall(y, depth, False)
            g = f.reshape(-1, 3)[m.nodes, 2] - wall.reshape(-1, 3)[:, 2]
            m.dual[0] = np.where(
                y[:, 2] > m.height - depth - 2.1e-8, np.maximum(0.0, -g), 0.0
            )
            m.dual[1] = np.where(y[:, 2] < 2.1e-8, np.maximum(0.0, g), 0.0)
    while pending:
        strain = float(pending.pop())
        if enrichment is not None and enrichment[0](rows):
            # A nested trial space includes both predictor states. Transfer
            # the platen multipliers and charge the rebuild to this load path.
            tic = perf_counter()
            previous = m
            m, trial = enrichment[1](n)
            m.trial = trial
            for state in (u, prev):
                if state is not None:
                    np.testing.assert_allclose(
                        trial @ (trial.T @ state), state, atol=1e-10, rtol=0
                    )
            m.dual = previous.dual.copy()
            m.steps = previous.steps
            for key in (
                "tangent",
                "projection_and_factorization",
                "ccd_and_search",
                "factorizations",
                "material_updates",
                "contact_tangents",
                "certified_steps",
                "saved_searches",
                "interior_orderings",
            ):
                m.profile[key] = previous.profile.get(key, 0)
            for key in (
                "streamed_forces",
                "streamed_tangents",
                "inexact_solves",
                "recycled_solves",
                "strict_solves",
                "local_ccd",
                "inexact_after",
                "direct",
                "row_predictions",
                "coupon_predictor_fraction",
                "prefix_online_s",
            ):
                if key in previous.profile:
                    m.profile[key] = previous.profile[key]
            m.profile["enriched_after"] = rows[-1]["strain"]
            m.profile["initial_coordinates"] = previous.trial.shape[1]
            del previous
            total += perf_counter() - tic
            enrichment = None
        d = m.height * strain
        saved = m.dual.copy()
        tic = perf_counter()
        start = m.predict(u, prev, rows, strain, d)
        try:
            if corrector is None:
                u1, info, res, f, tol, _ = m.equilibrium(start, d, trial)
            else:
                # Keep the last accepted space live until the enriched equilibrium
                # has also passed the same geometric checks as the predictor.
                candidate, guess = corrector(m, start, strain, d)
                active = candidate if candidate is not None else m
                u1, info, res, f, tol, _ = active.equilibrium(guess, d, active.T)
                del active
            elapsed = perf_counter() - tic
            y = m.x + u1.reshape(-1, 3)
            J = float((m.bounds(y)[0] / m.ref_bounds[1]).min())
            if (
                J <= 0
                or ipc.has_intersections(m.cm, y[m.nodes])
                or y[:, :2].min() < -1e-9
            ):
                raise ValueError(f"Invalid configuration, minimum J bound {J:g}")
        except (ValueError, RuntimeError) as exc:
            total += perf_counter() - tic
            m.dual = saved
            if not rows or strain - rows[-1]["strain"] < 0.0008:
                raise
            print("cut", strain, str(exc), flush=True)
            pending.extend([strain, (rows[-1]["strain"] + strain) / 2])
            continue
        total += elapsed
        if corrector is not None and candidate is not None:
            corrector.accept(candidate, len(rows))
            m, trial = candidate, candidate.T
        prev, u = u, u1
        count, gap, pairs = parallel_contact(m, u, info[-1])
        load = float(info[1].sum())
        ground = float(info[3])
        assert abs(load - ground) / max(1, load) < 5e-5 and tol < 2.1e-8
        rows.append(
            dict(
                strain=strain,
                travel_mm=d,
                load_N=4 * load,
                pressure_MPa=4
                * load
                / ((n[0] * n[1] if isinstance(n, tuple) else n * n) * PITCH**2),
                support_N=4 * ground,
                parallel_stencils_in_quarter=count,
                minimum_parallel_gap_mm=gap,
                pairs=pairs,
                min_J_bound=J,
                residual=res,
                plane_error_mm=tol,
                online_s=total,
                newton_evaluations=m.steps - steps,
            )
        )
        if hasattr(m, "max_newton"):
            rows[-1]["max_newton"] = m.max_newton
        steps = m.steps
        np.save(dest / f"u{len(rows) - 1:03d}.npy", u.reshape(-1, 3))
        np.save(dest / "dual.npy", m.dual)
        np.save(dest / f"dual{len(rows) - 1:03d}.npy", m.dual)
        report = dict(
            grid=GRID,
            pitches=n,
            quarter_elements=len(m.e),
            quarter_free_dofs=len(m.free),
            coordinates=len(m.free) if trial is None else trial.shape[1],
            model_setup_s=setup,
            phase_totals_s=m.profile,
            states=rows,
        )
        pending_manifest = dest / "history.tmp"
        pending_manifest.write_text(json.dumps(report, indent=2) + "\n")
        pending_manifest.replace(dest / "history.json")
        print(
            n,
            round(strain, 4),
            round(4 * load, 4),
            count,
            round(J, 4),
            round(total, 2),
            steps,
            flush=True,
        )

        yield strain
