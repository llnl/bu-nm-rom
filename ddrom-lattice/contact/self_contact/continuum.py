"""Conforming neo-Hookean plates and strut pairs. Dimensions in mm."""

from pathlib import Path
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from solid import Solid, arch, block, dofs, OUT
from solve import reduced, full
from fit_contact import PATH, DEST
from accelerated import sampled
from benchmark_contact import STEPS

ROOT = OUT / "continuum"


class Mesh(Solid):
    def __init__(self, nx, ny, nz):
        self.shape = nx, ny, nz
        self.m = 2
        self.height = 13 * nz - 1
        xyz = []
        cells = []
        lut = {}

        def add(x, e):
            ids = []
            for a in x:
                key = tuple(a.round(10))
                if key not in lut:
                    lut[key] = len(xyz)
                    xyz.append(a)
                ids.append(lut[key])
            ids = np.array(ids)
            cells.extend(ids[e])
            return ids

        grid, hexes = block((18, 6, 2))
        self.grid = grid
        self.tiles = []
        for k in range(1, nz):
            for i in range(nx):
                for j in range(ny):
                    self.tiles.append(
                        add(grid / 2 + [9 * i - 4.5, 3 * j - 1, 13 * k - 1], hexes)
                    )
        self.plate = np.arange(len(xyz))
        self.nplate = len(cells)
        x, e, a = arch(2)
        self.ends = np.flatnonzero((a[:, 2] == 0) | (a[:, 2] == 24))
        self.inner = np.setdiff1d(np.arange(len(x)), self.ends)
        self.skin = np.flatnonzero((a[:, 0] == 0) & (a[:, 2] > 0) & (a[:, 2] < 24))
        self.parts = []
        pairs = []
        for k in range(nz):
            for i in range(nx):
                for j in range(ny):
                    pair = []
                    for sign in (-1, 1):
                        ids = add(
                            x * [sign, 1, 1] + [9 * i, 3 * j, 13 * k],
                            e if sign > 0 else e[:, [4, 5, 6, 7, 0, 1, 2, 3]],
                        )
                        self.parts.append((ids, sign))
                        pair.append(ids[self.skin])
                    pairs.extend(np.stack(pair, axis=1))
        super().__init__(np.array(xyz), np.array(cells))
        self.pairs = np.array(pairs)
        self.gap0 = self.x[self.pairs[:, 1], 0] - self.x[self.pairs[:, 0], 0]
        self.C = sp.csr_matrix(
            (
                np.tile([-1.0, 1.0], len(pairs)),
                (np.repeat(np.arange(len(pairs)), 2), 3 * self.pairs.ravel()),
            ),
            shape=(len(pairs), self.nd),
        )
        self.top = np.flatnonzero(self.x[:, 2] == self.height)
        self.bot = np.flatnonzero(self.x[:, 2] == 0)
        self.fixed = dofs(np.r_[self.bot, self.top])
        self.drive = np.zeros(self.nd)
        self.drive[3 * self.top + 2] = -self.height
        self.rollers = np.r_[
            3 * np.flatnonzero(np.isin(self.x[:, 0], [-4.5, 9 * nx - 4.5])),
            3 * np.flatnonzero(np.isin(self.x[:, 1], [-1, 3 * ny - 1])) + 1,
        ]


def trial(g, rom):
    if rom:
        b = sampled(g, np.load(DEST / "rules.npz")["512"])
        T = reduced(b, dict(np.load(PATH / "basis.npz")))
        drive = b.lifted
    else:
        b = g
        T = full(g)
        drive = g.drive
    if rom == "pod":
        assert g.shape[:2] == (1, 1)
        V = np.load(ROOT / "plate.npz")["V"]
        P = sp.block_diag(
            [V] * len(g.tiles) + [sp.eye(45 * len(g.parts))], format="csr"
        )
        T = (T @ P).tocsr()
        T.eliminate_zeros()
        assert T[g.rollers].nnz == 0
        return b, T, drive
    keep = np.ones(T.shape[1], bool)
    keep[T[g.rollers].tocsr().indices] = False
    return b, T[:, keep].tocsr(), drive


def simulate(g, rom, steps=STEPS):
    b, T, drive = trial(g, rom)
    from continuum_tangent import Tangent

    tangent = Tangent(b, T, drive) if rom == "pod" else None
    initial = None
    C = (b.C @ T).tocsr()
    q = np.zeros(T.shape[1])
    active = np.array([], dtype=int)
    prev = None
    for j, t in enumerate(steps):
        if j >= 2:
            ratio = (t - steps[j - 1]) / (steps[j - 1] - steps[j - 2])
            if abs(ratio) <= 2:
                q = q + ratio * (q - prev)
        if j and (j == 1 or abs(ratio) > 2):
            # Affine vertical compression as a starting guess.
            v = np.zeros(g.nd)
            v[2::3] = -g.x[:, 2]
            from scipy.sparse.linalg import lsqr

            if initial is None:
                initial = lsqr(T, v - drive, atol=1e-9, btol=1e-9, iter_lim=100)[0]
            q = q + (t - steps[j - 1]) * initial
        iters = 0
        for outer in range(25):
            D = C[active]
            last = np.inf
            refresh = True
            for it in range(50):
                iters += 1
                u = T @ q + t * drive
                refresh = refresh or it % 10 == 0
                W, f, K, J, _ = b.eval(u, refresh and tangent is None)
                fresh = refresh
                if refresh:
                    A = tangent(q, t) if tangent else (T.T @ (K @ T)).tocsc()
                    if len(active):
                        A = sp.bmat([[A, -D.T], [-D, None]], format="csc")
                    fac = splu(A, permc_spec="MMD_AT_PLUS_A")
                gap = g.gap0 + g.C @ u
                r = T.T @ f
                v = fac.solve(np.concatenate((-r, gap[active])))
                dq = v[: len(q)]
                l = np.zeros(len(gap))
                l[active] = v[len(q) :]
                net = f - g.C.T @ l
                if rom:
                    net = b.reactions.T @ net
                top = -net[3 * g.top + 2].sum()
                rel = np.linalg.norm(r - D.T @ l[active]) / max(1, abs(top))
                if rel < 2e-9 and np.max(abs(gap[active]), initial=0) < 1e-10:
                    break
                refresh = rel > 0.4 * last
                last = rel
                slope = r @ dq
                if not fresh and slope >= 0:
                    refresh = True
                    continue
                violation = np.max(abs(gap[active]), initial=0) > 1e-10
                du = T @ dq
                for k in range(20):
                    alpha = 0.5**k
                    energy = b.eval(u + alpha * du, False)[0]
                    if np.isfinite(energy) and (
                        violation
                        or energy <= W + 1e-4 * alpha * slope + 1e-10 * max(1, W)
                    ):
                        q = q + alpha * dq
                        if k:
                            refresh = True
                        break
                else:
                    raise RuntimeError(("line search", t, it, rel, slope))
            else:
                raise RuntimeError((t, rel, "Newton"))
            lines = gap.reshape(-1, 23)
            hit = np.argmin(lines, axis=1) + 23 * np.arange(len(lines))
            new = np.union1d(np.flatnonzero(l > 1e-8), hit[gap[hit] < -1e-9])
            if np.array_equal(new, active):
                break
            active = new
        else:
            raise RuntimeError(("contact", t))
        if j:
            prev = old
        old = q.copy()
        row = dict(
            strain=float(t),
            reaction=float(top),
            contact=float(l.sum()),
            active=len(active),
            min_gap=float(gap.min()),
            J=J,
            residual=float(rel),
            iters=iters,
            energy=W,
        )
        print(
            rom,
            j,
            t,
            round(top, 5),
            round(l.sum(), 5),
            len(active),
            iters,
            round(J, 5),
            round(abs(u[1::3]).max(), 4),
            flush=True,
        )
        yield u, l, row


def execute(g, rom, out, steps=STEPS):
    import json, time

    ROOT.mkdir(exist_ok=True)
    start = time.perf_counter()
    u, l, rows = zip(*simulate(g, rom, steps))
    elapsed = time.perf_counter() - start
    print(out, elapsed, flush=True)
    np.savez_compressed(ROOT / (out + ".npz"), u=np.array(u), l=np.array(l))
    (ROOT / (out + ".json")).write_text(
        json.dumps(
            dict(
                shape=g.shape,
                nodes=len(g.x),
                bricks=len(g.e),
                seconds=elapsed,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )


def train_plate():
    g = Mesh(1, 1, 3)
    fields = np.load(ROOT / "training.npz")["u"]
    X = np.vstack([fields[:, dofs(tile)] for tile in g.tiles])
    shift = np.zeros(X.shape[1])
    shift[2::3] = 1.0
    shift /= np.linalg.norm(shift)
    X -= (X @ shift)[:, None] * shift
    # Enforce the two reflection symmetries of the aligned loading on the training data.
    U = X.reshape(len(X), 19, 7, 3, 3)
    U[:] = (U + U[:, ::-1] * [-1, 1, 1]) / 2
    U[:] = (U + U[:, :, ::-1] * [1, -1, 1]) / 2
    U = np.concatenate([U, U[:, :, :, ::-1] * [1, 1, -1]])
    X = U.reshape(len(U), -1)
    _, s, V = np.linalg.svd(X, full_matrices=False)
    print(s[:28])
    B = np.column_stack([shift, V[s > s[0] * 1e-8].T])
    mask = np.ones(len(shift), bool)
    mask[g.rollers[g.rollers < len(shift)]] = False
    B[~mask] = 0.0
    V = np.zeros_like(B)
    V[mask] = np.linalg.qr(B[mask])[0]
    print(V.shape)
    np.savez(ROOT / "plate.npz", V=V, s=s)
