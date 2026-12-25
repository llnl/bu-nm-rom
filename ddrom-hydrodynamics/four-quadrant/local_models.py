"""Train reusable 2D trial spaces on padded local Euler problems."""

import numpy as np
from euler2d import GAMMA, centers, conserved, pool, solve
from numba import njit
from scipy.linalg import qr

GROUP = 4  # Fine cells along each side of a conserved subcell
SIDE = 4  # Subcells along each side of a training tile
WIDTH = GROUP * SIDE


def local_cases(count, seed, length, *, targeted=False):
    """Independent randomized oblique fronts and two-front interactions on 4 x 4 tiles."""
    rng = np.random.default_rng(seed)
    n = 4 * WIDTH
    x, y = centers(n)
    for case in range(count):
        angle = rng.uniform(-np.pi, np.pi)
        if targeted:
            # Stratify front normals so grid-aligned and nearly aligned shocks are represented.
            anchor = rng.integers(4) * np.pi / 2
            if case % 6 < 2:
                angle = anchor
            elif case % 6 < 4:
                angle = anchor + rng.uniform(-0.12, 0.12)
        separation = rng.uniform(0.32, 0.68) * np.pi
        if targeted and case % 4 == 1:
            separation = np.pi / 2
        angles = [angle, angle + separation]
        cx, cy = rng.uniform(0.34, 0.66, 2)
        rho, pressure = rng.uniform(0.9, 1.65), rng.uniform(0.85, 1.7)
        w = np.broadcast_to(
            [rho, *rng.uniform(-0.24, 0.24, 2), pressure], (n, n, 4)
        ).copy()
        for a in angles[: 1 + case % 2]:
            normal = np.array([np.cos(a), np.sin(a)])
            low = (x - cx) * normal[0] + (y - cy) * normal[1] < 0
            ratio = rng.uniform(2.0, 7.0)
            b = (GAMMA - 1) / (GAMMA + 1)
            density_ratio = (ratio + b) / (1 + b * ratio)
            old = w[low]
            low_rho, low_p = old[:, 0] / density_ratio, old[:, 3] / ratio
            jump = np.sqrt((old[:, 3] - low_p) * (1 / low_rho - 1 / old[:, 0]))
            w[low, 0], w[low, 3] = low_rho, low_p
            w[low, 1:3] += jump[:, None] * normal
        q = conserved(w)
        # Fix the number of cell crossings, with a case-specific multidimensional CFL.
        c = np.sqrt(GAMMA * w[..., 3] / w[..., 0])
        speed = (abs(w[..., 1]) + abs(w[..., 2]) + 2 * c).max()
        steps = 96 if targeted else 48
        end = steps * 0.55 * length / (n * speed)
        fields, _ = solve(q, None, 1, steps, 13, end, length)
        yield fields, end


def extract_tiles(q):
    """Tile-major, row-major cells within each tile, fields last."""
    ny, nx, _ = q.shape
    tiles = q.reshape(ny // WIDTH, WIDTH, nx // WIDTH, WIDTH, 4)
    return tiles.transpose(0, 2, 1, 3, 4).reshape(-1, WIDTH * WIDTH, 4)


def tile_blocks(tiles):
    """Return [tile, subcell_y, subcell_x, field, fine cell]."""
    return (
        tiles.reshape(-1, SIDE, GROUP, SIDE, GROUP, 4)
        .transpose(0, 1, 3, 5, 2, 4)
        .reshape(-1, SIDE, SIDE, 4, GROUP**2)
    )


def training_halos(q):
    """One layer of adjacent subcell means is available in the padded small solve."""
    z = pool(q, GROUP)
    return [
        z[i - 1 : i + SIDE + 1, j - 1 : j + SIDE + 1]
        for i in (SIDE, 2 * SIDE)
        for j in (SIDE, 2 * SIDE)
    ]


def features(p):
    """Subcell stencil features including neighboring tiles at an assembly interface."""
    means = p[:, 1:-1, 1:-1]
    ny, nx = means.shape[1:3]
    diff = np.stack(
        [
            p[:, dy : dy + ny, dx : dx + nx] - means
            for dy in range(3)
            for dx in range(3)
            if (dy, dx) != (1, 1)
        ],
        axis=-1,
    )
    scale = np.max(np.abs(diff), axis=-1, keepdims=True)
    return diff / np.maximum(scale, 1e-12), scale


def fit_pod(tiles):
    # Pool spatial snapshots of all four fields with equal aggregate fluctuation energy.
    centered = tiles - tiles.mean(axis=1, keepdims=True)
    centered /= np.sqrt(np.mean(centered**2, axis=(0, 1), keepdims=True))
    rows = centered.transpose(0, 2, 1).reshape(-1, WIDTH * WIDTH)
    cov = rows.T @ rows
    transpose = np.arange(WIDTH**2).reshape(WIDTH, WIDTH).T.ravel()
    # The Euler equations are invariant to exchanging the two coordinate axes.
    eig, modes = np.linalg.eigh(0.5 * (cov + cov[transpose][:, transpose]))
    spectrum = eig[::-1].clip(min=0)
    candidates = modes[:, ::-1][:, : 2 * SIDE**2]
    measured = (
        candidates.reshape(SIDE, GROUP, SIDE, GROUP, -1)
        .mean(axis=(1, 3))
        .reshape(SIDE**2, -1)
    )
    # Select energetic modes whose subcell means are also linearly independent.
    # The highest-energy modes alone can be almost invisible to the averaging encoder.
    _, _, order = qr(
        measured * np.sqrt(spectrum[: measured.shape[1]]),
        pivoting=True,
        mode="economic",
    )
    chosen = order[: SIDE**2 - 1]
    basis = np.column_stack((np.ones(WIDTH**2) / WIDTH, candidates[:, chosen]))
    mean_modes = (
        basis.reshape(SIDE, GROUP, SIDE, GROUP, -1)
        .mean(axis=(1, 3))
        .reshape(SIDE**2, -1)
    )
    # The 16 measured subcell means specify the 16 coefficients of the POD trial state.
    decoder = np.linalg.solve(mean_modes.T, basis.T).T
    return (
        decoder,
        spectrum[chosen].sum() / spectrum.sum(),
        np.linalg.cond(mean_modes),
        chosen,
    )


@njit(cache=True)
def rational_activation(pre, coeff):
    """Channelwise (a*s + c*s² + d*s³)/(1 + b*s²), with stored positive b."""
    h = np.empty_like(pre)
    for i in range(pre.shape[0]):
        for j in range(pre.shape[1]):
            s = pre[i, j]
            a, c, d, b = coeff[:, j]
            h[i, j] = s * (a + s * (c + d * s)) / (1 + b * s * s)
    return h


@njit(cache=True)
def limit_blocks(q, z):
    """Bound conservative components by adjacent means and preserve positive pressure."""
    m = z.shape[0]
    # An exactly constant element should retain its trace even when the adjacent
    # tile differs (for example at t=0 with a quadrant jump on a tile boundary).
    flat = np.ones((m // SIDE, m // SIDE), dtype=np.bool_)
    for i in range(m):
        for j in range(m):
            for k in range(4):
                if z[i, j, k] != z[i - i % SIDE, j - j % SIDE, k]:
                    flat[i // SIDE, j // SIDE] = False
    for i in range(m):
        for j in range(m):
            avg = z[i, j]
            if flat[i // SIDE, j // SIDE]:
                for ii in range(GROUP):
                    for jj in range(GROUP):
                        for k in range(4):
                            q[i * GROUP + ii, j * GROUP + jj, k] = avg[k]
                continue
            for k in range(4):
                lo = hi = avg[k]
                for iy in range(max(i - 1, 0), min(i + 2, m)):
                    for ix in range(max(j - 1, 0), min(j + 2, m)):
                        lo = min(lo, z[iy, ix, k])
                        hi = max(hi, z[iy, ix, k])
                block = q[i * GROUP : (i + 1) * GROUP, j * GROUP : (j + 1) * GROUP, k]
                dmin, dmax = block.min() - avg[k], block.max() - avg[k]
                theta = 1.0
                if dmin < -1e-13:
                    theta = min(theta, (lo - avg[k]) / dmin)
                if dmax > 1e-13:
                    theta = min(theta, (hi - avg[k]) / dmax)
                if theta < 1.0:
                    for ii in range(GROUP):
                        for jj in range(GROUP):
                            block[ii, jj] = avg[k] + theta * (block[ii, jj] - avg[k])
            # The primitive pressure is concave on admissible conserved states. A single
            # contraction toward the mean enforces the neighboring mean-pressure floor.
            min_p = np.inf
            for iy in range(max(i - 1, 0), min(i + 2, m)):
                for ix in range(max(j - 1, 0), min(j + 2, m)):
                    r, mx, my, e = z[iy, ix]
                    min_p = min(
                        min_p, (GAMMA - 1) * (e - 0.5 * (mx * mx + my * my) / r)
                    )
            if min_p <= 0:
                raise ValueError("Inadmissible subcell mean")
            energy_floor = 0.95 * min_p / (GAMMA - 1)
            theta = 1.0
            for ii in range(GROUP):
                for jj in range(GROUP):
                    r, mx, my, e = q[i * GROUP + ii, j * GROUP + jj]
                    if 2 * r * (e - energy_floor) < mx * mx + my * my:
                        lo, hi = 0.0, theta
                        for _ in range(36):
                            mid = 0.5 * (lo + hi)
                            rr = avg[0] + mid * (r - avg[0])
                            xx = avg[1] + mid * (mx - avg[1])
                            yy = avg[2] + mid * (my - avg[2])
                            ee = avg[3] + mid * (e - avg[3])
                            if 2 * rr * (ee - energy_floor) >= xx * xx + yy * yy:
                                lo = mid
                            else:
                                hi = mid
                        theta = lo
            if theta < 1.0:
                for ii in range(GROUP):
                    for jj in range(GROUP):
                        for k in range(4):
                            idx, jdx = i * GROUP + ii, j * GROUP + jj
                            q[idx, jdx, k] = avg[k] + theta * (q[idx, jdx, k] - avg[k])
    return q


class TileDecoder:
    def __init__(self, kind, weights):
        self.kind = kind
        if kind == "pod":
            self.pod = weights["pod"]
        elif kind in ("tanh", "rational"):
            self.w, self.bias, self.out = (
                weights[kind + "_" + k] for k in ("w", "bias", "out")
            )
            if kind == "rational":
                self.coeff = weights["rational_coeff"]
        else:
            raise ValueError(f"Unknown decoder {kind}")

    def __call__(self, z):
        m = z.shape[0]
        a = m // SIDE
        if self.kind == "pod":
            means = (
                z.reshape(a, SIDE, a, SIDE, 4)
                .transpose(0, 2, 1, 3, 4)
                .reshape(-1, SIDE**2, 4)
            )
            tiles = self.pod @ means
            q = (
                tiles.reshape(a, a, WIDTH, WIDTH, 4)
                .transpose(0, 2, 1, 3, 4)
                .reshape(m * GROUP, m * GROUP, 4)
            )
        else:
            halo = np.pad(z, ((1, 1), (1, 1), (0, 0)), mode="edge")
            x, scale = features(halo[None])
            pre = x.reshape(-1, 8) @ self.w + self.bias
            hidden = (
                rational_activation(pre, self.coeff)
                if self.kind == "rational"
                else np.tanh(pre)
            )
            delta = (hidden @ self.out).reshape(m, m, 4, GROUP**2)
            blocks = z[..., None] + scale[0] * delta
            q = (
                blocks.reshape(m, m, 4, GROUP, GROUP)
                .transpose(0, 3, 1, 4, 2)
                .reshape(m * GROUP, m * GROUP, 4)
            )
        return limit_blocks(q, z)
