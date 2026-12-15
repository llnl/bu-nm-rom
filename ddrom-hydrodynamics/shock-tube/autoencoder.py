"""A conservative average-pooling autoencoder for one-dimensional traveling fronts.

The decoder blends a limited linear profile and a translated sigmoid using a
neural network trained on reconstruction error. Both profiles have the encoded
mean. Restricting the DG residual therefore evolves the latent averages exactly
by flux differences at their boundaries.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from shock_tube import local_runs, physical_flux


def group_edges(width, rank):
    if not 2 <= rank <= width:
        raise ValueError("Use between two and width latent averages per field")
    return np.rint(np.linspace(0, width, rank + 1)).astype(int)


def pool(q, edges):
    """Consecutive fine-cell groups, repeated with the same partition in each tile."""
    width = edges[-1]
    tiles = q.reshape(-1, width, 3)
    return (
        np.add.reduceat(tiles, edges[:-1], axis=1) / np.diff(edges)[None, :, None]
    ).reshape(-1, 3)


def sigmoid_table(size, steepness=10.0, resolution=512):
    """Bin averages of translated unit sigmoids parameterized by their group mean."""
    mean = np.arange(1, resolution) / resolution
    intercept = np.log(-np.expm1(-steepness * mean)) - np.log(
        np.expm1(steepness * (1 - mean))
    )
    s = np.linspace(0, 1, size + 1)
    integral = np.logaddexp(0, intercept[:, None] + steepness * s) / steepness
    values = size * np.diff(integral, axis=1)
    return np.vstack([np.zeros(size), values, np.ones(size)])


def stencil(z):
    pad = np.pad(z, ((2, 2), (0, 0)), mode="edge")
    left2, left, center, right, right2 = [pad[i : i + len(z)] for i in range(5)]
    backward = center - left
    forward = right - center
    active = backward * forward > 0
    span = right - left
    fraction = np.divide(backward, span, out=np.full_like(z, 0.5), where=active)
    slope = np.where(
        active,
        np.sign(span)
        * np.minimum(0.5 * abs(span), 2 * np.minimum(abs(backward), abs(forward))),
        0.0,
    )
    signed_span = np.where(active, span, 0.0)
    return fraction, slope, signed_span, left - left2, right2 - right


def features(fraction, span, outer_left, outer_right, scales):
    denom = abs(span) + 1e-8 * scales
    # Reflection-invariant features, shared by all three conserved fields.
    near = np.minimum(abs(outer_left), abs(outer_right)) / denom
    far = np.maximum(abs(outer_left), abs(outer_right)) / denom
    return np.stack(
        [
            2 * abs(fraction - 0.5),
            np.log1p(abs(span) / scales),
            np.log1p(np.minimum(near, 10)),
            np.log1p(np.minimum(far, 10)),
        ],
        axis=-1,
    )


def profiles(z, fraction, slope, span, table, indices):
    """The fine-bin means from each candidate decoder, for requested bin indices."""
    size = table.shape[1]
    n = table.shape[0] - 1
    where = np.clip(fraction * n, 0, n)
    i = np.minimum(where.astype(int), n - 1)
    interp = table[i[..., None], indices] + (where - i)[..., None] * (
        table[(i + 1)[..., None], indices] - table[i[..., None], indices]
    )
    linear = z[..., None] + slope[..., None] * ((indices + 0.5) / size - 0.5)
    sharp = z[..., None] + span[..., None] * (interp - fraction[..., None])
    return linear, sharp - linear


@dataclass
class Gate:
    hidden: np.ndarray
    bias: np.ndarray
    output: np.ndarray
    offset: float

    def __call__(self, x):
        return expit(np.tanh(x @ self.hidden + self.bias) @ self.output + self.offset)

    @classmethod
    def unpack(cls, v):
        width = (len(v) - 1) // 6
        return cls(
            v[: 4 * width].reshape(4, width),
            v[4 * width : 5 * width],
            v[5 * width : -1],
            v[-1],
        )


class PooledEuler:
    """Conservative group averages advanced by shared boundary fluxes."""

    def __init__(self, width, rank, tiles):
        self.edges = group_edges(width, rank)
        self.cells = width * tiles
        self.sizes = np.tile(np.diff(self.edges), tiles)
        self.starts = np.r_[0, np.cumsum(self.sizes[:-1])]

    def encode(self, q):
        return pool(q, self.edges)

    def decode(self, z):
        return self.reconstruct(z)

    def rhs(self, z):
        bounds = self.reconstruct(z, ends_only=True)
        f, a = physical_flux(bounds)
        internal = 0.5 * (
            f[:-1, 1]
            + f[1:, 0]
            - np.maximum(a[:-1, 1], a[1:, 0])[:, None]
            * (bounds[1:, 0] - bounds[:-1, 1])
        )
        flux = np.concatenate([f[:1, 0], internal, f[-1:, -1]])
        return -self.cells * np.diff(flux, axis=0) / self.sizes[:, None], flux[
            0
        ] - flux[-1]


class FrontAutoencoder(PooledEuler):
    def __init__(self, width, rank, tiles, scales, gate=None):
        super().__init__(width, rank, tiles)
        self.scales = np.asarray(scales)
        self.gate = gate
        unique, group_types = np.unique(self.sizes, return_inverse=True)
        self.groups = [
            (s, np.flatnonzero(self.sizes == s), sigmoid_table(s)) for s in unique
        ]
        # The restricted DG residual uses only the first and last fine bins.
        # Cache these two columns of the same decoder used for full reconstruction.
        tables = np.stack([table[:, [0, -1]] for _, _, table in self.groups])
        self.resolution = tables.shape[1] - 1
        tables -= np.linspace(0.0, 1.0, self.resolution + 1)[None, :, None]
        self.end_table = tables.reshape(-1, 2)
        self.table_offset = (group_types * (self.resolution + 1))[:, None]
        self.half_slope = (0.5 - 0.5 / self.sizes)[:, None]

    @classmethod
    def from_weights(cls, path, tiles):
        """Build an online model directly from a saved local checkpoint."""
        with np.load(path, allow_pickle=False) as data:
            gate = Gate(
                data["hidden"], data["bias"], data["output"], float(data["offset"])
            )
            return cls(
                int(data["width"]), int(data["rank"]), tiles, data["scales"], gate
            )

    def reconstruct(self, z, ends_only=False):
        fraction, slope, span, left, right = stencil(z)
        weight = (
            None
            if self.gate is None
            else self.gate(features(fraction, span, left, right, self.scales))
        )
        if ends_only:
            jump = self.half_slope * slope
            if weight is None:
                return np.stack([z - jump, z + jump], axis=1)
            index = fraction * self.resolution
            lower = np.minimum(index.astype(int), self.resolution - 1)
            remainder = index - lower
            ids = self.table_offset + lower
            low = self.end_table[ids]
            shape = low + remainder[..., None] * (self.end_table[ids + 1] - low)
            jump *= 1 - weight
            return np.stack([z - jump, z + jump], axis=1) + (
                (weight * span)[..., None] * shape
            ).transpose(0, 2, 1)
        result = np.empty((self.cells, 3))
        for size, ids, table in self.groups:
            bins = np.arange(size)
            if weight is None:
                decoded = z[ids, :, None] + slope[ids, :, None] * (
                    (bins + 0.5) / size - 0.5
                )
            else:
                linear, delta = profiles(
                    z[ids], fraction[ids], slope[ids], span[ids], table, bins
                )
                decoded = linear + weight[ids, :, None] * delta
            result[self.starts[ids, None] + bins] = decoded.transpose(0, 2, 1)
        return result


def collect(width, rank, cases, seed):
    edges = group_edges(width, rank)
    sizes = np.tile(np.diff(edges), 4)
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    grids = [
        (
            s,
            np.flatnonzero((sizes == s) & (starts >= width) & (starts < 3 * width)),
            sigmoid_table(s),
        )
        for s in np.unique(sizes)
    ]
    # Fixed nondimensional scales for density, momentum, and total energy.
    scales = np.array([1.0, 1.0, 2.5])
    xx, hh, bb = [], [], []
    for _, _, q, _ in local_runs(width, cases, seed):
        z = pool(q, edges)
        frac, slope, span, left, right = stencil(z)
        x = features(frac, span, left, right, scales)
        for size, ids, table in grids:
            bins = np.arange(size)
            lin, d = profiles(z[ids], frac[ids], slope[ids], span[ids], table, bins)
            target = q[starts[ids, None] + bins].transpose(0, 2, 1)
            # Squared reconstruction loss in one blend weight has just two variable terms.
            d = d / scales[:, None]
            h = (d * d).mean(axis=-1)
            b = (d * ((target - lin) / scales[:, None])).mean(axis=-1)
            keep = h > 1e-12
            xx.append(x[ids][keep])
            hh.append(h[keep])
            bb.append(b[keep])
    return np.concatenate(xx), np.concatenate(hh), np.concatenate(bb), scales


def fit(width, rank, cases, seed):
    x, h, b, scales = collect(width, rank, cases, seed)
    norm = h.sum()
    h, b = h / norm, b / norm
    hidden = 8
    v = np.random.default_rng(714).normal(0, 0.25, 6 * hidden + 1)

    def loss(v):
        gate = Gate.unpack(v)
        layer = np.tanh(x @ gate.hidden + gate.bias)
        a = expit(layer @ gate.output + gate.offset)
        value = h @ (a * a) - 2 * (b @ a)
        y = 2 * (h * a - b) * a * (1 - a)
        dy = y[:, None] * gate.output * (1 - layer**2)
        grad = np.r_[(x.T @ dy).ravel(), dy.sum(axis=0), layer.T @ y, y.sum()]
        return value + 1e-5 * (v @ v), grad + 2e-5 * v

    optimization = minimize(
        loss, v, jac=True, method="L-BFGS-B", options={"maxiter": 180, "ftol": 1e-10}
    )
    if not np.isfinite(optimization.fun):
        raise FloatingPointError("Nonfinite decoder training loss")
    return (
        scales,
        Gate.unpack(optimization.x),
        float(np.clip(b.sum() / h.sum(), 0.0, 1.0)),
    )
