"""One hidden layer with overlapping blocks in the output mask for the Sod tube."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import expit

from autoencoder import PooledEuler, group_edges, pool, stencil
from shock_tube import local_runs


def inputs(fraction, span, left, right, scales):
    denom = abs(span) + 1e-8 * scales
    return np.stack(
        (
            2 * fraction - 1,
            np.log1p(abs(span) / scales),
            np.log1p(np.minimum(abs(left) / denom, 10)),
            np.log1p(np.minimum(abs(right) / denom, 10)),
        ),
        axis=-1,
    )


def silu(pre):
    """Swish activation, using its equivalent bounded tanh form."""
    half = 0.5 * pre
    return half * (1 + np.tanh(half))


@dataclass
class MaskedWeights:
    W: np.ndarray
    position: np.ndarray
    bias: np.ndarray
    output: np.ndarray

    def potential(self, affine, coord):
        """One hidden block per requested interior face; outer faces have zero potential."""
        pre = affine[..., None, :] + coord[:, None] * self.position
        return silu(pre) @ self.output

    def output_matrix(self, size):
        """Masked linear layer for one group; physical skip and slope scale are separate."""
        xi = np.arange(1, size) / size
        blocks = (size * xi * (1 - xi))[:, None] * self.output
        columns = np.arange(blocks.size)
        row = np.repeat(np.arange(size - 1), len(self.output))
        return sparse.csr_matrix(
            (
                np.r_[blocks.ravel(), -blocks.ravel()],
                (np.r_[row, row + 1], np.r_[columns, columns]),
            ),
            shape=(size, len(columns)),
        )


class MaskedAutoencoder(PooledEuler):
    def __init__(self, width, rank, tiles, weights, scales, subnet=True):
        super().__init__(width, rank, tiles)
        self.weights = weights
        self.scales = scales
        self.subnet = subnet
        self.length_classes = []
        for size in np.unique(self.sizes):
            ids = np.flatnonzero(self.sizes == size)
            xi = np.arange(1, size) / size
            self.length_classes.append((size, ids, 2 * xi - 1, size * xi * (1 - xi)))
        self.edge_coordinate = 1 - 2 / self.sizes
        self.edge_envelope = 1 - 1 / self.sizes
        self.edge_offset = 0.5 - 0.5 / self.sizes

    def reconstruct(self, z, ends_only=False):
        frac, slope, span, left, right = stencil(z)
        affine = (
            inputs(frac, span, left, right, self.scales) @ self.weights.W
            + self.weights.bias
        )
        if ends_only and self.subnet:
            # Only blocks at interior faces 1 and size-1 touch the two requested bins.
            shifts = self.edge_coordinate[:, None, None] * self.weights.position

            def head(p):
                return silu(p) @ self.weights.output

            lo = (
                head(affine - shifts) * self.edge_envelope[:, None]
                - self.edge_offset[:, None]
            )
            hi = (
                self.edge_offset[:, None]
                - head(affine + shifts) * self.edge_envelope[:, None]
            )
            return np.stack([z + slope * lo, z + slope * hi], axis=1)
        field = np.empty((self.cells, 3))
        for size, ids, coord, envelope in self.length_classes:
            # Differencing interior potentials gives paired + and - output weights.
            interior = self.weights.potential(affine[ids], coord) * envelope
            increments = np.diff(interior, axis=-1, prepend=0.0, append=0.0)
            shape = (np.arange(size) + 0.5) / size - 0.5 + increments
            block = z[ids, :, None] + slope[ids, :, None] * shape
            field[self.starts[ids, None] + np.arange(size)] = block.transpose(0, 2, 1)
        if ends_only:
            return np.stack(
                [field[self.starts], field[self.starts + self.sizes - 1]], axis=1
            )
        return field

    @classmethod
    def from_weights(cls, path, tiles, subnet=True):
        with np.load(path, allow_pickle=False) as data:
            weights = MaskedWeights(
                *(data[k] for k in ("W", "position", "bias", "output"))
            )
            return cls(
                int(data["width"]),
                int(data["rank"]),
                tiles,
                weights,
                data["scales"],
                subnet,
            )


def training_rows(width, rank, cases, seed, scales):
    """Use fine-cell reconstruction targets from the same two central training tiles."""
    edges = group_edges(width, rank)
    sizes = np.tile(np.diff(edges), 4)
    starts = np.r_[0, np.cumsum(sizes[:-1])]
    groups = {
        n: (
            np.flatnonzero((sizes == n) & (starts >= width) & (starts < 3 * width)),
            [],
            [],
            [],
        )
        for n in np.unique(sizes)
    }
    for _, _, q, _ in local_runs(width, cases, seed):
        z = pool(q, edges)
        frac, slope, span, left, right = stencil(z)
        x = inputs(frac, span, left, right, scales)
        for n, (ids, features, targets, importance) in groups.items():
            vals = q[starts[ids, None] + np.arange(n)].transpose(0, 2, 1)
            active = abs(slope[ids] / scales) > 1e-6
            true = (vals - z[ids, :, None])[active] / slope[ids][active][:, None]
            features.append(x[ids][active])
            targets.append(true - ((np.arange(n) + 0.5) / n - 0.5))
            importance.append((slope[ids] / scales)[active] ** 2)
    return {
        n: tuple(np.concatenate(v) for v in lists[1:]) for n, lists in groups.items()
    }


def train_masked(width, rank, cases, seed, hidden=16, updates=1500):
    """Fit shared input and masked output weights to mean squared fine-cell error."""
    scales = np.array([1.0, 1.0, 2.5])
    rows = training_rows(width, rank, cases, seed, scales)
    rng = np.random.default_rng(716)
    # State, position coefficient, hidden bias, and paired output weight per channel.
    params = rng.normal(size=(7, hidden)) * 0.5
    params[4] *= 4
    params[6] *= 0.03
    first = np.zeros_like(params)
    second = np.zeros_like(params)
    sizes = list(rows)
    mass = np.array([rows[n][2].sum() * n for n in sizes])
    cdfs = {n: np.cumsum(rows[n][2]) / rows[n][2].sum() for n in sizes}
    batch = 256
    for step in range(1, updates + 1):
        n = rng.choice(sizes, p=mass / mass.sum())
        indices = np.searchsorted(cdfs[n], rng.random(batch))
        x = rows[n][0][indices]
        target = rows[n][1][indices]
        xi = np.arange(1, n) / n
        coord = 2 * xi - 1
        envelope = n * xi * (1 - xi)
        affine = x @ params[:4] + params[5]
        pre = affine[:, None, :] + coord[:, None] * params[4]
        sig = expit(pre)
        act = pre * sig
        potential = (act @ params[6]) * envelope
        prediction = np.diff(potential, axis=1, prepend=0.0, append=0.0)
        error = (prediction - target) * (2 / prediction.size)
        back = (error[:, :-1] - error[:, 1:]) * envelope
        grad_pre = back[..., None] * params[6] * sig * (1 + pre * (1 - sig))
        sums = grad_pre.sum(axis=1)
        grad = np.vstack(
            [
                x.T @ sums,
                (grad_pre * coord[None, :, None]).sum(axis=(0, 1)),
                sums.sum(axis=0),
                (back[..., None] * act).sum(axis=(0, 1)),
            ]
        )
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad * grad
        lr = 0.008 / (1 + step / 1000)
        params -= (
            lr
            * (first / (1 - 0.9**step))
            / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
        )
    return MaskedWeights(params[:4], params[4], params[5], params[6]), scales
