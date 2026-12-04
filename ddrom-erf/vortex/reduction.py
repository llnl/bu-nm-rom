"""Conservative local POD Galerkin projection. One basis serves every patch."""

import numpy as np
from vortex import WIND, initial, integrate

TRAIN = [
    (0.90, 0.85, 0.66, 0.91),
    (1.15, 1.17, 0.89, 0.71),
    (1.45, -1.0, 0.78, 0.86),
    (1.8, 0.9, 0.91, 0.78),
    (1.0, -1.15, 0.82, 0.81),
    (1.3, 0.75, 0.72, 0.88),
    (2.0, -1.05, 0.87, 0.79),
    (1.6, 1.12, 0.85, 0.87),
]


def patches(q, side):
    n = q.shape[-1] // side
    return q.reshape(3, n, side, n, side).transpose(1, 3, 0, 2, 4).reshape(n * n, -1)


def train(side, steps=48):
    width = 3 * side**2
    gram = np.zeros((width, width))
    for i, (radius, strength, ux, uy) in enumerate(TRAIN):
        q = initial(48, [(9.3 + i * 0.41, 13.7 - i * 0.37, radius, strength)], (ux, uy))
        for state in integrate(q, steps):
            samples = patches(state, side).reshape(-1, 3, side**2)
            samples -= samples.mean(axis=2, keepdims=True)
            flat = samples.reshape(-1, width)
            gram += flat.T @ flat
    modes = np.linalg.eigh(gram)[1][:, ::-1]
    constants = np.kron(np.eye(3), np.ones((side**2, 1)) / side)
    return np.column_stack((constants, modes[:, : width - 3]))


class Model:
    def __init__(self, basis, rank, n, wind=WIND):
        self.side = int(np.sqrt(basis.shape[0] // 3))
        self.count = n // self.side
        self.basis = np.ascontiguousarray(basis[:, :rank])
        self.background = np.array([1.0, *wind])[:, None, None]

    def rhs(self, z):
        from vortex import increment

        return self.project(increment(self.decode(z)))

    def project(self, q):
        return patches(q, self.side) @ self.basis

    def encode(self, q):
        return self.project(q - self.background)

    def decode(self, z):
        b, s = self.count, self.side
        fields = (z @ self.basis.T).reshape(b, b, 3, s, s)
        return (
            fields.transpose(2, 0, 3, 1, 4).reshape(3, b * s, b * s) + self.background
        )
