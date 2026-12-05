"""Train on independent smooth vortices, including both senses of rotation."""

import numpy as np
from vortex import initial, integrate
from reduction import patches
from hyper import corrections


def train_smooth():
    gram = np.zeros((192, 192))
    fluxgram = np.zeros((64, 64))
    for i, r in enumerate([2.2, 2.4, 2.7, 3.0, 3.3, 3.6, 2.4, 2.8, 3.2, 2.6, 3.1, 2.3]):
        wind = (0.83 + 0.01 * (i % 4), 0.86 - 0.01 * ((i + 2) % 4))
        sign = (-1) ** i
        vortices = [
            (11.5 + 0.4 * i, 17.25 - 0.35 * i, r, sign * (0.87 + 0.05 * (i % 5)))
        ]
        if i >= 6:
            vortices.append(
                (
                    vortices[0][0] + 9.1,
                    vortices[0][1] + (-1) ** (i // 2) * 3.2,
                    2.5 + 0.2 * (i % 4),
                    (-1) ** (i // 2) * 0.97,
                )
            )
        q = initial(80, vortices, wind)
        for t, state in enumerate(integrate(q, 72)):
            if t % 3:
                continue
            f = (
                corrections(state, wind)
                .reshape(4, 10, 8, 10, 8)
                .transpose(0, 1, 3, 2, 4)
                .reshape(-1, 64)
            )
            fluxgram += f.T @ f
            a = patches(state, 8).reshape(-1, 3, 64)
            a -= a.mean(axis=-1, keepdims=True)
            a = a.reshape(-1, 192)
            gram += a.T @ a
    const = np.kron(np.eye(3), np.ones((64, 1)) / 8)
    modes = np.linalg.eigh(gram)[1][:, ::-1][:, :77]
    basis = np.linalg.qr(np.column_stack([const, modes]))[0]
    return basis, np.linalg.eigh(fluxgram)[1][:, ::-1]
