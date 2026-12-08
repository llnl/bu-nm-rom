"""Independent narrow-core training and sharp-vortex rank study."""

import numpy as np
from reduction import patches
from vortex import initial, integrate, output, gold, BETA, WIND, ROOT
from hyper import corrections, compile_kernel, Accelerated
from run import errors
import json


def train_sharp():
    G = np.zeros((192, 192))
    H = np.zeros((64, 64))
    for i in range(24):
        r = (0.85, 0.94, 1.06, 1.15, 1.25, 1.4)[i % 6]
        beta = (0.9 + 0.06 * (i % 5)) * (-1 if i % 4 == 0 else 1)
        wind = (WIND[0] + 0.01 * ((i % 3) - 1), WIND[1] + 0.01 * ((i % 5) - 2))
        q = initial(48, [(8.2 + i * 0.71 % 4, 10.1 + i * 1.23 % 4, r, beta)], wind)
        for state in integrate(q, 24):
            f = (
                corrections(state, wind)
                .reshape(4, 6, 8, 6, 8)
                .transpose(0, 1, 3, 2, 4)
                .reshape(-1, 64)
            )
            H += f.T @ f
            z = patches(state, 8).reshape(-1, 3, 64)
            z -= z.mean(2, keepdims=True)
            a = z.reshape(-1, 192)
            G += a.T @ a
    c = np.kron(np.eye(3), np.ones((64, 1)) / 8)
    return np.linalg.qr(np.c_[c, np.linalg.eigh(G)[1][:, ::-1][:, :173]])[
        0
    ], np.linalg.eigh(H)[1][:, ::-1]


if __name__ == "__main__":
    v, u = train_sharp()
    kernel = compile_kernel()
    q = initial(48, [(12, 12, 1, BETA)])
    rows = []
    for r in (64, 96, 112, 128, 144, 160, 176):
        for k in (56, 60, 64):
            m = Accelerated(v, r, 48, u, k, kernel, 0.0001)
            pred = list(integrate(q, 10, m))[-1]
            row = dict(rank=r, k=k, errors=errors(output(pred), gold()))
            rows.append(row)
            print(r, k, row["errors"]["density"], flush=True)
    (ROOT / "sharp_sweep.json").write_text(json.dumps(rows, indent=2) + "\n")
