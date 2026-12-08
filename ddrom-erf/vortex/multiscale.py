"""Select a reduced basis from the initial field, before time integration."""

import numpy as np
from adaptive import Adaptive
from adaptive_train import train_smooth
from sharp_study import train_sharp
from hyper import Accelerated, compile_kernel
from vortex import integrate, WIND

SMOOTH_LIMIT = 0.0008


def projection_error(q, basis):
    # Measure the worst patch residual, normalized by peak local signal.
    # Chunk the computation to keep memory independent of the domain area.
    n = q.shape[-1]
    peak = err = 0.0
    bg = np.array([1.0, *WIND])[:, None, None]
    for i in range(0, n, 128):
        a = q[:, i : i + 128, :] - bg
        X = a.reshape(3, -1, 8, n // 8, 8).transpose(1, 3, 0, 2, 4).reshape(-1, 192)
        peak = max(peak, np.max(np.einsum("ij,ij->i", X, X)))
        residual = X - (X @ basis) @ basis.T
        err = max(err, np.max(np.einsum("ij,ij->i", residual, residual)))
    return float(np.sqrt(err / peak)) if peak else 0.0


class Bank:
    def __init__(self):
        self.smooth = train_smooth()
        self.sharp = train_sharp()
        self.kernel = compile_kernel()

    def select(self, q):
        n = q.shape[-1]
        if q.shape != (3, n, n) or n not in (48, 256, 512, 1024, 2048):
            raise ValueError("Unsupported shape")
        score = projection_error(q, self.smooth[0][:, :64])
        if score <= SMOOTH_LIMIT:
            return score, Adaptive(*self.smooth, n, blocked=True)
        v, u = self.sharp
        return score, Accelerated(v, 160, n, u, 60, self.kernel, 0.0001)


def solve(model, q, steps, all_frames=False):
    if isinstance(model, Adaptive):
        return model.solve(q, steps, all_frames)
    states = integrate(q, steps, model)
    if all_frames:
        return np.array(list(states))
    for last in states:
        pass
    return last[None]
