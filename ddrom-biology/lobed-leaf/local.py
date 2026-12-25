import numpy as np

from fast import Fast
from kernel import material, product
from tissue import area


class Local(Fast):
    def __init__(self, M, w):
        super().__init__(M)
        self.w = np.ascontiguousarray(w, dtype=float)
        assert w.shape == (M.nc, len(area)) and np.isfinite(w).all() and (w >= 0).all()
        self.zero_classes = np.arange(M.nc)
        self.native_block, self.native_force = self.fast_blocks, self.forces
        self.fast_blocks, self.forces = self.tangent, self.force
        part = (M.G.transpose(0, 2, 1) @ M.G) * area[:, None, None]
        self.base = product(self.w, part.reshape(len(area), -1)).reshape(
            M.nc, *M.K0.shape
        )

    def force(self, q, L, Lw, p, H, g, mu):
        if self.native_force:
            return self.native_force(q, L, Lw, p, H, g, mu, self.w)
        F = product(q, L, True).reshape(len(q), 4, -1)
        v = F.transpose(0, 2, 1)
        keep = self.w > 0
        grad = v[keep].copy().reshape(-1, 4, 1)
        j, c, stress = material(grad, mu)
        v[keep] = grad[:, :, 0]
        J = np.ones_like(self.w)
        a = np.zeros_like(J)
        J[keep] = j.ravel()
        a[keep] = c.ravel()
        P = np.zeros_like(v)
        P[keep] = stress[:, :, 0] * self.w[keep, None]
        f = product(P.transpose(0, 2, 1).reshape(len(q), -1), Lw) - p[:, None] * (
            g + q @ H
        )
        return F, J, a, f

    def tangent(self, D, h, a, G, K0, Kd, p, H, b):
        return self.weighted_tangent(D, h, a, G, Kd, p, H, b, self.w, self.base)

    def weighted_tangent(self, D, h, a, G, Kd, p, H, b, w, base):
        h = h * w
        a = a * w
        if self.native_block:
            result = self.native_block(D, h, a, G, base, Kd, p, H, b)
            if result is not None:
                return result
        V = np.einsum("cti,tij->ctj", D, G)
        K = base + product(a, Kd).reshape(base.shape) - p[:, None, None] * H
        K += V.transpose(0, 2, 1) @ (h[..., None] * V)
        inv = np.linalg.inv(K[:, b:, b:])
        E = inv @ K[:, b:, :b]
        return (
            K[:, :b, :b] - K[:, :b, b:] @ E,
            E.transpose(0, 2, 1).copy(),
            np.concatenate((inv, -E), axis=2),
        )
