"""Conservative reconstruction from directionally limited, learned subcell slopes."""

import numpy as np
from local_models import GROUP
from numba import njit


@njit(cache=True, inline="always")
def minmod(candidate, left, right):
    if left > 0 and right > 0:
        return max(0.0, min(candidate, left, right))
    if left < 0 and right < 0:
        return min(0.0, max(candidate, left, right))
    return 0.0


@njit(cache=True)
def reconstruct(z, w, bias, coeff, head, learned, size):
    m = z.shape[0]
    q = np.empty((m * size, m * size, 4))
    offset = (np.arange(size) + 0.5) / size - 0.5
    reach = offset[-1]
    diff = np.empty(8)
    sx, sy = np.empty(4), np.empty(4)
    for i in range(m):
        for j in range(m):
            im, ip = max(i - 1, 0), min(i + 1, m - 1)
            jm, jp = max(j - 1, 0), min(j + 1, m - 1)
            avg = z[i, j]
            min_internal = min_rho = np.inf
            max_internal = max_rho = 0.0
            for iy in range(im, ip + 1):
                for ix in range(jm, jp + 1):
                    rho, mx, my, e = z[iy, ix]
                    if rho <= 0:
                        raise ValueError("Inadmissible mean density")
                    internal = e - 0.5 * (mx * mx + my * my) / rho
                    min_internal = min(min_internal, internal)
                    max_internal = max(max_internal, internal)
                    min_rho, max_rho = min(min_rho, rho), max(max_rho, rho)
            if min_internal <= 0:
                raise ValueError("Inadmissible mean pressure")
            jump = max(
                (max_rho - min_rho) / (max_rho + min_rho),
                (max_internal - min_internal) / (max_internal + min_internal),
            )
            energy_floor = 0.95 * min_internal
            for k in range(4):
                left, right = avg[k] - z[i, jm, k], z[i, jp, k] - avg[k]
                down, up = avg[k] - z[im, j, k], z[ip, j, k] - avg[k]
                sx[k], sy[k] = 0.0, 0.0
                if left * right <= 0 and down * up <= 0:
                    continue
                if learned and jump >= 0.05:
                    entry, scale = 0, 0.0
                    for iy in (im, i, ip):
                        for ix in (jm, j, jp):
                            # Use stencil positions, including duplicate boundary values.
                            if entry != 4:
                                d = z[iy, ix, k] - avg[k]
                                diff[entry if entry < 4 else entry - 1] = d
                                scale = max(scale, abs(d))
                            entry += 1
                    for t in range(8):
                        diff[t] /= max(scale, 1e-12)
                    dx = dy = 0.0
                    for h in range(len(bias)):
                        s = bias[h]
                        for t in range(8):
                            s += w[h, t] * diff[t]
                        a, c, d, b = coeff[h]
                        act = s * (a + s * (c + d * s)) / (1 + b * s * s)
                        dx += act * head[h, 0]
                        dy += act * head[h, 1]
                    dx *= scale
                    dy *= scale
                else:
                    dx, dy = 0.5 * (left + right), 0.5 * (down + up)
                sx[k] = minmod(dx, 2.0 * left, 2.0 * right)
                sy[k] = minmod(dy, 2.0 * down, 2.0 * up)
            # Primitive pressure is concave on positive-density conserved states.
            # A common scale at the four fine-cell corners protects the entire plane.
            theta = 1.0
            for u in (-reach, reach):
                for v in (-reach, reach):
                    dr = u * sx[0] + v * sy[0]
                    dmx = u * sx[1] + v * sy[1]
                    dmy = u * sx[2] + v * sy[2]
                    de = u * sx[3] + v * sy[3]
                    rr = avg[0] + theta * dr
                    xx, yy = avg[1] + theta * dmx, avg[2] + theta * dmy
                    ee = avg[3] + theta * de - energy_floor
                    if rr <= 0 or 2 * rr * ee < xx * xx + yy * yy:
                        lo, hi = 0.0, theta
                        for _ in range(32):
                            mid = 0.5 * (lo + hi)
                            rr = avg[0] + mid * dr
                            xx, yy = avg[1] + mid * dmx, avg[2] + mid * dmy
                            ee = avg[3] + mid * de - energy_floor
                            if rr > 0 and 2 * rr * ee >= xx * xx + yy * yy:
                                lo = mid
                            else:
                                hi = mid
                        theta = lo
            for iy in range(size):
                for ix in range(size):
                    for k in range(4):
                        q[i * size + iy, j * size + ix, k] = avg[k] + theta * (
                            offset[ix] * sx[k] + offset[iy] * sy[k]
                        )
    return q


class LimitedDecoder:
    """Project the rational decoder onto two slopes before the online solve."""

    def __init__(self, weights, *, learned=True, size=2):
        if size not in (2, GROUP):
            raise ValueError("Use two or four fine cells per subcell side")
        offset = (np.arange(GROUP) + 0.5) / GROUP - 0.5
        x, y = np.meshgrid(offset, offset)
        plane = np.column_stack((x.ravel(), y.ravel()))
        self.head = np.ascontiguousarray(
            weights["rational_out"] @ np.linalg.pinv(plane).T
        )
        self.w = np.ascontiguousarray(weights["rational_w"].T)
        self.coeff = np.ascontiguousarray(weights["rational_coeff"].T)
        self.bias = weights["rational_bias"]
        self.size = size
        self.learned = learned

    def __call__(self, z):
        return reconstruct(
            z, self.w, self.bias, self.coeff, self.head, self.learned, self.size
        )
