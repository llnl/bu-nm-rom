"""Closest-point search and signed distance derivative for a tube on a polyline."""

import numpy as np
from scipy.spatial import cKDTree

from rod import DS, N

D = 0.36


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def closest(x, i, j):
    a = x[i]
    b = x[j]
    u = x[i + 1] - a
    v = x[j + 1] - b
    r = b - a
    aa = dot(u, u)
    bb = dot(v, v)
    ab = dot(u, v)
    ru = dot(r, u)
    rv = dot(r, v)
    det = aa * bb - ab * ab
    s = np.divide(
        ru * bb - ab * rv, det, out=np.zeros(len(i)), where=det > aa * bb * 1.0e-13
    ).clip(0, 1)
    t = ((s * ab - rv) / bb).clip(0, 1)
    s = ((ru + t * ab) / aa).clip(0, 1)
    sep = r + t[:, None] * v - s[:, None] * u
    dist = np.linalg.norm(sep, axis=1)
    return s, t, sep, dist


def search(x, limit=D + 0.005):
    # Each block fits in a ball of radius stride*DS/2 around its middle node.
    stride = 16
    mid = x[stride // 2 :: stride]
    i, j = (
        cKDTree(mid).query_pairs(limit + stride * DS, output_type="ndarray").T * stride
    )
    while len(i):
        keep = j - i + stride - 1 >= round(0.5 / DS)
        i, j = i[keep], j[keep]
        if stride == 1:
            break
        stride //= 2
        i = (i[:, None] + np.array([0, 0, stride, stride])).ravel()
        j = (j[:, None] + np.array([0, stride, 0, stride])).ravel()
        if stride > 1:
            r = x[i + stride // 2] - x[j + stride // 2]
        else:
            r = (x[i] + x[i + 1] - x[j] - x[j + 1]) * 0.5
        keep = dot(r, r) <= (limit + stride * DS) ** 2
        i, j = i[keep], j[keep]
    if not len(i):
        return None
    s, t, v, d = closest(x, i, j)
    k = d.argmin()
    if d[k] > limit:
        return None
    return np.array([i[k] + s[k], j[k] + t[k]]), v[k] / d[k], d[k]


def gradient(m, angles, loc, n):
    # The separating vector is the integral of tangent over a material interval.
    lo, hi = loc
    a = int(lo)
    b = min(int(hi) + 1, len(angles) - 1)
    frac = np.minimum(hi, np.arange(a, b) + 1) - np.maximum(lo, np.arange(a, b))
    phi, t, _ = ((angles[a:b] + angles[a + 1 : b + 1]) * 0.5).T
    s, c = np.sin(phi), np.cos(phi)
    ct, st = np.cos(t), np.sin(t)
    val = np.column_stack(
        (
            (c * n[1] - s * n[0]) * ct,
            n[2] * ct - (c * n[0] + s * n[1]) * st,
            np.zeros_like(t),
        )
    )
    val *= frac[:, None] * DS * 0.5
    g = np.zeros_like(angles)
    g[a:b] += val
    g[a + 1 : b + 1] += val
    if not m.reduced:
        return g.ravel()
    interior = g[:-1].reshape(m.np, N, 3)[:, 1:].reshape(m.np, -1)
    left = interior @ m.A[1:-1].reshape(-1, m.width)
    h = m.np // 2
    left[h:] = interior[h:] @ m.mirror[1:-1].reshape(-1, m.width)
    out = np.bincount(m.ids.ravel(), left.ravel(), minlength=m.nd)
    out.reshape(-1)[: m.np * (m.width - 3)].reshape(m.np, -1)[:, :3] += g[:-1:N]
    out[-3:] += g[-1]
    return out
