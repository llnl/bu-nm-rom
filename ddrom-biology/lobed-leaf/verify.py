"""Validate all elements, lobe motions, interface continuity and exterior clearances."""

import numpy as np
from scipy.spatial import cKDTree

from tissue import B, I, X, areas, aspect, dofs, edges, error, tri


def outline(xy):
    cell = {tuple(v): idx for idx, v in enumerate(xy)}
    ext = []
    neighbors = []
    for i, (x, y) in enumerate(xy):
        for k, shift in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
            j = cell.get((x + shift[0], y + shift[1]))
            if j is None:
                ext.append((i, k))
            elif k < 2:
                neighbors.append((i, k, j))
    c, e = np.array(ext).T
    a, k, b = np.array(neighbors).T
    return (c[:, None], edges[e]), (a[:, None], edges[k]), (b[:, None], edges[k + 2])


def validate(u, xy):
    F = I + np.einsum("ctj,tij->cti", u.reshape(len(u), -1)[:, dofs(tri)], B)
    J = F[:, :, 0] * F[:, :, 3] - F[:, :, 1] * F[:, :, 2]
    assert J.min() > 0
    ext, left, right = outline(xy)
    assert np.max(abs(u[left] - u[right])) < 1e-10
    assert abs(u[xy[:, 0] == 0][:, edges[3]]).max() < 1e-10
    # Test proper intersections of non-adjacent segments of the external boundary.
    boundary = (xy[:, None, :] * [aspect, 1] + X + u)[ext]
    a = boundary[:, :-1].reshape(-1, 2)
    b = boundary[:, 1:].reshape(-1, 2)

    def cross(q, v):
        return q[:, 0] * v[:, 1] - q[:, 1] * v[:, 0]

    i, j = (
        cKDTree((a + b) / 2)
        .query_pairs(np.linalg.norm(b - a, axis=1).max() + 1e-8, output_type="ndarray")
        .T
    )

    def split(i, j):
        return (
            cross(b[i] - a[i], a[j] - a[i]) * cross(b[i] - a[i], b[j] - a[i]) < -1e-16
        )

    assert not (split(i, j) & split(j, i)).any()
    return float(J.min())


def tips(q, xy, label):
    result = []
    for j in range(-2, 3):
        take = (label == j) & (xy[:, 0] == max(xy[label == j, 0]))
        result.append(q[take][:, edges[1]].mean((0, 1)))
    return np.array(result)


def compare(U):
    data = np.load("optimized.npz")
    xy = data["centers"]
    A = data["full"]
    errors = []
    for a, b in zip(A, U):
        ta, tb = tips(a, xy, data["lobe"]), tips(b, xy, data["lobe"])
        errors.append(
            dict(
                displacement=error(a, b),
                tip=float(np.linalg.norm(ta - tb) / np.linalg.norm(ta)),
                area=float(
                    np.linalg.norm(areas(a) - areas(b))
                    / np.linalg.norm(areas(a) - areas(a * 0))
                ),
                min_det=validate(b, xy),
            )
        )
    return errors
