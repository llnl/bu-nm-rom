"""Disjoint weld and straight components of the six-layer finite woodpile."""

from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from finite import GRID, OUT, mesh, FACES

from simulate import PITCH, RADIUS, HALF_HEIGHT


ROOT = OUT / "weld_straight"
FAMILIES = ("straight", "weld")
# Leave one axial row beyond the physical weld before cutting the strut.
CUT = (np.sqrt(RADIUS**2 - HALF_HEIGHT**2) + PITCH / 4) / 2


@lru_cache(None)
def layout(n, grid=GRID):
    x, e, tiles, _ = mesh(n, grid)
    c = x[e].mean(1)
    ply = np.floor(c[:, 2] / (2 * HALF_HEIGHT)).astype(int)
    period = np.where(np.isin(ply, [2, 4]), PITCH / 2, PITCH)
    pos = c[np.arange(len(e)), ply % 2]
    weld = abs(pos - period * np.rint(pos / period)) < CUT
    canonical = weld.reshape(len(tiles), -1)
    assert (canonical == canonical[0]).all()
    # Components are maximal face-connected subsets of the same material family.
    faces = np.sort(e[:, FACES].reshape(-1, 4), axis=1)
    _, first, inv, count = np.unique(
        faces, axis=0, return_index=True, return_inverse=True, return_counts=True
    )
    assert count.max() == 2
    last = np.argsort(inv.ravel(), kind="stable")[np.cumsum(count) - 1]
    a, b = first[count == 2] // 6, last[count == 2] // 6
    bonded = ply[a] != ply[b]
    assert np.all(weld[a[bonded]] & weld[b[bonded]])
    same = weld[a] == weld[b]
    graph = sparse.csr_matrix(
        (np.ones(same.sum()), (a[same], b[same])), shape=(len(e),) * 2
    )
    num, owner = connected_components(graph, directed=False)
    assert np.all(owner[a[bonded]] == owner[b[bonded]])
    kinds = np.zeros(num, dtype=bool)
    kinds[owner] = weld
    assert np.array_equal(kinds[owner], weld)
    np.testing.assert_array_equal(np.unique(owner[a[bonded]]), np.where(kinds)[0])
    # A port is the common cross section of exactly one weld and one straight.
    label = np.zeros(len(x), dtype=np.int8)
    for h in (0, 1):
        label[e[weld == h]] |= 1 << h
    assert label.min() >= 1
    np.testing.assert_array_equal(
        np.where(label == 3)[0], np.unique(faces[first[count == 2][~same]])
    )
    return owner, kinds, label, canonical[0]
