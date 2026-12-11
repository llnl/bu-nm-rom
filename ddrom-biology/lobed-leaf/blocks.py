"""Pair adjacent ordered interface coefficients into 2 x 2 sparse blocks."""

import numpy as np

from fast import lib


def pairs(plan):
    # Convert the existing ordered scalar CSC structure into pairs of DOFs.
    if not lib or not hasattr(lib, "create_ordered"):
        raise RuntimeError("Build the current Accelerate sparse library first")
    n = plan.n
    assert n % 2 == 0
    col = np.repeat(np.arange(n), np.diff(plan.ptr))
    row = plan.row
    k = (col // 2) * (n // 2) + row // 2
    use = row // 2 >= col // 2
    code, inverse, freq = np.unique(k[use], return_inverse=True, return_counts=True)
    assert np.all(freq == 4)
    plan.ii = (code % (n // 2)).astype(np.int32)
    plan.starts = np.r_[0, np.cumsum(np.bincount(code // (n // 2)), dtype=np.int64)]
    keep = use[plan.scatter]
    plan.idx = plan.take[keep]
    target = np.zeros(len(row), dtype=np.int64)
    target[use] = 4 * inverse + 2 * (col[use] % 2) + row[use] % 2
    plan.map = target[plan.scatter[keep]]
    plan.method = 10
