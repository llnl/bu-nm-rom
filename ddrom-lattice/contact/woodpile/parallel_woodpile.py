"""Shared-memory worker configuration for the two woodpile solvers."""

from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
from functools import lru_cache
import os

import numpy as np


def workers(default):
    value = os.environ.get("WOODPILE_THREADS")
    if value is None:
        return default
    n = int(value)
    if n < 1 or n > int(os.environ.get("SLURM_CPUS_PER_TASK", n)):
        raise ValueError("WOODPILE_THREADS must be positive and fit the allocation")
    if hasattr(os, "sched_getaffinity") and n > len(os.sched_getaffinity(0)):
        raise ValueError("Requested workers exceed the process CPU affinity")
    return n


@lru_cache(None)
def pool(n):
    return ThreadPoolExecutor(max_workers=n)


def configure_body(body):
    """Partition contiguous hexes. Only nodal forces need per-thread reduction."""
    n = min(workers(1), len(body.e))
    if n == 1:
        return
    native = body.fn
    nd = body.nd
    bounds = np.linspace(0, len(body.e), n + 1, dtype=int).tolist()
    chunks = list(zip(bounds, bounds[1:]))

    def parallel(ne, conn, grad, weight, u, mu, lam, f, K, energy, minJ):
        if ne != bounds[-1]:
            raise ValueError("The solid connectivity changed after partitioning")
        local = np.zeros((n, nd)) if f else None

        def work(i):
            a, b = chunks[i]
            minimum = ct.c_double()
            # Eight node IDs, 8 x 8 x 3 gradients and eight weights per brick.
            W = native(
                b - a,
                conn + 32 * a,
                grad + 8 * 192 * a,
                weight + 64 * a,
                u,
                mu,
                lam,
                local[i].ctypes.data if f else None,
                K + 8 * 576 * a if K else None,
                energy + 8 * a,
                ct.byref(minimum),
            )
            return W, minimum.value

        results = list(pool(n).map(work, range(n)))
        ct.cast(minJ, ct.POINTER(ct.c_double))[0] = min(x[1] for x in results)
        if f:
            force = np.ctypeslib.as_array(
                ct.cast(f, ct.POINTER(ct.c_double)), shape=(nd,)
            )
            for part in local:
                force += part
        # Keep the element order of the single-thread line search. Grouping
        # energy by worker shifts near-tie decisions around buckling.
        if not all(np.isfinite(x[0]) for x in results):
            return np.inf
        element = np.ctypeslib.as_array(
            ct.cast(energy, ct.POINTER(ct.c_double)), shape=(ne,)
        )
        return np.cumsum(element)[-1]

    body.fn = parallel
