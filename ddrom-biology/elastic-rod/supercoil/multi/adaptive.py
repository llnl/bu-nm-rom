"""Rank adaptation along the contact-free outer arms of a symmetric rod."""

import ctypes as ct
from time import perf_counter
import numpy as np
import native
import symmetric
from run import TURNS
from branch import inv


def setup(m, rank, limit):
    if not m.reduced or not 1 <= rank <= 12 or not 0 < limit < 1:
        raise ValueError("invalid adaptation")
    native.setup(m, True, True)
    native.setup_packed(m)
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    m.lib.prefix.argtypes = [arr, arr, ct.c_int, ct.c_int, ct.c_int]
    m.lib.suffix_solve.argtypes = [arr, arr, ct.c_int, ct.c_int]
    m.rank = rank
    m.limit = limit
    m.adapt = select
    m.rank_step = linear
    m.low = 0
    m.cut = 0
    m.omitted = [m.ids[:n, 3 + rank : -3].ravel() for n in range(33)]
    m.constraints = [np.r_[m.fixed, indices] for indices in m.omitted]


def select(m, q):
    # Test the predicted tangent-angle change before solving for this increment.
    nodes = q[::15]
    pitch = q[1::15]
    bend = np.hypot(np.diff(nodes), np.diff(pitch))
    m.low = int(np.argmax(bend > m.limit)) if bend.max() > m.limit else 31
    q[:-3].reshape(32, 15)[: m.low, 3 + m.rank :] = 0.0
    m.cut = 15 * m.low
    m.omit = m.omitted[m.low]
    m.active = m.constraints[m.low]


def linear(m, K, r, rows):
    cut = m.cut
    # Restrict the inactive unknowns to zero. The exact contact factors start
    # after the low-rank prefix. Only the residual reaches into that prefix.
    a = K.copy()
    z = -r
    nr = rows + 1
    rhs = np.empty((m.nd, nr))
    rhs[cut:, 1:] = m.Gbuf[:rows, cut:].T
    ok = not m.lib.prefix(a, z, m.low, m.rank, 0)
    rhs[cut:, 0] = z[cut:]
    if ok:
        ok = not m.lib.suffix_solve(a, rhs, nr, m.low)
    if not ok or not np.isfinite(rhs[cut:]).all():
        m.fallbacks += 1
        rhs[:, 0] = -r
        rhs[:, 1:] = m.Gbuf[:rows].T
        old = m.fixed
        try:
            m.fixed = m.active
            rhs = inv(m, K, rhs)
        finally:
            m.fixed = old
        cut = 0
    offset = int(m.offset[0])
    P = m.Ubuf[:rows, offset:] @ rhs[offset:]
    S = P[:, 1:]
    S.flat[:: rows + 1] += 1.0
    z[cut:] = rhs[cut:, 0] - rhs[cut:, 1:] @ np.linalg.solve(S, P[:, 0])
    if cut:
        m.lib.prefix(a, z, m.low, m.rank, 1)
    return z


def run(rank=6, limit=0.05, save=True, fast=True):
    m, h = symmetric.start(True)
    setup(m, rank, limit)
    if fast:
        enable_fast(m)
    hist = list(zip([0.87, 0.88], h))
    rows = []
    elapsed = 0
    for a in TURNS:
        t = perf_counter()
        q, x, p, f, tau, res, it = symmetric.advance(m, hist, a)
        elapsed += perf_counter() - t
        rows.append((q, x, tau, res, it, f.sum(), len(p), m.low))
    data = dict(
        zip(
            ["q", "x", "torque", "residual", "iterations", "reaction", "pairs", "low"],
            map(np.asarray, zip(*rows)),
        )
    )
    data.update(
        rank=rank,
        limit=limit,
        seconds=elapsed,
        substeps=len(hist) - 114,
        fallbacks=m.fallbacks,
        excessive_steps=getattr(m, "retry_status", {}).get(-10, 0),
        contact_free=getattr(m, "retry_status", {}).get(-3, 0),
        accelerated=hasattr(m, "fast"),
        retries=getattr(m, "retries", 0),
    )
    if save:
        np.savez(
            ("adaptive.npz" if rank < 12 else "control.npz") if fast else "prior.npz",
            **data,
        )
    return data


def enable_fast(m):
    if m.rank not in (6, 12) or not hasattr(m.lib, "newton"):
        return
    if m.A.shape != (65, 3, 18) or not np.array_equal(m.A, m.mirror):
        raise ValueError("Expected a uniform half-rod interpolation")
    a = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    i = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    m.lib.newton.argtypes = [
        a,
        i,
        a,
        a,
        i,
        a,
        a,
        a,
        a,
        a,
        i,
        a,
        ct.c_int,
        ct.c_double,
        ct.c_int,
        ct.c_double,
        ct.c_double,
    ]
    m.interp = np.ascontiguousarray(m.A)
    m.work = np.empty(483 * (18 + 3 * 900 + 2) + 900 * 901 + 3 * 2049 + 4 * 2048)
    m.state = np.zeros(4, dtype=np.int32)
    m.scalars = np.empty(2)
    m.forces = np.empty(450)
    m.fast = fast_step
    m.retries = 0
    m.retry_status = {}


def fast_step(m, q):
    import multi

    if q.shape != (483,) or not np.isfinite(q).all():
        raise ArithmeticError("invalid predictor")
    m.state[:2] = m.low, m.rank
    x = np.empty((4097, 3))
    trial = q.copy()
    status = m.lib.newton(
        trial,
        m.state,
        m.scalars,
        x,
        m.pairbuf,
        m.forces,
        m.interp,
        m.native_basis,
        m.Bc,
        m.w,
        m.sites,
        m.work,
        m.work.size,
        m.force[0, 0],
        multi.STRIDE,
        multi.RADIUS,
        multi.STIFF,
    )
    if status:
        m.retry_status[status] = m.retry_status.get(status, 0) + 1
        m.retries += 1
        return None
    low, _, it, count = map(int, m.state)
    m.low = low
    return trial, x, m.pairbuf[:count].copy(), m.forces[:count].copy(), *m.scalars, it


if __name__ == "__main__":
    print(run()["seconds"])
