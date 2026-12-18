"""Local stage test/trial spaces shared across all meshes and domain sizes."""
import struct
import numpy as np

from vortex import magnetic_squared

TOLERANCE = .25
PATCHES = (4, 8, 16)
RANKS = (12, 24)


def blocks(q, p):
    v, h, w = q.shape
    return q.reshape(v, h//p, p, w//p, p).transpose(1, 3, 0, 2, 4).reshape(-1, v, p*p)


def center(a):
    return (a-a.mean(-1, keepdims=True)).reshape(len(a), -1)


def modes(x, count):
    """POD of unscaled mean-free local states, with exact mean orthogonality."""
    d = x.shape[1]
    if not 0 < count <= d-4 or d % 4:
        raise ValueError("Invalid hydro rank")
    vals, vecs = np.linalg.eigh(x.T @ x)
    if vals[-count] <= vals[-1]*1.e-13:
        raise ValueError("Insufficient training rank")
    v = center(vecs[:, :-count-1:-1].T.reshape(count, 4, -1))
    return np.linalg.qr(v.T)[0]


def export(path, p, basis, rank, graph=None, tolerance=TOLERANCE):
    k = basis.shape[1]
    if (basis.shape[0] != 4*p*p or not 1 <= rank <= k <= 4*p*p-4 or
            not 0 <= tolerance <= 2 or (graph is None) != (rank == k)):
        raise ValueError("Invalid trial dimensions or tolerance")
    if graph and (graph.rank != rank or len(graph.layers[-1][1]) != k-rank):
        raise ValueError("Invalid nonlinear output")
    np.testing.assert_allclose(basis.T @ basis, np.eye(k), atol=1.e-10, rtol=0)
    np.testing.assert_allclose(basis.reshape(4,p*p,k).sum(1), 0, atol=1.e-10)
    act = {"silu":1, "sigmoid":2, "tanh":3}[graph.activation] if graph else 0
    with path.open("wb") as f:
        f.write(b"OTVL2001")
        f.write(struct.pack("<5id", p, rank, k, len(graph.layers) if graph else 0, act, tolerance))
        np.asarray(basis.T, "<f8").tofile(f)
        if graph:
            np.asarray(graph.scale, "<f8").tofile(f)
            for w, b in graph.layers:
                f.write(struct.pack("<i", len(b)))
                np.asarray(w, "<f8").tofile(f)
                np.asarray(b, "<f8").tofile(f)


def project(q, p, basis, rank, graph=None, tolerance=TOLERANCE):
    """Independent stage solution for tests against native OpenMP and BLAS."""
    a = blocks(q[:4], p)
    x = center(a)
    z = x @ basis[:, :rank]
    y = (graph.lift(z) if graph else z) @ basis.T
    s = y.reshape(a.shape)+a.mean(-1, keepdims=True)
    mag = blocks(magnetic_squared(*q[4:])[None], p)[:, 0]
    rho, mx, my, e = s.transpose(1, 0, 2)
    r0, mx0, my0, e0 = a.transpose(1, 0, 2)
    p0 = (2*e0-mag-(mx0**2+my0**2)/r0)/3
    pr = (2*e-mag-(mx**2+my**2)/rho)/3
    safe = (abs(rho-r0)<=.15*r0) & (abs(pr-p0)<=.2*p0) & (pr>.04)
    reduce = ((np.sum((x-y)**2,1) <= tolerance**2*np.sum(x**2,1)+1.e-28)
              & safe.all(1))
    s[~reduce] = a[~reduce]
    out = q.copy()
    n = q.shape[-1]//p
    out[:4] = s.reshape(n,n,4,p,p).transpose(2,0,3,1,4).reshape(out[:4].shape)
    return out, int(reduce.sum())
