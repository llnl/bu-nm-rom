"""Positive empirical quadrature matching forces and Jacobians on six-strut data."""

import numpy as np
from scipy.linalg import inv
from solid import arch, block, Solid, dofs, MU, LAM
from continuum import Mesh, ROOT, PATH
from direct_points import kernels
import ctypes as ct

OUT = ROOT / "optimized"


def operators():
    V = np.load(ROOT / "plate.npz")["V"]
    z = np.load(PATH / "basis.npz")
    grid, e = block((18, 6, 2))
    plate = Solid(grid / 2 + [-4.5, -1, 0], e)
    x, e, ijk = arch(2)
    strut = Solid(x, e)
    ends = np.flatnonzero((ijk[:, 2] == 0) | (ijk[:, 2] == 24))
    inside = np.setdiff1d(np.arange(len(x)), ends)
    U = np.zeros((strut.nd, 2 * V.shape[1] + z["basis"].shape[1] + 1))
    p = V.shape[1]
    # Positive x arch, with the shared plate above or below. Last column is top travel in mm.
    for side in (0, 1):
        edge = ends[ijk[ends, 2] == 24 * side]
        pos = ijk[edge] + [15, 2, 0]
        pos[:, 2] = 2 * (1 - side)
        ids = np.ravel_multi_index(pos.T, (19, 7, 3))
        U[dofs(edge), side * p : (side + 1) * p] = V[dofs(ids)]
        if side:
            U[3 * edge + 2, -1] = 1.0
    U[dofs(inside)] = z["lift"] @ U[dofs(ends)]
    U[dofs(inside), 2 * p : -1] = z["basis"]
    return (plate, V), (strut, U)


def gradients(b, V, idx):
    return np.ascontiguousarray(
        np.einsum(
            "qair,qaj->qijr",
            V.reshape(-1, 3, V.shape[1])[b.e[idx // 8]],
            b.G[idx // 8, idx % 8],
        ).reshape(-1, V.shape[1])
    )


def jet(D, w, h):
    lib = kernels()
    v = np.ascontiguousarray(h, dtype=float).reshape(-1).copy()
    j = ct.c_double()
    invs = np.empty((len(w), 10))
    Y = np.empty_like(D)
    assert (
        D.shape[0] == len(w) * 9 == v.size
        and w.dtype == D.dtype == np.float64
        and w.flags.c_contiguous
        and D.flags.c_contiguous
    )
    W = lib.response(
        len(w), 1, v.ctypes.data, w.ctypes.data, MU, LAM, ct.byref(j), invs.ctypes.data
    )
    if not np.isfinite(W):
        raise ValueError("invalid training state")
    lib.action(
        len(w),
        D.shape[1],
        D.ctypes.data,
        invs.ctypes.data,
        w.ctypes.data,
        MU,
        LAM,
        Y.ctypes.data,
    )
    return v.reshape(-1, 9), Y


def gram(b, V, states, plate):
    w = b.w.ravel()
    D = gradients(b, V, np.arange(len(w)))
    G = D.reshape(len(w), 9, -1)
    _, K0 = jet(D, w, np.zeros(len(D)))
    # In-plane reflection reduces equivalent quadrature columns in the plate basis.
    if plate:
        a = np.indices((18, 6, 2, 2, 2, 2)).reshape(6, -1)
        a[3] ^= a[0] // 9
        a[4] ^= a[1] // 3
        a[0] = np.minimum(a[0], 17 - a[0])
        a[1] = np.minimum(a[1], 5 - a[1])
        _, ids = np.unique(a.T, axis=0, return_inverse=True)
        ids = ids.ravel()
    else:
        ids = np.arange(len(w))
    rep = np.unique(ids, return_index=True)[1]
    # One representative per orbit has the summed physical weight.
    size = np.bincount(ids)
    tri = np.triu_indices(V.shape[1])
    forces = []
    jac = []
    for i, u in enumerate(states):
        H = np.einsum("eai,eqaj->eqij", u.reshape(-1, 3)[b.e], b.G).reshape(len(w), 9)
        P, K = jet(D, w, H)
        # Subtract the exact reference elasticity, both in training and online.
        h = H.reshape(-1, 3, 3)
        stress = MU * (h + h.transpose(0, 2, 1)) + LAM * np.trace(h, axis1=1, axis2=2)[
            :, None, None
        ] * np.eye(3)
        force = np.einsum("qir,qi->qr", G, P - w[:, None] * stress.reshape(-1, 9))

        def normalize(A):
            A = A[rep] * size[:, None]
            return A / (np.linalg.norm(A) + 1e-30)

        forces.append(normalize(force))
        if i % 5 == 0 or i == len(states) - 1:
            A = G.transpose(0, 2, 1) @ (K - K0).reshape(G.shape)
            jac.append(normalize(A[:, tri[0], tri[1]]))
    F = np.hstack(forces)
    J = np.hstack(jac)
    return F @ F.T / len(forces), J @ J.T / len(jac), rep, size


def fit(G, caps):
    G = G + np.eye(len(G)) * np.max(G.diagonal()) * 1e-12
    H = inv(G)
    H = (H + H.T) / 2
    ids = np.arange(len(G))
    x = np.ones(len(ids))
    rules = {}
    while len(ids) > min(caps):
        j = int(np.argmin(x * x / H.diagonal()) if x.min() >= 0 else np.argmin(x))
        v = H[:, j] / H[j, j]
        x = np.delete(x - x[j] * v, j)
        H = np.delete(np.delete(H - np.outer(v, H[j]), j, axis=0), j, axis=1)
        ids = np.delete(ids, j)
        if len(ids) in caps:
            w = np.zeros(len(G))
            w[ids] = np.linalg.solve(G[np.ix_(ids, ids)], G.sum(1)[ids])
            if w.min() >= 0:
                rules[len(ids)] = w
    return rules


def train():
    OUT.mkdir(exist_ok=True)
    g = Mesh(1, 1, 3)
    u = np.load(ROOT / "training.npz")["u"][1:].reshape(-1, len(g.x), 3)
    model = operators()
    cases = [
        np.concatenate([u[:, ids] for ids in g.tiles]),
        np.concatenate([u[:, ids] for ids, s in g.parts if s == 1]),
    ]
    rules = {}
    for j, ((b, V), states) in enumerate(zip(model, cases)):
        F, J, rep, size = gram(b, V, states, not j)
        caps = [48, 64, 80, 96, 128, 160, 192, 224, 240, 248, 256, 320, 384]
        for power in ([4, 7] if not j else [6, 7, 8, 9, 10, 11, 12, 13]):
            for n, r in fit(
                F + 10.0 ** (-power) * J,
                sorted(set(caps) | set(range(225, 256))) if j and power == 7 else caps,
            ).items():
                w = np.zeros(b.w.size)
                w[rep] = r * size
                name = f'{"s" if j else "p"}{n}_{power}'
                rules[name] = w
                print(name, w.max(), flush=True)
    np.savez_compressed(OUT / "eqp.npz", **rules)


if __name__ == "__main__":
    train()
