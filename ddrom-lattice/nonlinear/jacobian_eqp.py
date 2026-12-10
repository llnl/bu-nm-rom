"""Projected Jacobian constraints for empirical quadrature of a cell."""

import numpy as np
from scipy.linalg import block_diag
from model import Cell, Material, PITCH
from hyper import MU, LAM, training_matrix
from eqp_fit import DEST
from benchmark import snapshots_for_training

OUT = DEST / "jacobian"


def tangent(H, D):
    """Directional derivative of P(I+H) minus the reference linear stress."""
    F = H + np.eye(3)
    B = np.linalg.inv(F).swapaxes(-1, -2)
    alpha = LAM * np.log(np.linalg.det(F)) - MU
    DT = D.swapaxes(-1, -2)
    tr = np.sum(B * D, axis=(-2, -1))
    return (
        LAM * tr[..., None, None] * B
        - alpha[..., None, None] * (B @ DT @ B)
        - LAM * np.trace(D, axis1=-2, axis2=-1)[..., None, None] * np.eye(3)
        - MU * DT
    )


def operators(c, basis):
    mat = Material(c)
    V = block_diag(*([basis[0]] * 4 + [np.eye(c.face_size)] * 2))
    lift = np.column_stack((c.H @ V, basis[1]))
    nodes = np.repeat(mat.conn, 8, axis=0)
    grad = np.tile(mat.grad, (len(mat.conn), 1, 1))
    D = np.einsum("qair,qaj->qijr", lift.reshape(-1, 3, lift.shape[1])[nodes], grad)
    return mat, nodes, grad, lift, D.reshape(len(nodes), 9, -1)


def training(c, basis):
    mat, nodes, grad, lift, D = operators(c, basis)
    u = snapshots_for_training(c).reshape(6, 5, 8, -1, 3)
    # Each of six load profiles contributes four cell traces at two load levels.
    s = u[:, [1, 4]][:, :, [0, 3, 5, 6]].reshape(-1, len(c.x), 3)
    H = np.einsum("sqai,qaj->sqij", s[:, nodes], grad)
    x = c.x * PITCH / c.resolution
    # The rotations and compression direction are projected into the trial space.
    patterns = np.stack(
        [np.cross(axis, x - x.mean(axis=0)) for axis in np.eye(3)[:2]]
        + [u[0, -1].mean(axis=0)]
    )
    z = np.linalg.lstsq(lift, patterns.reshape(3, -1).T, rcond=None)[0]
    modes = (D @ z).transpose(2, 0, 1).reshape(3, len(nodes), 3, 3)

    def jvp(dirs):
        a = tangent(H, dirs).reshape(len(s), len(nodes), 9)
        out = np.einsum("sqi,qir->srq", a, D) * mat.weight
        return out / np.linalg.norm(out.sum(axis=2), axis=1)[:, None, None]

    rot = np.concatenate([jvp(modes[0]), jvp(modes[1])])
    comp = jvp(modes[2])
    # Include complete symmetric reduced tangents on a smaller training subset.
    blocks = []
    tri = np.triu_indices(D.shape[2])
    for h in H[::6]:
        d = D.transpose(2, 0, 1).reshape(-1, len(nodes), 3, 3)
        action = tangent(h, d).reshape(len(d), len(nodes), 9).transpose(1, 2, 0)
        a = (D.transpose(0, 2, 1) @ action)[:, tri[0], tri[1]].T * mat.weight
        a[tri[0] != tri[1]] *= np.sqrt(2.0)
        blocks.append(a / np.linalg.norm(a.sum(axis=1)))
    return {
        "tilt": rot.reshape(-1, len(nodes)),
        "compression": comp.reshape(-1, len(nodes)),
        "full": np.vstack(blocks),
    }


def grams(c, basis):
    A = training_matrix(c, basis)
    J = training(c, basis)
    return dict(
        force=A.T @ A / 432,
        **{k: v.T @ v / count for (k, v), count in zip(J.items(), [96, 48, 8])},
    )


def low(c, basis):
    mat, nodes, grad, lift, D = operators(c, basis)
    u = snapshots_for_training(c).reshape(6, 5, 8, -1, 3)
    x = c.x * PITCH / c.resolution
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_rotvec(
        [[0, 0.10, 0], [0, -0.10, 0], [0.10, 0, 0], [-0.10, 0, 0]]
    ).as_matrix()
    s = u.reshape(-1, len(x), 3)
    s = np.concatenate([s] + [(s[4::5] + x) @ r.T - x for r in rot])
    H = np.einsum("sqai,qaj->sqij", s[:, nodes], grad)
    # Virtual motions of a compressed cell undergoing rotations about x and y.
    patterns = np.stack(
        [np.cross(axis, x - x.mean(axis=0)) for axis in np.eye(3)[:2]]
        + [u[0, -1].mean(axis=0)]
    )
    z = np.linalg.lstsq(lift, patterns.reshape(3, -1).T, rcond=None)[0]
    modes = (D @ z).transpose(2, 0, 1).reshape(3, len(nodes), 3, 3)
    modes /= np.linalg.norm(modes.reshape(3, -1), axis=1)[:, None, None, None]
    F = H + np.eye(3)
    B = np.linalg.inv(F).swapaxes(-1, -2)
    L = np.log(np.linalg.det(F))
    tr = np.trace(H, axis1=-2, axis2=-1)
    P = (
        (LAM * L - MU)[..., None, None] * B
        + (MU - LAM * tr)[..., None, None] * np.eye(3)
        - MU * H.swapaxes(-1, -2)
    )

    def moment(T):
        a = np.einsum("sqij,dqij->sdq", T, modes)
        return a / np.linalg.norm(a.sum(axis=2), axis=1)[:, None, None]

    p = moment(P).reshape(-1, len(nodes))
    j = np.concatenate([moment(tangent(H, d)) for d in modes]).reshape(-1, len(nodes))
    return p.T @ p / len(H), j.T @ j / (3 * len(H))


def support(G, b, prior, cap):
    """Backward elimination on the existing support, with exact refitting."""
    ids = np.flatnonzero(prior)
    if not 0 < cap < len(ids):
        raise ValueError("expected a smaller positive support")
    from scipy.linalg import inv

    invG = inv(G[np.ix_(ids, ids)])
    x = invG @ b[ids]
    while len(ids) > cap:
        # Removing j increases the optimized squared residual by x_j^2/H_jj.
        j = int(np.argmin(x * x / np.diag(invG))) if min(x) >= 0 else int(np.argmin(x))
        v = invG[:, j] / invG[j, j]
        x = np.delete(x - x[j] * v, j)
        invG = np.delete(np.delete(invG - np.outer(v, invG[j]), j, axis=0), j, axis=1)
        ids = np.delete(ids, j)
    return ids


def systems(c, basis, prior, cap=178):
    g = grams(c, basis)
    P, J = low(c, basis)
    # Low-order generalized work and its derivatives preserve the validated
    # rule's response. All other moment targets use exact 448-point quadrature.
    for name, use_jac in [("work_only", False), ("jacobian", True)]:
        base = g["force"].copy()
        importance = P.copy()
        if use_jac:
            base += 0.1 * g["tilt"] + 0.05 * g["compression"] + 0.001 * g["full"]
            importance += J
        G = base + 3000 * importance
        b = base.sum(axis=1) + 3000 * (importance @ prior)
        ids = support(G, b, prior, cap)
        # R.T R=G and R.T y=b on the retained set. This discards only an
        # additive constant in the least squares objective.
        L = np.linalg.cholesky(G[np.ix_(ids, ids)])
        yield name, ids, L.T, np.linalg.solve(L, b[ids])
    L = np.linalg.cholesky(g["force"])
    yield "force_only", np.arange(len(prior)), L.T, L.T.sum(axis=1)


def prepare(folder, cap=178):
    folder.mkdir(exist_ok=True, parents=True)
    src = np.load(DEST / "rules.npz")
    for key, ids, R, y in systems(
        Cell(), (src["face"], src["bubble"]), src["librom"], cap
    ):
        np.save(folder / f"{key}.npy", ids)
        np.ascontiguousarray(R.T).tofile(folder / f"{key}.bin")
        y.tofile(folder / f"{key}.rhs")
        print(key, len(ids), flush=True)


def finish(folder, cap=178):
    src = np.load(DEST / "rules.npz")
    weights = dict(face=src["face"], bubble=src["bubble"], librom=src["librom"])
    for key in ["jacobian", "work_only", "force_only"]:
        ids = np.load(folder / f"{key}.npy")
        x = np.fromfile(folder / f"{key}.out")
        if (
            x.shape != ids.shape
            or not np.isfinite(x).all()
            or x.min() < 0
            or np.count_nonzero(x) != cap
        ):
            raise ValueError(f"invalid libROM result for {key}")
        R = np.fromfile(folder / f"{key}.bin").reshape(len(ids), -1).T
        y = np.fromfile(folder / f"{key}.rhs")
        if len(ids) == cap:
            np.testing.assert_allclose(R @ x, y, rtol=1e-8, atol=1e-9)
        w = np.zeros_like(weights["librom"])
        w[ids] = x
        weights[key] = w
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "rules.npz", **weights)


def fit(driver, cap=178):
    from pathlib import Path
    from tempfile import TemporaryDirectory
    import subprocess

    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        prepare(folder, cap)
        for key in ["jacobian", "work_only", "force_only"]:
            n = len(np.load(folder / f"{key}.npy"))
            subprocess.run(
                [
                    str(driver.resolve()),
                    str(folder / f"{key}.bin"),
                    str(n),
                    str(n),
                    "1e-11",
                    str(cap),
                    str(folder / f"{key}.out"),
                    "normalize",
                    str(folder / f"{key}.rhs"),
                ],
                check=True,
            )
        finish(folder, cap)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", type=Path, required=True)
    parser.add_argument("--cap", type=int, default=178)
    args = parser.parse_args()
    fit(args.driver, args.cap)
