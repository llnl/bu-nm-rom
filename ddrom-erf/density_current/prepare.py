"""Train only on the two small domains, then solve the independent reference."""

import numpy as np
from scipy.linalg import qr
import density as d
from density import here


def prepare(training_end=600, reference_end=900):
    residual = np.zeros((2, 64, 64))
    state = np.zeros_like(residual)
    for case, (cold, radius) in enumerate([(13.0, 3700.0), (17.0, 4300.0)]):
        print(f"Training {case + 1}/2", flush=True)
        gram = np.zeros_like(state)
        frames = []
        for q, f in d.trajectory(256, cold, radius, training_end):
            frames.append(q[0].copy())
            b = d.patches(q).copy()
            b -= b.mean(axis=-1, keepdims=True)
            gram += b.transpose(0, 2, 1) @ b
            # The native residual stencil uses (x,z) ordering within a patch.
            x = (
                d.patches(f)
                .reshape(2, -1, 8, 8)
                .transpose(0, 1, 3, 2)
                .reshape(2, -1, 64)
            )
            residual += x.transpose(0, 2, 1) @ x
        state += gram
        np.save(here / f"training{case}.npy", frames)
    modes = np.linalg.eigh(state)[1][:, :, ::-1]
    basis = np.concatenate([np.ones((2, 64, 1)) / 8, modes[:, :, :63]], axis=2)
    np.save(here / "modes.npy", np.linalg.qr(basis)[0])
    np.save(here / "gram.npy", residual)
    print(f"Computing the {reference_end} s reference", flush=True)
    np.save(
        here / "full.npy",
        np.stack([q[0] for q, _ in d.trajectory(512, 15.0, 4000.0, reference_end)]),
    )


def operators(gram, modes, npoints, dim):
    if not 1 <= dim <= npoints <= 64:
        raise ValueError("invalid sample count or collateral dimension")
    joint = np.sum(gram / np.trace(gram, axis1=1, axis2=2)[:, None, None], axis=0)
    U = np.linalg.eigh(joint)[1][:, ::-1]
    idx = np.sort(
        qr(U[:, :npoints].T, pivoting=True, mode="economic")[2][:npoints]
    ).astype(np.int32)
    W = U[:, :dim]
    lift = W @ np.linalg.pinv(W[idx])
    proj = np.ascontiguousarray(lift.T @ modes)
    return idx, proj


if __name__ == "__main__":
    prepare()
