"""Compare interpolation rules at fixed state basis, adaptivity and flux cutoff."""

import json
import numpy as np
from scipy.linalg import qr
from adaptive import Adaptive
from adaptive_train import train_smooth
from reduced import operators
from run import errors, VORTICES, STEPS
from vortex import initial, output, ROOT
from verify_scale import build_full, full_solve


def sampler(U, k, method):
    rank = k if method != "oversampled" else k - 4
    U = U[:, :rank]
    if method == "DEIM":
        ids = [int(np.argmax(abs(U[:, 0])))]
        for j in range(1, rank):
            residual = U[:, j] - U[:, :j] @ np.linalg.solve(U[ids, :j], U[ids, j])
            ids.append(int(np.argmax(abs(residual))))
    else:
        ids = list(qr(U.T, pivoting=True, mode="economic")[2][:rank])
        while len(ids) < k:
            # Add the row with the largest predictive variance (D-optimal greedy).
            G = U[ids].T @ U[ids]
            gain = np.einsum("ij,ji->i", U, np.linalg.solve(G, U.T))
            gain[ids] = -np.inf
            ids.append(int(np.argmax(gain)))
    return np.sort(ids), U @ np.linalg.pinv(U[np.sort(ids)])


def main():
    V, U = train_smooth()
    q = initial(256, VORTICES)
    f = build_full()
    ref = output(full_solve(q, STEPS, f))
    results = []
    for k in [20, 24, 28, 32]:
        m = Adaptive(V, U, k=k)
        for method in ["QDEIM", "DEIM", "oversampled"]:
            ids, P = sampler(U, k, method)
            # Build the complete lift, including the fitted values at sampled sites
            # in the overdetermined case. Use the identity-row operator as a map.
            order = np.arange(64, dtype=np.int32)
            blocks, lift, edges = operators(m.basis, order, np.empty((64, 0)))
            m.idx = np.r_[ids, np.setdiff1d(order, ids)].astype(np.int32)
            m.lift = np.ascontiguousarray(
                (P.T @ lift.reshape(4, 64, 96)).reshape(4 * k, 96)
            )
            result = m.solve(q, STEPS, False)[-1]
            err = errors(output(result), ref)
            results.append(dict(method=method, samples=k, errors=err))
            print(results[-1], flush=True)
    (ROOT / "adaptive_sampling.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
