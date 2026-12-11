"""Search for negative curvature of the constrained full-order tangent."""

import json
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import eigsh
from continuum import Mesh, trial, STEPS, ROOT


def check(n):
    g = Mesh(1, 1, n)
    _, T, _ = trial(g, False)
    data = dict(np.load(ROOT / f"fem{n}.npz"))
    results = []
    for i, t in enumerate(STEPS[:17]):
        D = (g.C[data["l"][i] > 1e-8] @ T).tocsr()
        # Each active gap ties two independent horizontal coordinates.
        assert np.all(np.diff(D.indptr) == 2)
        ij = D.indices.reshape(-1, 2)
        keep = np.ones(T.shape[1], bool)
        keep[ij[:, 1]] = False
        row = np.arange(len(keep))
        col = row.copy()
        col[ij[:, 1]] = ij[:, 0]
        N = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(len(row), len(row)))[
            :, keep
        ]
        assert (D @ N).nnz == 0
        Q = T @ N
        A = Q.T @ (g.eval(data["u"][i])[2] @ Q)
        # Shift below the soft modes. A negative Rayleigh quotient is sufficient
        # evidence of instability. A positive search result is not a certificate.
        eig, vec = eigsh(
            A,
            k=1,
            sigma=-0.12,
            which="LM",
            tol=1e-9,
            v0=np.random.default_rng(45).normal(size=A.shape[0]),
        )
        v = vec[:, 0]
        assert np.linalg.norm(A @ v - eig[0] * v) < 1e-7
        row = dict(
            strain=float(t),
            rayleigh=float(v @ (A @ v)),
            norms=np.linalg.norm((Q @ v).reshape(-1, 3), axis=0).tolist(),
        )
        print(n, i, row, flush=True)
        results.append(row)
    (ROOT / f"stability{n}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    check(10)
    check(4)
