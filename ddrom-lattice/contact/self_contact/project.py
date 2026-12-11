"""Project strut blocks locally, keeping the flexible diaphragm in nodal form."""

import numpy as np
from solid import Scatter


class Assembly:
    def __init__(self, g, T):
        p = np.arange(g.plate.size * 3)
        self.p = p
        self.scatter = None
        self.blocks = []
        self.shape = (T.shape[1],) * 2
        rows = []
        cols = []
        for ids, sign in g.parts:
            i = (3 * ids[g.inner, None] + np.arange(3)).ravel()
            j = (3 * ids[g.ends, None] + np.arange(3)).ravel()
            j = j[j < len(p)]
            dofs = np.unique(T[i].indices)
            local = T[i][:, dofs].toarray()
            self.blocks.append((i, j, dofs, local, np.searchsorted(dofs, j)))
            rows.append(np.repeat(dofs, len(dofs)))
            cols.append(np.tile(dofs, len(dofs)))
        self.i = np.concatenate(rows)
        self.j = np.concatenate(cols)

    def __call__(self, K):
        p = self.p
        edge = K[: len(p), : len(p)].tocoo()
        values = []
        for i, j, dofs, Q, indices in self.blocks:
            Ki = K[i]
            B = Q.T @ (Ki[:, i] @ Q)
            U = Ki[:, j].T @ Q
            B[indices, :] += U
            B[:, indices] += U.T
            values.append(B.ravel())
        if self.scatter is None:
            self.scatter = Scatter(
                np.r_[edge.row, self.i], np.r_[edge.col, self.j], self.shape[0]
            )
        return self.scatter(np.concatenate([edge.data, *values])).tocsc()
