import numpy as np

from branch import inv
from contact import D, gradient, search
from rod import centerline


def fixed(m, q, turn, lam=0.0, enabled=True, verbose=False):
    q = q.copy()
    q[-1] = turn * (2 * np.pi)
    history = []
    for it in range(60):
        val, R, A = m.assemble(q, m.force, np.zeros(3))
        y = m.recover(q)
        if not np.all(np.isfinite(y)) or abs(y[:, 1]).max() >= np.pi / 2:
            raise RuntimeError("Elevation chart exceeded. Reduce load increment.")
        x = centerline(y)
        hit = search(x) if enabled else None
        torque = R[-1]
        phase = R[m.mid + 1]
        R[m.fixed] = 0.0
        new = 0.0
        err = abs(R).max()
        if hit is not None and (lam > 0 or hit[2] < D):
            loc, n, d = hit
            g = gradient(m, y, loc, n)
            g[m.fixed] = 0.0
            err = max(abs(R - lam * g).max(), abs(d - D))
            z = inv(m, A, np.column_stack((-R, g)))
            new = max(0.0, (D - d - g @ z[:, 0]) / (g @ z[:, 1]))
            dq = z[:, 0] + new * z[:, 1]
        else:
            dq = inv(m, A, -R)
        if verbose:
            print(it, err, torque, lam, new, hit and hit[2], flush=True)
        if err < 1.0e-9:
            return q, lam, it, torque, phase, x
        if new > 0:
            dvec = np.r_[dq, new - lam]
            pred = np.r_[q + dq, new]
            if history:
                diff = np.array([z - dvec for z, _ in history])
                gram = diff @ diff.T
                c = np.linalg.solve(
                    gram + np.eye(len(diff)) * max(1.0e-30, 1.0e-13 * gram.trace()),
                    -diff @ dvec,
                )
                adjusted = pred + c @ np.array([v - pred for _, v in history])
            else:
                adjusted = pred
            history.append((dvec, pred))
            history = history[-8:]
            q = adjusted[:-1]
            lam = max(0.0, adjusted[-1])
        else:
            q += dq
            lam = 0.0
            history = []
    raise RuntimeError(err)
