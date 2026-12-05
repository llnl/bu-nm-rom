"""Optional independent regeneration of the two pre-contact restart states."""

import numpy as np
from branch import model, seed, solve
from twist import fixed


def initial(reduced):
    m = model(reduced)
    q, t = seed(m, 0.04)
    q, t, _, _ = solve(m, q, t, 0.04)
    m.fixed = np.r_[m.fixed, m.nd - 1]
    history = []
    for a in np.arange(26, 89) / 100:
        if len(history) > 1:
            q = 2 * q - history[-2]
        q, *_ = fixed(m, q, a, enabled=False)
        history.append(q)
    return history[-2:]


if __name__ == "__main__":
    np.savez_compressed("start.npz", full_q=initial(False), sampled_q=initial(True))
