"""Use the unloaded tangent and prior equilibria to predict the next load."""

from math import comb
from time import perf_counter

import numpy as np

from hyper import chord, mix


def solve(M, plan, p, depth=6, limit=6):
    plan.cache = None
    hist = [np.zeros(M.nd)]
    seq = []
    steps = []

    def mixer(mem, u, du):
        if len(hist) == 1 and not hasattr(plan, "slope"):
            plan.slope = -du.copy()
        del mem[: max(0, len(mem) - depth + 1)]
        return mix(mem, u, du)

    if hasattr(plan, "slope"):
        del plan.slope
    plan.mixer = mixer
    for i in range(1, 7):
        tick = perf_counter()
        # Extrapolate equilibria at 0,...,i-1. The correction matches
        # the derivative at zero from the first unloaded stiffness solve.
        q = np.zeros(M.nd)
        for j in range(1, i):
            coeff = (-1) ** (i - 1 - j) * comb(i, j)
            if i <= limit:
                coeff -= (-1) ** (i - 1) * i * (-1) ** (j - 1) * comb(i - 1, j) / j
            q += coeff * hist[j]
        if 1 < i <= limit and hasattr(plan, "slope"):
            q += (-1) ** (i - 1) * i * plan.slope
        v, r = chord(M, p * (i / 6), q, plan)
        hist.append(v)
        seq.append(M.local(v))
        r["seconds"] = perf_counter() - tick
        steps.append(r)
    del plan.mixer
    if hasattr(plan, "slope"):
        del plan.slope
    return np.array(seq), dict(steps=steps, seconds=sum(r["seconds"] for r in steps))
