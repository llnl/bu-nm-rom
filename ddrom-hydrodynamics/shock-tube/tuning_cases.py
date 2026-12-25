"""Independent local Euler Riemann problems for model selection and transfer tests."""

import numpy as np
from scipy.optimize import brentq

from improve_sod import FAMILIES, WIDTH
from shock_tube import GAMMA, conserved, initial_tube, primitive
from sod_elements import rollout


def riemann_solution(x, time, cut, left, right):
    """Primitive exact solution for positive ideal-gas states without a vacuum."""
    if time == 0:
        return np.where((x < cut)[:, None], left, right)
    g = GAMMA
    beta = (g - 1) / (g + 1)

    def pressure_jump(p, state):
        rho, _u, p0 = state
        if p > p0:
            return (p - p0) * np.sqrt(2 / ((g + 1) * rho * (p + beta * p0)))
        return (
            2 * np.sqrt(g * p0 / rho) / (g - 1) * ((p / p0) ** ((g - 1) / (2 * g)) - 1)
        )

    def residual(p):
        return pressure_jump(p, left) + pressure_jump(p, right) + right[1] - left[1]

    upper = max(left[2], right[2])
    if residual(0) >= 0:
        raise ValueError("Vacuum Riemann problem")
    while residual(upper) < 0:
        upper *= 2
    p = brentq(residual, 0, upper, xtol=1.0e-14)
    u = 0.5 * (left[1] + right[1] + pressure_jump(p, right) - pressure_jump(p, left))
    xi = (x - cut) / time
    out = np.empty((len(x), 3))
    for direction, state, side in [(-1, left, xi < u), (1, right, xi >= u)]:
        rho, u0, p0 = state
        ratio = p / p0
        c = np.sqrt(g * p0 / rho)
        eta = direction * xi
        if ratio > 1:
            boundary = direction * u0 + c * np.sqrt(((g + 1) * ratio + g - 1) / (2 * g))
            star_density = rho * (ratio + beta) / (1 + beta * ratio)
            star = side & (eta < boundary)
            out[side & ~star] = state
        else:
            head = direction * u0 + c
            tail = direction * u + c * ratio ** ((g - 1) / (2 * g))
            star = side & (eta <= tail)
            outside = side & (eta >= head)
            fan = side & ~(star | outside)
            cf = (2 * c + (g - 1) * (eta[fan] - direction * u0)) / (g + 1)
            out[fan] = np.column_stack(
                (
                    rho * (cf / c) ** (2 / (g - 1)),
                    direction * (eta[fan] - cf),
                    p0 * (cf / c) ** (2 * g / (g - 1)),
                )
            )
            out[outside] = state
            star_density = rho * ratio ** (1 / g)
        out[star] = (star_density, u, p)
    return out


def local_cases(seed, per_family):
    """Alternate direction and cycle independently through aligned and unaligned jumps."""
    cells = 4 * WIDTH
    x = (np.arange(cells) + 0.5) / cells
    cases = []
    for index, family in enumerate(FAMILIES):
        rng = np.random.default_rng(seed + index)
        for k in range(per_family):
            pair = primitive(initial_tube(WIDTH, k, rng, family))
            left, right = pair[0], pair[-1]
            face = int(np.flatnonzero(np.any(pair != left, axis=1))[0])
            if k % 4 in (0, 3):
                face = 32 * round(face / 32)
            cut = face / cells
            speed = max(abs(u) + np.sqrt(GAMMA * p / r) for r, u, p in (left, right))
            end = min(0.145, 0.64 * min(cut, 1 - cut) / speed)
            truth = np.stack(
                [
                    riemann_solution(x, t, cut, left, right)
                    for t in np.linspace(0, end, 5)
                ]
            )
            # Shock heating and acceleration can increase the spectral radius
            # above both initial states. Use the same reference CFL for every model.
            speed = float(
                np.max(
                    abs(truth[..., 1]) + np.sqrt(GAMMA * truth[..., 2] / truth[..., 0])
                )
            )
            scale = np.mean(abs(truth[1:]), axis=(0, 1))
            scale[1] = max(
                scale[1],
                0.05 * np.sqrt(GAMMA * truth[1:, :, 2] / truth[1:, :, 0]).mean(),
            )
            cases.append((family, conserved(truth[0]), end, speed, truth[1:], scale))
    return cases


def assess(model, cases, cfls):
    """Measure normalized space-time error per case and CFL, including both directions."""
    groups = model.encode(cases[0][1]).shape[0]
    scores = []
    for family, initial, end, speed, truth, scale in cases:
        for cfl in cfls:
            steps = 4 * max(1, int(np.ceil(end * groups * speed / (4 * cfl))))
            try:
                _, q, b = rollout(model, initial, steps, 5, end)
                if not np.max(np.abs(b)) < 1.0e-10:
                    return None
            except (
                ValueError,
                ZeroDivisionError,
                FloatingPointError,
                OverflowError,
            ) as exc:
                if isinstance(exc, ValueError) and "Inadmissible" not in str(exc):
                    raise
                return None
            score = (abs(primitive(q[1:]) - truth).mean(axis=(0, 1)) / scale).mean()
            if not np.isfinite(score):
                return None
            scores.append(float(score))
    return scores
