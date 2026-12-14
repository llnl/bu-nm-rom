"""Predict successive bottom-row instabilities from a small coupon displacement increment."""

import json
import numpy as np
from finite import mesh
from simulate import HALF_HEIGHT, PITCH, ipc
from volume_pod import ROOT


def row_modes(x, T, stop, *, coupon="lift6"):
    """Extract a bottom-row roll from a smaller coupon and center it on each interior row."""
    if coupon not in ("coupon6", "lift6"):
        raise ValueError("The roll predictor needs a 6 by 6 training trajectory")
    path = ROOT / coupon
    if stop is None:
        raise ValueError("Supply the final included 6 by 6 training strain")
    src = mesh(6)[0]
    y0 = 2 * PITCH
    if (ROOT / "motion.npz").exists():
        with np.load(ROOT / "motion.npz") as file:
            delta = file["row"]
    else:
        states = json.loads((path / "history.json").read_text())["states"]
        # Follow the first complete row in from the free edge.
        probe = (src[:, 2] < 1e-9) & np.isclose(src[:, 1], y0)
        prev = None
        for j, b in enumerate(states):
            if b["strain"] > stop:
                break
            u = np.load(path / f"u{j:03d}.npy")
            if (
                prev is not None
                and np.mean(u[probe, 1] - prev[probe, 1]) < -0.25 * PITCH
            ):
                break
            prev = u
        else:
            raise ValueError("Missing interior row roll on the 6 pitch coupon")
        if b["strain"] > stop:
            raise ValueError("Train past the first interior row roll")
        delta = u - prev
    index = {tuple(p): i for i, p in enumerate(np.round(src, 10))}
    modes = []
    for center in np.arange(1, 4) * PITCH:
        region = (abs(x[:, 1] - center) < PITCH - 1e-8) & (
            x[:, 2] < 4 * HALF_HEIGHT - 1e-8
        )
        local = x[region].copy()
        local[:, 0] -= PITCH
        signs = np.where(local[:, 0] < 0, -x[region, 0] / PITCH, 1.0)
        local[:, 0] = abs(local[:, 0])
        local[:, 1] += y0 - center
        ids = [index[tuple(p)] for p in np.round(local, 10)]
        move = np.zeros_like(x)
        move[region] = delta[ids]
        move[region, 0] *= signs
        taper = np.clip(2 * (1 - abs(x[:, 1] - center) / PITCH), 0, 1)
        taper *= np.clip(2 - x[:, 2] / (2 * HALF_HEIGHT), 0, 1)
        move *= taper[:, None]
        watch = (x[:, 2] < 1e-9) & np.isclose(x[:, 1], center)
        modes.append((center, watch, T @ (T.T @ move.ravel())))
    return modes


def row_predict(m, u, prev, rows, strain, depth):
    if len(rows) < 2 or prev is None or not getattr(m, "row_modes", None):
        return None
    ds = (strain - rows[-1]["strain"]) / (rows[-1]["strain"] - rows[-2]["strain"])
    for center, watch, du in m.row_modes:
        offset = -u.reshape(-1, 3)[watch, 1].mean()
        previous = -prev.reshape(-1, 3)[watch, 1].mean()
        rate = offset - previous
        # Do not extrapolate across a sign reversal during the preceding snap.
        if not (
            0.06 * PITCH < offset < 0.25 * PITCH
            and previous > 0
            and rate > 0
            and offset + min(ds, 1.5) * rate > 0.09 * PITCH
        ):
            continue
        y = (m.x + u.reshape(-1, 3))[m.nodes]
        bound = ipc.compute_collision_free_stepsize(
            m.cm, y, y + du.reshape(-1, 3)[m.nodes]
        )
        alpha = min(0.9, 0.95 * bound)
        if (
            getattr(m, "roll_relax", False)
            and strain - rows[-1]["strain"] >= 0.005
            and alpha < 0.5
        ):
            # The straight chord of the coupon motion closes some tiny gaps
            # at fine welds. Let the row roll along a sequence of CCD-safe
            # steps instead. Stop short of the coupon excursion, release the
            # lateral force and solve the unmodified platen problem.
            force = 0.01 * rows[-1]["load_N"] / 4
            drift = -du.reshape(-1, 3)[watch, 1].mean()
            if drift > 0:
                weights = np.zeros_like(u)
                weights[1::3][watch] = force / watch.sum()
                target = -force * (offset + 0.4 * drift)
                start = m.steps
                try:
                    guess = m.solve(u, depth, m.T, predictor=(m.T.T @ weights, target))
                except (ValueError, RuntimeError):
                    # Fall back to the chord if auxiliary relaxation fails.
                    guess = u
                finally:
                    m.anchor = None
                excursion = -guess.reshape(-1, 3)[watch, 1].mean() - offset
                if excursion > 0 and m.bounds(m.x + guess.reshape(-1, 3))[0].min() > 0:
                    ratio = float(excursion / drift)
                    m.profile.setdefault("row_predictions", []).append(
                        [strain, float(center), ratio, m.steps - start]
                    )
                    print(
                        "relaxed prediction",
                        strain,
                        center,
                        ratio,
                        m.steps - start,
                        flush=True,
                    )
                    return guess
        while alpha > 0.01:
            guess = u + alpha * du
            if (
                np.isfinite(m.energy(guess, depth))
                and m.bounds(m.x + guess.reshape(-1, 3))[0].min() > 0
            ):
                m.profile.setdefault("row_predictions", []).append(
                    [strain, float(center), float(alpha)]
                )
                print("roll predictor", strain, center, alpha, flush=True)
                return guess
            alpha *= 0.5
    return None
