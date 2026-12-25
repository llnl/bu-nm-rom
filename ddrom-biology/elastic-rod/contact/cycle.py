"""Sixteen-turn load and release with a unilateral contact constraint."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solveh_banded

from contact import gradient, search
from rod import centerline, fields, strains
from setup_rod import D, model

LOADS = (
    np.r_[
        np.arange(5, 91, 5),
        np.arange(91, 101),
        np.arange(98, 87, -2),
        np.arange(80, -1, -10),
    ]
    / 100
)
PEAK = int(LOADS.argmax())


def solve(m, q, lam, enabled=True):
    history = []
    for it in range(80):
        E, R, K = m.assemble(q, np.zeros((len(m.w), 3)), np.zeros(3))
        y = m.recover(q)
        x = centerline(y)
        hit = search(x) if enabled else None
        if hit is not None and (hit[2] < D or lam > 0):
            loc, n, d = hit
            g = gradient(m, y, loc, n)
            # Two banded solves give the free correction and normal compliance.
            z = solveh_banded(K[:, 3:], np.column_stack((-R[3:], g[3:])), lower=True)
            new = max(0.0, (D - d - g[3:] @ z[:, 0]) / (g[3:] @ z[:, 1]))
            dq = z[:, 0] + new * z[:, 1]
            err = max(abs(R[3:] - lam * g[3:]).max(), abs(d - D))

        else:
            err = abs(R[3:]).max()
            new = 0.0
            dq = solveh_banded(K[:, 3:], -R[3:], lower=True)
        if err < 1.0e-9 and (not lam or hit is not None):
            return (
                q,
                lam,
                x,
                dict(
                    iterations=it,
                    residual=float(err),
                    reaction=float(lam),
                    closest=hit[0].tolist() if hit is not None else None,
                    distance=float(hit[2]) if hit is not None else None,
                ),
            )
        state = np.r_[q[3:], lam]
        delta = np.r_[dq, new - lam]
        pred = state + delta
        # Mix recent coupled displacement and multiplier corrections as the pair slides.
        if new > 0 and it >= 1:
            if history:
                A = np.array([z - delta for _, z in history])
                gram = A @ A.T
                c = np.linalg.solve(
                    gram + np.eye(len(A)) * max(1.0e-30, 1.0e-13 * gram.trace()),
                    -A @ delta,
                )
                pred += c @ np.array([a + z - pred for a, z in history])
            history.append((state, delta))
            history = history[-4:]
        else:
            history = []
        q[3:] = pred[:-1]
        lam = max(0.0, pred[-1])
    raise RuntimeError(err)


def trajectory(m, enabled=True):
    start = perf_counter()
    q = np.zeros(m.nd)
    lam = 0.0
    states = []
    steps = []
    for j, a in enumerate(LOADS):
        m.drive = a * m.target
        q, lam, x, rec = solve(m, q, lam, enabled)
        if j == PEAK:
            peak = m.recover(q)
        rec["load"] = float(a)
        steps.append(rec)
        states.append(x)
    elapsed = perf_counter() - start
    return np.array(states), peak, dict(seconds=elapsed, steps=steps)


def benchmark(n=3):
    models = {}
    stats = dict(
        basis_sha256=hashlib.sha256(
            np.load("frozen.npz")["basis"].tobytes()
        ).hexdigest(),
        diameter=D,
    )
    for key in ["full", "sampled"]:
        t = perf_counter()
        m = model(key == "sampled")
        models[key] = m
        stats[key] = dict(
            setup=perf_counter() - t, unknowns=m.nd - 3, points=len(m.w), times=[]
        )
    states = {}
    for i in range(n):
        for k in (["full", "sampled"] if i % 2 == 0 else ["sampled", "full"]):
            x, y, r = trajectory(models[k])
            if k in states:
                np.testing.assert_allclose(x, states[k], rtol=1.0e-9, atol=1.0e-10)
            states[k] = x
            states[k + "_peak"] = y
            stats[k]["times"].append(r["seconds"])
            stats[k]["steps"] = r["steps"]
            print(
                i,
                k,
                r["seconds"],
                sum(z["iterations"] for z in r["steps"]),
                r["steps"][PEAK],
                flush=True,
            )
    rest = models["full"].rest
    x0 = centerline(rest)
    states["rest"] = x0
    states["loads"] = LOADS
    states["free"] = trajectory(models["full"], False)[0]
    for k in models:
        stats[k]["median"] = float(np.median(stats[k]["times"]))
        stats[k]["active"] = [
            j + 1 for j, r in enumerate(stats[k]["steps"]) if r["reaction"] > 1.0e-8
        ]
        stats[k]["max_residual"] = max(r["residual"] for r in stats[k]["steps"])
    stats["speedup"] = stats["full"]["median"] / stats["sampled"]["median"]
    a = states["full"]
    b = states["sampled"]
    stats["max_motion"] = float(np.linalg.norm(a[PEAK] - x0, axis=1).max())
    stats["errors"] = [
        float(np.linalg.norm(u - v) / np.linalg.norm(u - x0))
        for u, v in zip(a[:-1], b[:-1])
    ]
    stats["peak_error"] = stats["errors"][PEAK]
    stats["peak_local_error"] = float(np.linalg.norm(a[PEAK] - b[PEAK], axis=1).max())
    stats["reaction_error"] = abs(
        stats["sampled"]["steps"][PEAK]["reaction"]
        / stats["full"]["steps"][PEAK]["reaction"]
        - 1
    )
    stats["strain_error"] = float(
        np.linalg.norm(
            strains(fields(states["full_peak"]))
            - strains(fields(states["sampled_peak"]))
        )
        / np.linalg.norm(strains(fields(states["full_peak"])) - strains(fields(rest)))
    )
    print(
        {k: v for k, v in stats.items() if k not in ("errors", "full", "sampled")},
        flush=True,
    )
    np.savez_compressed("cycle.npz", **states)
    Path("cycle.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    benchmark()
