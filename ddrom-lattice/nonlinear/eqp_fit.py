"""Fit local quadrature multipliers on the same normalized snapshot matrix."""

import json
from pathlib import Path
import argparse
from scipy.linalg import null_space, eigh
from scipy.optimize import linprog
from time import perf_counter
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from hyper import ROOT, training_matrix
from model import Cell

DEST = ROOT / "eqp"


def vertex(A, d):
    """Find an optimal basic solution of the normalized Yano–Patera LP.

    min sum(w) subject to nonnegativity, |A(w-1)| <= d and
    |mean(w)-1| <= d. Normalized snapshot rows give |A 1| <= 1.
    The uniform starting point achieves the volume lower bound. Walk
    on this optimal face until n independent bounds are tight.
    """
    if not 0 < d < 1 or np.max(abs(A.sum(axis=1))) > 1 + 1e-10:
        raise ValueError("expected normalized force constraints")
    n = A.shape[1]
    X = null_space(np.ones((1, n)))
    G = A.T @ A
    w = np.full(n, 1 - d)
    b = A.sum(axis=1)
    r = -d * b
    act = np.zeros(len(b), bool)
    zero = np.zeros(n, bool)
    for iteration in range(n - 1):
        # Prefer directions that minimally disturb the training moments.
        h = X.T @ G @ X
        v = eigh(h, subset_by_index=[0, 0], check_finite=False)[1][:, 0]
        p = X @ v
        da = A @ p
        best = None
        for sign in [1.0, -1.0]:
            dw = sign * p
            dr = sign * da
            tw = np.where(
                (dw < -1.0e-12) & ~zero, w / np.maximum(-dw, 1.0e-300), np.inf
            )
            tr = (d - np.sign(dr) * r) / np.maximum(abs(dr), 1e-300)
            tr[act | (abs(dr) < 1e-13)] = np.inf
            j, k = tw.argmin(), tr.argmin()
            iszero = tw[j] <= tr[k]
            length = min(tw[j], tr[k])
            score = (iszero, -length if iszero else length)
            if best is None or score > best[0]:
                best = (score, sign * max(0, length), j, k, iszero)
        _, alpha, j, k, iszero = best
        w += alpha * p
        r += alpha * da
        if iszero:
            zero[j] = True
            a = X[j].copy()
        else:
            act[k] = True
            a = A[k] @ X
        if len(a) == 1:
            break
        a[-1] += np.copysign(np.linalg.norm(a), a[-1])
        a /= np.linalg.norm(a)
        X = X[:, :-1] - np.outer(2 * (X @ a), a[:-1])
    w[zero] = 0
    certify(A, w, d, d)
    return w


def refine(A, seed, radius=0.001):
    # Secondary LP on the optimal face. Bound the changes from a feasible NNLS start.
    idx = np.flatnonzero(seed)
    M = A[:, idx]
    b = A.sum(axis=1)
    n = len(seed)
    vol = 1e-5
    x = seed[idx] * (n * (1 - vol) / seed.sum())
    delta = 0.01
    if abs(M @ x - b).max() > delta:
        raise ValueError("seed does not satisfy force bounds")
    active = np.zeros(len(A), dtype=bool)
    best = x.copy()
    t = 0.0
    for k in range(100):
        r = M @ best - b
        rows = np.flatnonzero((abs(r) > (t + 1e-9 if k else 0)) & ~active)
        if len(rows) == 0:
            break
        active[rows[np.argsort(abs(r[rows]))[-48:]]] = True
        AA = np.r_[M[active], -M[active]]
        res = linprog(
            np.r_[np.zeros(len(idx)), 1.0],
            A_ub=np.c_[AA, -np.ones(len(AA))],
            b_ub=np.r_[b[active], -b[active]],
            A_eq=[np.r_[np.ones(len(idx)), 0.0]],
            b_eq=[n * (1 - vol)],
            bounds=[(v * (1 - radius), v * (1 + radius)) for v in x] + [(0, delta)],
            method="highs-ds",
            options={
                "primal_feasibility_tolerance": 1e-10,
                "dual_feasibility_tolerance": 1e-10,
            },
        )
        if not res.success:
            raise RuntimeError(res.message)
        best, t = res.x[:-1], res.x[-1]
    w = np.zeros(n)
    w[idx] = best
    if abs(A @ (w - 1)).max() > t + 2e-9:
        raise ArithmeticError("incomplete minimax constraint generation")
    certify(A, w, delta, vol)
    return w, t


def certify(A, w, delta, volume):
    """The constant-function lower bound is a dual certificate."""
    if (
        not np.isfinite(w).all()
        or w.min() < 0
        or abs(w.mean() - (1 - volume)) > 1e-10
        or np.max(abs(A @ (w - 1))) > delta + 1e-9
    ):
        raise ArithmeticError("LP failed full feasibility or objective check")


def fit_librom(A, driver, cap):
    with TemporaryDirectory() as tmp:
        gt = Path(tmp) / "Gt.bin"
        out = Path(tmp) / "w.bin"
        np.ascontiguousarray(A.T).tofile(gt)
        subprocess.run(
            [
                str(driver.resolve()),
                str(gt),
                str(A.shape[1]),
                str(len(A)),
                "1e-11",
                str(cap),
                str(out),
                "normalize",
            ],
            check=True,
        )
        return np.fromfile(out)


def fit(driver=None, precomputed=None):
    DEST.mkdir(exist_ok=True)
    src = np.load(ROOT / "rule.npz")
    basis = src["face"], src["bubble"]
    A = training_matrix(Cell(), basis)
    rules = {"greedy": src["weights"]}
    start = perf_counter()
    rules["librom"] = fit_librom(A, driver, 204) if driver else np.fromfile(precomputed)
    timings = {"librom": perf_counter() - start if driver else None}
    start = perf_counter()
    rules["lp"] = vertex(A, 0.004)
    timings["lp"] = perf_counter() - start
    start = perf_counter()
    rules["hybrid"], bound = refine(A, rules["librom"])
    timings["hybrid_refit"] = perf_counter() - start
    meta = {}
    for key, w in rules.items():
        if w.shape != (A.shape[1],) or not np.isfinite(w).all() or w.min() < 0:
            raise ValueError(f"invalid {key} weights")
        e = A @ (w - 1)
        meta[key] = dict(
            samples=int(np.count_nonzero(w)),
            max_force_component=float(abs(e).max()),
            relative_l2=float(np.linalg.norm(e) / np.linalg.norm(A.sum(axis=1))),
            volume_error=float(abs(w.mean() - 1)),
        )
    print(meta, flush=True)
    np.savez(DEST / "rules.npz", face=basis[0], bubble=basis[1], **rules)
    (DEST / "training.json").write_text(
        json.dumps(
            dict(rows=len(A), columns=A.shape[1], rules=meta, fit_s=timings), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--driver", type=Path, required=True)
    args = parser.parse_args()
    fit(args.driver)
