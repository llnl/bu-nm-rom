"""Refine two-rate POD/DG on the eight archived shocks and retime its three DG targets."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmark_quadrants import field_errors
from euler2d import GAMMA, solve
from numba import njit
from threadpoolctl import threadpool_limits
from two_rate_pod import project_outputs
from two_rate_study import (
    ARCHIVE,
    DEFAULT_CACHE,
    DG,
    POD,
    ROOT,
    density_lines,
    initial,
    reference,
    run,
)

WORK = ROOT / "runs" / "two-rate-finer"
MESHES = (270, 276, 282, 288, 294, 300, 306, 312)
STEPS = (192, 288, 384, 576)
CONTROLS = (252, 258, 264)


def setting(method, mesh, steps):
    return {"method": method, "mesh": mesh, "steps": steps}


def screen_case(case, cache):
    final, _ = reference(case, cache)
    rows = []
    for n in MESHES:
        for steps in STEPS:
            spec = setting(POD, n, steps)
            try:
                history = run(case, spec, frames=2)
                errors = np.asarray(field_errors(history[-1], final))
                errors = errors.tolist() if np.isfinite(errors).all() else None
            except ValueError as exc:
                if str(exc) != "Inadmissible Euler flux trace":
                    raise
                errors = None
            rows.append({**spec, "case": case, "field_errors": errors})
    return rows


def save(name, data):
    dest = WORK / (name + ".json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    tmp.replace(dest)


def dense_lines(case, cache):
    """Sample the same 512² SSPRK2 trajectory at every step, including odd steps."""
    final, even = reference(case, cache)
    path = WORK / (case + "-dense-tv.npy")
    if not path.exists():
        rows = []

        def collect(t, q, defect):
            rho = q[..., 0].reshape(128, 4, 128, 4).mean(axis=(1, 3))
            rows.append(density_lines(rho))

        history, budget = solve(
            initial(case, 512), None, 1, 1152, 2, 0.25, observe=collect
        )
        np.testing.assert_allclose(history[-1], final, atol=1e-12, rtol=0)
        if abs(budget).max() > 1e-10:
            raise ValueError("Reference lost conservation")
        lines = np.asarray(rows)
        np.testing.assert_allclose(lines[::2], even, atol=1e-12, rtol=0)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, lines)
        tmp.replace(path)
    lines = np.load(path)
    np.testing.assert_allclose(lines[::2], even, atol=1e-12, rtol=0)
    return lines


def build_dense(case, cache):
    dense_lines(case, cache)
    return case


def screened_settings(rows, data):
    """Keep meshes with valid rollouts on all eight shocks and lower worst error than DG252."""
    limit = next(
        s
        for s in data["settings"]
        if s["method"] == DG and s["mesh"] == 252 and s["steps"] == 288
    )
    ceiling = max(np.mean(r["field_errors"]) for r in limit["cases"].values())
    selected = [setting(DG, n, 288) for n in CONTROLS]
    for n in MESHES:
        for t in STEPS:
            subset = [r for r in rows if (r["mesh"], r["steps"]) == (n, t)]
            if (
                len(subset) == len(data["cohort"])
                and {r["case"] for r in subset} == set(data["cohort"])
                and all(r["field_errors"] is not None for r in subset)
                and max(np.mean(r["field_errors"]) for r in subset) < ceiling
            ):
                selected.append(setting(POD, n, t))
    return selected


@njit(cache=True)
def minima(q):
    rho_min = np.inf
    p_min = np.inf
    for i in range(q.shape[0]):
        for j in range(q.shape[1]):
            r, mx, my, e = q[i, j]
            if not (
                np.isfinite(r)
                and r > 0
                and np.isfinite(mx)
                and np.isfinite(my)
                and np.isfinite(e)
            ):
                raise ValueError("Nonphysical native state")
            pressure = (GAMMA - 1) * (e - 0.5 * (mx * (mx / r) + my * (my / r)))
            if not np.isfinite(pressure):
                raise ValueError("Nonfinite pressure")
            rho_min = min(rho_min, r)
            p_min = min(p_min, pressure)
    return rho_min, p_min


def certify(case, cache, settings):
    final, half = reference(case, cache)
    full = (
        dense_lines(case, cache) if any(s["steps"] == 384 for s in settings) else None
    )
    return [
        audit_setting(case, spec, final, full if spec["steps"] == 384 else half)
        for spec in settings
    ]


def audit_setting(case, spec, final, lines):
    steps = spec["steps"]
    stride, rem = divmod(len(lines) - 1, steps)
    if rem:
        raise ValueError("Diagnostic time grid mismatch")
    peak, peak_step, count = -1.0, -1, 0
    low_r, low_p, balance = np.inf, np.inf, 0.0

    def observe(t, q, mask, defect):
        nonlocal peak, peak_step, count, low_r, low_p, balance
        if t != count:
            raise ValueError("Missed fine step")
        count += 1
        r, p = minima(q)
        low_r, low_p = min(r, low_r), min(p, low_p)
        balance = max(balance, abs(defect).max())
        expected = lines[t * stride]
        rho = project_outputs(q[None], 128)[0, :, :, 0]
        tv = density_lines(rho)
        excess = np.maximum(tv - expected, 0).sum() / max(expected.sum(), 1e-14)
        if excess > peak:
            peak, peak_step = excess, t

    fields = run(case, spec, observer=observe, frames=2)
    if count != steps + 1:
        raise ValueError("Incomplete diagnostics")
    errors = field_errors(fields[-1], final)
    return {
        **spec,
        "case": case,
        "field_errors": errors,
        "peak_ringing": float(peak),
        "peak_step": peak_step,
        "observations": count,
        "balance_defect": float(balance),
        "min_density_pressure": [float(low_r), float(low_p)],
    }


def key(s):
    return s["method"], s["mesh"], s["steps"]


def timed_settings(audits, cases):
    chosen = {}
    for r in audits:
        chosen.setdefault(key(r), []).append(r)
    return [
        setting(*k)
        for k, group in chosen.items()
        if {r["case"] for r in group} == set(cases)
        and all(
            r["peak_ringing"] < 0.02
            and min(r["min_density_pressure"]) > 0
            and r["balance_defect"] <= 1e-10
            for r in group
        )
    ]


def time_blocks(cases, settings, audits, repeats, cache):
    # Serialize elapsed-time measurements. Randomize shock order and method order within shock.
    refs = {c: reference(c, cache)[0] for c in cases}
    targets = {(key(r), r["case"]): r["field_errors"] for r in audits}
    for s in settings:
        run(cases[0], s)
    rows = []
    for block in range(repeats):
        rng = np.random.default_rng(88301 + block)
        for c in rng.permutation(cases).tolist():
            for ix in rng.permutation(len(settings)):
                s = settings[ix]
                start = perf_counter()
                fields = run(c, s)
                elapsed = perf_counter() - start
                if block == 0:
                    if fields.shape != (25, 512, 512, 4):
                        raise ValueError("Incorrect timing workload")
                    np.testing.assert_allclose(
                        field_errors(fields[-1], refs[c]),
                        targets[key(s), c],
                        rtol=2e-10,
                        atol=5e-13,
                    )
                del fields
                rows.append({**s, "case": c, "block": block, "seconds": elapsed})
        save("timings", rows)
        print("Timed block", block + 1, "of", repeats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("screen", "references", "audit", "time"))
    p.add_argument("--reference-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    data = json.loads(ARCHIVE.read_text())
    cases = data["cohort"]
    WORK.mkdir(exist_ok=True, parents=True)
    if args.stage == "time":
        if args.repeats < 3:
            p.error("Use at least three timing blocks")
        audits = json.loads((WORK / "audit.json").read_text())
        time_blocks(
            cases,
            timed_settings(audits, cases),
            audits,
            args.repeats,
            args.reference_dir,
        )
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.stage == "references":
            for case in pool.map(partial(build_dense, cache=args.reference_dir), cases):
                print(case, "verified dense reference diagnostics", flush=True)
            return
        if args.stage == "audit":
            settings = screened_settings(
                json.loads((WORK / "screen.json").read_text()), data
            )
            operation = partial(certify, cache=args.reference_dir, settings=settings)
        else:
            operation = partial(screen_case, cache=args.reference_dir)
        rows = []
        for records in pool.map(operation, cases):
            rows.extend(records)
            print(records[0]["case"], args.stage, len(records), flush=True)
        save(args.stage, rows)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
