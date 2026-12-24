"""Certify the local mesh/time sweep around the 172² DG target on the eight shocks."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np
from euler2d import balance, solve
from fine_mesh_study import audit_setting, setting
from threadpoolctl import threadpool_limits
from two_rate_study import (
    ARCHIVE,
    DEFAULT_CACHE,
    DG,
    POD,
    RESULTS,
    density_lines,
    initial,
    reference,
)

MESHES = (174, 180, 186, 192, 198, 204)
STEPS = (192, 216, 240, 264, 288)
CASE = "shock_638060"
CONTROL = setting(DG, 172, 192)
AUDIT = RESULTS / "two-rate-closing-audit.json"


def tv(q):
    return density_lines(q[..., 0].reshape(128, 4, 128, 4).mean(axis=(1, 3)))


def synchronized_lines(case, final, even):
    """Probe the unmodified reference with a partial SSPRK2 step to each off-grid time."""
    by_step = defaultdict(set)
    for n in STEPS:
        for i in range(n + 1):
            j, rem = divmod(i * 1152, n)
            by_step[j].add(Fraction(rem, n))
    probed = {}

    def observe(j, q, defect):
        fractions = by_step.get(j, set())
        if not fractions:
            return
        if 0 in fractions:
            probed[j, 0] = tv(q)
            if j % 2 == 0:
                np.testing.assert_allclose(
                    probed[j, 0], even[j // 2], atol=1e-12, rtol=0
                )
        positive = fractions - {0}
        if positive:
            k1, _ = balance(q, 1, 1.0)
            for fraction in positive:
                dt = float(fraction) * 0.25 / 1152
                k2, _ = balance(q + dt * k1, 1, 1.0)
                probed[j, fraction] = tv(q + 0.5 * dt * (k1 + k2))

    h, budget = solve(initial(case, 512), None, 1, 1152, 2, 0.25, observe=observe)
    np.testing.assert_allclose(h[-1], final, atol=1e-12, rtol=0)
    if abs(budget).max() > 1e-10:
        raise ValueError("Reference conservation failure")
    return {
        n: np.stack(
            [probed[i * 1152 // n, Fraction((i * 1152) % n, n)] for i in range(n + 1)]
        )
        for n in STEPS
    }


def audit_case(case, cache):
    final, even = reference(case, cache)
    lines = synchronized_lines(case, final, even)
    specs = [CONTROL] + [setting(POD, n, t) for n in MESHES for t in STEPS]
    rows = []
    for s in specs:
        try:
            row = audit_setting(case, s, final, lines[s["steps"]])
        except ValueError as exc:
            if str(exc) not in (
                "Inadmissible Euler flux trace",
                "Nonphysical native state",
                "Nonfinite pressure",
            ):
                raise
            row = {**s, "case": case, "failure": str(exc)}
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    cohort = json.loads(ARCHIVE.read_text())["cohort"]
    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rows in pool.map(
            partial(audit_case, cache=args.reference_dir),
            [CASE, *[c for c in cohort if c != CASE]],
        ):
            records.extend(rows)
            print(rows[0]["case"], "audited", len(rows), "settings", flush=True)
    AUDIT.write_text(
        json.dumps(
            {"cohort": cohort, "settings_by_case": records}, indent=1, allow_nan=False
        )
        + "\n"
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
