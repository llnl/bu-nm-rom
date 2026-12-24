"""Interleave warm solves across the full coarse-DG mesh menu and qualifying POD meshes."""

import argparse
import json
import random
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmark_quadrants import field_errors
from closing_mesh_study import AUDIT, CASE, CONTROL
from fine_mesh_study import key
from threadpoolctl import threadpool_limits
from two_rate_study import ARCHIVE, DEFAULT_CACHE, POD, RESULTS, reference, run

AE_DATA = RESULTS / "two-rate-ae-comparators.json"
FINE = RESULTS / "two-rate-fine-mesh.json"
TIMES = RESULTS / "two-rate-gate-timings.json"
TARGET_TIMES = RESULTS / "two-rate-target-timings.json"
AE = "DEIM|high+pod2|264|288"


def ident(s):
    method, n, t = key(s)
    return f"{method}||{n}|{t}"


def inputs():
    old = json.loads(ARCHIVE.read_text())
    cases = old["cohort"]
    data = {}
    for s in [*old["settings"], *json.loads(FINE.read_text())["settings"]]:
        if s.get("eligible", True):
            data[ident(s)] = {k: s[k] for k in ("method", "mesh", "steps", "cases")}
    groups = {}
    for r in json.loads(AUDIT.read_text())["settings_by_case"]:
        g = groups.setdefault(ident(r), {k: r[k] for k in ("method", "mesh", "steps")})
        per_case = g.setdefault("cases", {})
        if r["case"] in per_case:
            raise ValueError("Duplicate mesh audit for the same shock")
        per_case[r["case"]] = r
    for label, s in groups.items():
        if set(s["cases"]) != set(cases):
            raise ValueError("Incomplete audit")
        if all(
            "failure" not in r
            and r["observations"] == s["steps"] + 1
            and r["peak_ringing"] < 0.02
            and min(r["min_density_pressure"]) > 0
            and r["balance_defect"] <= 1e-10
            and np.mean(r["field_errors"]) <= 0.05
            for r in s["cases"].values()
        ):
            if label in data:
                for c in cases:
                    np.testing.assert_allclose(
                        s["cases"][c]["field_errors"],
                        data[label]["cases"][c]["field_errors"],
                        atol=5e-13,
                        rtol=2e-10,
                    )
            data[label] = s
        elif label in data:
            raise ValueError(f"Previously eligible setting failed re-audit: {label}")
    return cases, data


# Run the frozen research AE in its own interpreter so it cannot shadow the packaged DG modules.
AE_WORKER = """
import json, sys
from time import perf_counter
from threadpoolctl import threadpool_limits
import numpy as np
from benchmark_gappy_flux import run
from benchmark_quadrants import field_errors
from expanded_indicator_cases import reference
with threadpool_limits(1):
    for line in sys.stdin:
        case,check=json.loads(line)
        start=perf_counter()
        fields=run(("DEIM/high+pod2","both",264,288),case)
        sec=perf_counter()-start
        if fields.shape!=(25,512,512,4): raise ValueError("AE output mismatch")
        error=float(100*np.mean(field_errors(fields[-1],reference(case)[2]))) if check else None
        del fields
        print(json.dumps([sec,error]),flush=True)
"""


@contextmanager
def ae_control(source):
    if source is None:
        yield None
        return
    with subprocess.Popen(
        [sys.executable, "-u", "-c", AE_WORKER],
        cwd=source,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:

        def measure(case, check):
            proc.stdin.write(json.dumps([case, check]) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Frozen AE worker stopped")
            return json.loads(line)

        try:
            yield measure
        finally:
            proc.stdin.close()


def benchmark(cache, source, focus, repeats):
    cases, specs = inputs()
    if focus:
        cases = [CASE]
        specs = {
            k: s
            for k, s in specs.items()
            if k == ident(CONTROL)
            or (
                s["method"] == POD
                and s["mesh"] in (186, 192, 198)
                and s["steps"] in (216, 240)
            )
        }
        path = TARGET_TIMES
    else:
        path = (
            TIMES
            if source is not None
            else RESULTS.parent / "runs" / "two-rate-pod-dg-retimings.json"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
    refs = {c: reference(c, cache)[0] for c in cases}
    ae_scores = json.loads(AE_DATA.read_text())["settings"][AE]["cases"]
    labels = sorted(specs)
    if source is not None:
        labels.append(AE)
    samples = {label: {c: [] for c in cases} for label in labels}
    with ae_control(source) as ae:

        def measure(label, c, check):
            if label == AE:
                elapsed, error = ae(c, check)
                if check:
                    np.testing.assert_allclose(
                        error, ae_scores[c]["error_pct"], rtol=2e-9, atol=1e-9
                    )
                return elapsed
            s = specs[label]
            start = perf_counter()
            q = run(c, s)
            elapsed = perf_counter() - start
            if q.shape != (25, 512, 512, 4):
                raise ValueError("Incorrect output schedule")
            if check:
                np.testing.assert_allclose(
                    field_errors(q[-1], refs[c]),
                    s["cases"][c]["field_errors"],
                    rtol=2e-10,
                    atol=5e-13,
                )
            return elapsed

        for label in labels:
            measure(label, cases[0], True)
        for b in range(repeats):
            rng = random.Random((36721 if focus else 96172) + b)
            order = cases.copy()
            rng.shuffle(order)
            for c in order:
                block = labels.copy()
                rng.shuffle(block)
                for label in block:
                    samples[label][c].append(measure(label, c, b == 0))
            print(path.name, "block", b + 1, "of", repeats, flush=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(
        json.dumps(
            {"cases": cases, "blocks": repeats, "times": samples},
            indent=1,
            allow_nan=False,
        )
        + "\n"
    )
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", choices=("full", "target"))
    p.add_argument("--reference-dir", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--repeats", type=int)
    p.add_argument(
        "--ae-study-dir",
        type=Path,
        help="Original gappy-flux experiment checkout for the frozen AE timing control",
    )
    args = p.parse_args()
    focus = args.panel == "target"
    blocks = args.repeats if args.repeats is not None else (9 if focus else 3)
    if blocks < 3 or (focus and args.ae_study_dir):
        p.error("Invalid timing panel or repeat count")
    with threadpool_limits(1):
        benchmark(args.reference_dir, args.ae_study_dir, focus, blocks)
