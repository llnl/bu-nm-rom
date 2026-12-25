"""Reproduce the two-rate POD/DG comparison with uniform coarse DG(0)."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_quadrants import field_errors
from euler2d import conserved, primitive, solve
from refine_shocks import rotated_quadrants
from two_rate_pod import project_outputs, solve_two_rate

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ARCHIVE = RESULTS / "two-rate-pod-dg.json"
DEFAULT_CACHE = ROOT / "runs" / "two-rate-dg-references"
POD, DG = "Two-rate POD/DG", "Coarse DG"


def initial(case, side):
    seed = int(case.removeprefix("shock_"))
    rng = np.random.default_rng([seed, 1])
    angle = rng.uniform(-45, 45)
    cx, cy = rng.uniform(0.44, 0.56, 2)
    w = primitive(rotated_quadrants(side, angle, cx, cy))
    labels = np.unique(w.reshape(-1, 4), axis=0, return_inverse=True)[1].reshape(
        side, side
    )
    return conserved(w * rng.uniform(0.88, 1.12, (4, 4))[labels])


def density_lines(rho):
    n = len(rho)
    inner = rho[n // 5 : n - n // 5, n // 5 : n - n // 5]
    return np.concatenate([abs(np.diff(inner, axis=i)).sum(axis=i) for i in (-2, -1)])


def reference(case, cache):
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"{case}.npz"
    q = initial(case, 512)
    signature = hashlib.sha256(q.tobytes()).hexdigest()
    if not path.exists():
        lines = []

        def collect(t, field, _defect):
            if t % 2 == 0:
                lines.append(
                    density_lines(
                        field[..., 0].reshape(128, 4, 128, 4).mean(axis=(1, 3))
                    )
                )

        history, budget = solve(q, None, 1, 1152, 2, 0.25, observe=collect)
        if np.abs(budget).max() > 1e-10:
            raise ValueError("Reference conservation error")
        with NamedTemporaryFile(dir=cache, delete=False) as handle:
            tmp = Path(handle.name)
            try:
                np.savez_compressed(
                    handle, initial=signature, fine=history[-1], lines=lines
                )
                handle.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    with np.load(path) as data:
        if str(data["initial"]) != signature or len(data["lines"]) != 577:
            raise ValueError("Incompatible reference")
        return data["fine"], data["lines"]


def run(case, setting, observer=None, frames=25):
    method, n, steps = setting["method"], setting["mesh"], setting["steps"]
    q = initial(case, n)
    if method == POD:
        options = {"threshold": setting["threshold"]} if "threshold" in setting else {}
        return solve_two_rate(q, steps, frames=frames, observer=observer, **options)
    if method != DG:
        raise ValueError(method)

    def observe(t, field, defect):
        observer(t, field, None, defect)

    fields, _ = solve(
        q,
        None,
        1,
        steps,
        frames,
        0.25,
        euler=True,
        observe=observe if observer else None,
    )
    return project_outputs(fields, 512)


def verify(case, setting, ref):
    final, lines = ref
    peak = 0.0
    stride, remainder = divmod(len(lines) - 1, setting["steps"])
    if remainder:
        raise ValueError("Mismatched time grid")

    def observe(t, q, _mask, defect):
        nonlocal peak
        if (
            not np.isfinite(q).all()
            or primitive(q)[..., [0, 3]].min() <= 0
            or np.abs(defect).max() > 1e-10
        ):
            raise ValueError(f"Positivity or conservation failure at step {t}")
        rho = project_outputs(q[None], 128)[0, ..., 0]
        tv = density_lines(rho)
        r = lines[t * stride]
        peak = max(peak, float(np.maximum(tv - r, 0).sum() / max(r.sum(), 1e-14)))

    result = run(case, setting, observe, 2)
    stored = setting["cases"][case]
    np.testing.assert_allclose(
        field_errors(result[-1], final), stored["field_errors"], rtol=2e-10, atol=5e-13
    )
    np.testing.assert_allclose(peak, stored["peak_ringing"], atol=1e-11, rtol=0)
    if peak >= 0.02:
        raise ValueError(f"Ringing exceeded the limit: {peak:.3%}")


def summarize(data):
    rows = []
    for setting in data["settings"]:
        cases = setting["cases"]
        secs = sum(median(cases[c]["seconds"]) for c in data["cohort"])
        rows.append(
            {
                "method": setting["method"],
                "mesh": setting["mesh"],
                "steps": setting["steps"],
                "error": max(100 * np.mean(x["field_errors"]) for x in cases.values()),
                "ringing": max(100 * x["peak_ringing"] for x in cases.values()),
                "mean_ms": secs * 1000 / len(cases),
                "speedup": sum(data["reference_seconds"].values()) / secs,
            }
        )
    return rows


def front(rows):
    return sorted(
        [
            b
            for b in rows
            if not any(
                a["mean_ms"] <= b["mean_ms"]
                and a["error"] <= b["error"]
                and (a["mean_ms"] < b["mean_ms"] or a["error"] < b["error"])
                for a in rows
            )
        ],
        key=lambda r: r["speedup"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["summary", "verify", "time", "time-reference"]
    )
    parser.add_argument("--reference-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--case", help="One of the eight archived shock IDs")
    parser.add_argument("--mesh", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    data = json.loads(ARCHIVE.read_text())
    if args.stage == "summary":
        rows = summarize(data)
        pod = [r for r in rows if r["method"] == POD]
        coarse = front([r for r in rows if r["method"] == DG])
        misses = [
            b
            for b in coarse
            if not any(
                a["error"] < b["error"] and a["mean_ms"] < b["mean_ms"] for a in pod
            )
        ]
        print(
            f"{len(coarse) - len(misses)}/{len(coarse)} coarse-front points strictly beaten by POD/DG"
        )
        for b in misses:
            print(
                f"Coarse DG retains {b['mesh']}² / {b['steps']}: {b['error']:.4f}%, {b['mean_ms']:.2f} ms"
            )
        for cap in (3, 4, 5):
            for method in (DG, POD):
                r = min(
                    (v for v in rows if v["error"] <= cap and v["method"] == method),
                    key=lambda x: x["mean_ms"],
                )
                print(
                    f"{cap}% {method} {r['mesh']}²/{r['steps']}: {r['mean_ms']:.1f} ms, {r['speedup']:.1f}×"
                )
        return
    cases = [args.case] if args.case else data["cohort"]
    settings = [
        s
        for s in data["settings"]
        if args.mesh in (None, s["mesh"]) and args.steps in (None, s["steps"])
    ]
    if not settings or not set(cases) <= set(data["cohort"]) or args.repeats < 1:
        parser.error("Unknown setting or case, or invalid repeat count")
    if args.stage == "time-reference":
        # Compile the reference solver even when all reference files are cached.
        solve(initial(cases[0], 24), None, 1, 48, 2, 0.25)
        for c in cases:
            final, _ = reference(c, args.reference_dir)
            for j in range(args.repeats):
                start = perf_counter()
                fields, budget = solve(initial(c, 512), None, 1, 1152, 25, 0.25)
                elapsed = perf_counter() - start
                np.testing.assert_allclose(fields[-1], final, atol=1e-12, rtol=0)
                if np.abs(budget).max() > 1e-10:
                    raise ValueError("Reference conservation error")
                print(
                    json.dumps(
                        {"method": "512 DG", "case": c, "repeat": j, "seconds": elapsed}
                    ),
                    flush=True,
                )
                del fields
        return
    if args.stage == "verify":
        for c in cases:
            ref = reference(c, args.reference_dir)
            for s in settings:
                verify(c, s, ref)
            print(f"{c}: verified {len(settings)} settings", flush=True)
        return
    # Warm each family then interleave settings and shocks in each measured block.
    jobs = [(s, c) for s in settings for c in cases]
    for method in {s["method"] for s in settings}:
        run(cases[0], next(s for s in settings if s["method"] == method))
    for j in range(args.repeats):
        for ix in np.random.default_rng(7731 + j).permutation(len(jobs)):
            s, c = jobs[ix]
            start = perf_counter()
            run(c, s)
            seconds = perf_counter() - start
            print(
                json.dumps(
                    {
                        "method": s["method"],
                        "mesh": s["mesh"],
                        "steps": s["steps"],
                        "case": c,
                        "repeat": j,
                        "seconds": seconds,
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
