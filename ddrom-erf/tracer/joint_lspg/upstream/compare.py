"""Replay the upstream ERF tracer and selected joint LSPG rows on the same host."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter_ns

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import numba
import numpy as np
import scipy
from threadpoolctl import threadpool_info

PIN = "edf049323246c5d62880e4b270b9c7fe79e55db0"
HASHES = {
    "demo.py": "4be3b661e4fbccd38ac96590790bdf00903617b86b61367ef9148bd71098f394",
    "fast_decode.py": "c11ce609a80906dc42a1eae75e208e640d79f000fce0a7a07466571dcaa353c0",
    "decode.cpp": "19a4881debc8fe2d080b10ecd396d9b39cd5ef8670e99bd6fd89b6d1a300b9f9",
    "../erf_native.py": "6332787713dc25f68c41b125ddc22d4c6c63a877c4748c81d6b57b42482d7057",
    "../parallel.hpp": "9cf6db3ddcc8a299fda495752911af28305f1295d99f65948aa625aec1cead06",
    "wide_pod_12.npy": "368f52120056808ecc20dc21b3587d1448ea124d95583d4a827cee34f0fb51b7",
}
SEED = 24017
# Archived single-plume ERF and two scale-up CSR final errors.
ARCHIVED = {"single": 0.018981679876014068, "eight": 0.009599742330742305,
            "long": 0.038332881001982254}
COMMON = ("fine-fourier", "lspg-pod-b8-r12-direct")
PICKS = {
    "single": ("coarse-n20-dt1-p1", "coarse-n60-dt1-p1", "coarse-n63-dt1-p3",
               "lspg-pod-b8-r6-top16-r8-zero", "lspg-pod-b4-r12-top8-r32-fused"),
    "eight": ("coarse-n64-dt1-p1", "coarse-n192-dt1-p1", "coarse-n255-dt1-p3",
              "lspg-pod-b16-r8-fused", "lspg-pod-b8-r8-top16-r21-local",
              "lspg-pod-b4-r12-top8-r36-local"),
    "long": ("coarse-n128-dt1-p1", "coarse-n255-dt1-p3",
             "lspg-pod-b8-r8-top16-r12-fused", "lspg-pod-b4-r12-top8-r25-direct"),
}


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def upstream(case, modes, rank, engine):
    """Project once. Carry coefficients through every 80-step block without feedback."""
    from demo import TracerROM, STEPS
    from fast_decode import make_decoder
    model = TracerROM(modes, rank, case.n)
    decode = model.reconstruct
    if engine.startswith("cpp"):
        decode, backend = make_decoder(model, parallel=False)
        if backend != "serial C++":
            raise RuntimeError("C++ build failed, cannot time a NumPy fallback as C++")
    if case.steps == STEPS:
        if engine == "numpy":
            return model.predict
        return lambda x: decode(model.advance(model.project(x)))
    if case.steps % STEPS or STEPS % case.stride:
        raise ValueError("The legacy step map must tile the output schedule")

    def run(initial):
        state = model.project(initial)
        out = np.empty((case.frames, case.n, case.n))
        for step in range(0, case.steps, STEPS):
            h = model.advance(state)
            state = h[:, -1].copy()
            start = step // case.stride
            stop = start + STEPS // case.stride + 1
            # Keep each join once. The saved-frame variant skips unused *outputs*.
            skip = int(step != 0)
            keep = slice(skip * case.stride, None, case.stride)
            out[start + skip:stop] = (decode(h[:, keep]) if engine == "cpp-saved"
                                      else decode(h)[keep])
        return out
    return run


def paired(case, entries, stats, rounds, seed):
    rng = random.Random(seed)
    times = {key: [] for key in entries}
    rows = []
    for trial in range(-2, rounds):
        for index, key in enumerate(rng.sample(list(entries), len(entries)), start=1):
            run, initial = entries[key]
            start = perf_counter_ns()
            out = run(initial)
            ns = perf_counter_ns() - start
            del out
            if trial >= 0:
                times[key].append(ns)
                rows.append(dict(case=case, trial=trial + 1, position=index, id=key, ns=ns))
    for row in stats:
        samples = times[row["id"]]
        row.update(median_ms=median(samples) / 1e6, min_ms=min(samples) / 1e6,
                   max_ms=max(samples) / 1e6,
                   speedup=median(times["fine-fourier"]) / median(samples))
    return rows


def compare(case, folder, fit, build, native, relative, rounds, seed):
    from demo import wide_modes
    with (folder / case.name / "points.csv").open() as f:
        study = {row["id"]: row for row in csv.DictReader(f)}
    q = case.field()
    fine = native(case).run(q)
    exact = np.stack([case.field(t=t) for t in case.times])
    initial = {case.n: q}
    entries, stats = {}, []

    def add(key, constructor, n=case.n, check=None):
        if n not in initial:
            initial[n] = case.field(n)
        start = perf_counter_ns()
        run = constructor()
        setup_ms = (perf_counter_ns() - start) / 1e6
        entries[key] = run, initial[n]
        y = run(initial[n])
        if y.shape != fine.shape or y.dtype != np.float64 or not np.isfinite(y).all():
            raise ValueError(f"Invalid field output from {key}")
        if check is not None:
            np.testing.assert_allclose(y, check, rtol=0, atol=2e-12)
        err = relative(y, fine)
        physical = relative(y, exact)
        if key in study:
            np.testing.assert_allclose([err, physical],
                                       [float(study[key][k]) for k in ("fine", "exact")],
                                       rtol=1e-7, atol=2e-11)
        stats.append(dict(case=case.name, id=key, n=n, frames=len(y), setup_ms=setup_ms,
                          fine=err, exact=physical, final_fine=relative(y[-1], fine[-1]),
                          final_exact=relative(y[-1], exact[-1])))
        return y

    for key in COMMON + PICKS[case.name]:
        row = study[key]
        add(key, lambda: build(case, fit, row).run, int(row["n"]))
    for label, modes in [("refit", fit["pod_8_8"][:, 1:]), ("frozen", wide_modes())]:
        for r in ((6, 8, 12, 16, 24) if label == "refit" else (12,)):
            prefix = f"upstream-{label}-r{r}-"
            fields = add(prefix + "numpy", lambda: upstream(case, modes, r, "numpy"))
            if label == "frozen":
                np.testing.assert_allclose(stats[-1]["final_fine"], ARCHIVED[case.name],
                                           rtol=0, atol=2e-11)
            if r == 12:
                engines = ("cpp", "cpp-saved") if case.name == "long" else ("cpp",)
                for engine in engines:
                    add(prefix + engine, lambda: upstream(case, modes, r, engine), check=fields)
            del fields
    del fine, exact
    times = paired(case.name, entries, stats, rounds, seed)
    return stats, times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llnl", required=True, type=Path, help="bu-nm-rom repository root")
    parser.add_argument("--study", type=Path, help="optional alternate study root with replay.py")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--rounds", type=int, default=31)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    base = args.llnl.resolve() / "ddrom-erf/tracer"
    for name, expected in HASHES.items():
        if sha256((base / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from {PIN}")
    sys.path.insert(0, str(base))
    if args.study:
        folder = args.study.resolve()
        sys.path.insert(0, str(folder))
        from replay import CASES, build, fit
        from problem import Case, Native, relative
        fitted = fit()
    else:
        folder = base / "joint_lspg"
        from joint_lspg import CASES, build, fit
        from joint_lspg.problem import Case, Native, relative
        fitted = fit(archived=True)

    # Full-rank control before evaluating any reduced model.
    control = Case("single", 32, 80, 1)
    q = np.random.default_rng(501).normal(size=(32, 32))
    full = Native(control).run(q)
    replayed = upstream(control, fitted["pod_8_8"][:, 1:], 64, "numpy")(q)
    np.testing.assert_allclose(replayed, full, rtol=0, atol=5e-12)
    pools = [{k: d[k] for k in ("internal_api", "num_threads", "version")}
             for d in threadpool_info()]
    if any(d["num_threads"] != 1 for d in pools) or numba.get_num_threads() != 1:
        raise RuntimeError("Single-threaded math libraries required")
    meta = dict(upstream=PIN, sha256=HASHES, python=platform.python_version(),
                platform=platform.platform(), processor=platform.processor(),
                numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                pools=pools, seed=SEED, rounds=args.rounds, warmups=2,
                full_rank_relative=relative(replayed, full),
                full_rank_max_abs=float(np.max(np.abs(replayed - full))),
                modes_sha256=sha256(fitted["pod_8_8"].astype("<f8").tobytes()).hexdigest())
    (args.out / "provenance.json").write_text(json.dumps(meta, indent=2) + "\n")
    results, timings = [], []
    for i, name in enumerate(PICKS):
        print(f"Timing {name}", flush=True)
        rows, times = compare(CASES[name], folder / "results", fitted, build,
                              Native, relative, args.rounds, SEED + i)
        results.extend(rows)
        timings.extend(times)
        save(args.out / "matched.csv", results)
        save(args.out / "timings.csv", timings)
        for r in rows:
            print(f"{r['id']:40s} {r['median_ms']:8.3f} ms "
                  f"{r['fine']*100:7.4f}% {r['exact']*100:7.4f}%", flush=True)


if __name__ == "__main__":
    main()
