"""Repeat large-grid comparisons with fused full-order RK and preallocated buffers."""

import ctypes as ct
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from adaptive_train import train_smooth
from adaptive import Adaptive
from scale_adaptive import layout
from vortex import (
    ROOT,
    WIND,
    DT,
    DX,
    SOUND,
    GAMMA,
    output,
    initial,
    gold,
    BETA,
)
from run import STEPS, errors


def build_full():
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "fused.dylib"
        subprocess.run(
            [
                "clang++",
                "-DPARALLEL",
                "-std=c++17",
                "-O3",
                "-ffp-contract=fast",
                "-dynamiclib",
                str(ROOT / "sample.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        f = ct.CDLL(str(lib)).full_step
    a = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    f.argtypes = [ct.c_int, a, a, a] + [ct.c_double] * 4 + [a, ct.c_double]
    f.restype = None
    return f


def full_solve(q, steps, kernel):
    n = q.shape[-1]
    if q.shape != (3, n, n) or n not in (48, 256, 512, 1024, 2048):
        raise ValueError("Unsupported grid")
    work = np.empty((6, n, n))
    state = q.copy()
    first, second = np.empty_like(q), np.empty_like(q)
    args = (*WIND, GAMMA, -DT * SOUND / DX)
    for _ in range(steps):
        kernel(n, state, work, first, *args, state, 1 / 3)
        kernel(n, first, work, second, *args, state, 0.5)
        kernel(n, second, work, first, *args, state, 1.0)
        first, state = state, first
    return state


def compare(n, dense, basis, modes, kernel):
    q = layout(n, dense)
    m = Adaptive(basis, modes, n)
    times = {"full": [], "adaptive": []}
    run = {
        "full": lambda s: full_solve(q, s, kernel),
        "adaptive": lambda s: m.solve(q, s, False)[-1],
    }
    for fn in run.values():
        fn(1)
    last = {}
    for i in range(3):
        for name in ["full", "adaptive"] if i % 2 == 0 else ["adaptive", "full"]:
            t = perf_counter()
            pred = run[name](STEPS)
            times[name].append(perf_counter() - t)
            if i == 2:
                last[name] = pred
            del pred
    med = {k: float(np.median(v)) for k, v in times.items()}
    err = errors(output(last["adaptive"]), output(last["full"]))
    assert max(err.values()) < 0.01
    return dict(
        grid=n,
        vortices=8 * (n // 256) ** (2 if dense else 1),
        dense=dense,
        times=times,
        median_seconds=med,
        speedup=med["full"] / med["adaptive"],
        mean_rank=float(m.ranks.mean()),
        errors=err,
    )


if __name__ == "__main__":
    f = build_full()
    q = initial(48, [(12, 12, 1, BETA)])
    assert max(errors(output(full_solve(q, 10, f)), gold()).values()) < 1e-11
    basis, modes = train_smooth()
    rows = []
    for n in (256, 512, 1024, 2048):
        for dense in [True] if n == 256 else [False, True]:
            row = compare(n, dense, basis, modes, f)
            rows.append(row)
            print(row, flush=True)
            (ROOT / "adaptive_verified.json").write_text(
                json.dumps(rows, indent=2) + "\n"
            )
