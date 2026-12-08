"""Compare screened full-order and reduced solvers at matching stage counts."""

import argparse
import ctypes as ct
import json
from time import perf_counter

import numpy as np

from adaptive_train import train_smooth
from hyper import native_build
from local import Local
from multiscale import projection_error, SMOOTH_LIMIT
from run import STEPS, errors
from scale_adaptive import layout
from verify_scale import build_full, full_solve
from vortex import ROOT, WIND, DT, DX, SOUND, GAMMA, output

CUTOFF, TOL = 0.0025, 0.03


def build_active():
    lib = native_build(ROOT / "active.cpp", "-DPARALLEL")
    a = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    m = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    d = ct.c_double
    lib.expand_mask.argtypes = [ct.c_int, a, m, m, d, d, d]
    lib.active_step.argtypes = [ct.c_int, a, a, a, d, d, d, d, a, d, m, d]
    return lib


def screened(q, steps, lib, cutoff=CUTOFF, tol=TOL):
    n = q.shape[-1]
    if n not in (256, 512, 1024, 2048) or q.shape != (3, n, n):
        raise ValueError("Unsupported grid")
    mask = np.full((n // 8) ** 2, -1, np.int32)  # inspect every patch at startup
    core = np.zeros_like(mask)
    work = np.zeros((6, n, n))
    state, first, second = q.copy(), q.copy(), q.copy()
    updated, flux = [], []
    args = (*WIND, GAMMA, -DT * SOUND / DX)

    def stage(y, out, base, alpha):
        count = lib.active_step(n, y, work, out, *args, base, alpha, mask, tol)
        flux.append(count)

    for t in range(steps):
        updated.append(lib.expand_mask(n, state, mask, core, *WIND, cutoff))
        stage(state, first, state, 1 / 3)
        stage(first, second, state, 0.5)
        stage(second, first, state, 1.0)
        state, first = first, state
    return state, float(np.mean(updated) / mask.size), float(np.mean(flux) / mask.size)


def check(lib, full):
    q = np.roll(layout(256, True), (-24, -36), axis=(1, 2))
    y, updated, flux = screened(q, 4, lib, 0, 0)
    assert updated == flux == 1
    np.testing.assert_allclose(y, full_solve(q, 4, full), atol=1e-13, rtol=0)
    q[:] = np.array([1, *WIND])[:, None, None]
    y, updated, flux = screened(q, 4, lib)
    assert updated == flux == 0
    np.testing.assert_array_equal(y, q)


def compare(n, dense, basis, modes, full, lib):
    q = layout(n, dense)
    model = Local(basis, modes, n, cutoff=CUTOFF, tol=TOL)

    def reduced(steps, history):
        if projection_error(q, basis[:, :64]) > SMOOTH_LIMIT:
            raise ValueError("Mixed branch required")
        y = model.solve(q, steps, False, history)[0]
        return (
            y,
            float(np.mean(model.ranks[:-1] == 64)),
            float(np.mean(model.active) / model.ranks.shape[1]),
        )

    run = {
        "full": lambda s: (full_solve(q, s, full), 1.0, 1.0),
        "active_rk3": lambda s: screened(q, s, lib),
        "local_rk3": lambda s: reduced(s, False),
        "local_history": lambda s: reduced(s, True),
    }
    for solve in run.values():
        solve(2)
    times = {k: [] for k in run}
    fields, fraction, nonlinear = {}, {}, {}
    for trial in range(3):
        order = list(run)
        for name in order[trial:] + order[:trial]:
            start = perf_counter()
            y, fraction[name], nonlinear[name] = run[name](STEPS)
            times[name].append(perf_counter() - start)
            if trial == 2:
                fields[name] = y
            del y
    ref = output(fields["full"])
    err = {k: errors(output(y), ref) for k, y in fields.items() if k != "full"}
    drift = {
        k: float(abs(y.sum((1, 2)) / q.sum((1, 2)) - 1).max())
        for k, y in fields.items()
    }
    assert all(v < 1e-11 for v in drift.values()), drift
    assert all(max(e.values()) < 0.01 for e in err.values()), err
    med = {k: float(np.median(v)) for k, v in times.items()}
    return dict(
        grid=n,
        dense=dense,
        steps=STEPS,
        cutoff=CUTOFF,
        tol=TOL,
        times=times,
        median_seconds=med,
        fine_patch_fraction=fraction,
        nonlinear_patch_fraction=nonlinear,
        final_errors=err,
        relative_drift=drift,
        active_rk3_over_local={
            k: med["active_rk3"] / med["local_" + k] for k in ("rk3", "history")
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grid", type=int, choices=(256, 512, 1024, 2048), default=2048
    )
    n = parser.parse_args().grid
    lib, full = build_active(), build_full()
    check(lib, full)
    basis, modes = train_smooth()
    rows = []
    for dense in ([True] if n == 256 else [False, True]):
        row = compare(n, dense, basis, modes, full, lib)
        print(dense, row["median_seconds"], row["active_rk3_over_local"], flush=True)
        rows.append(row)
    (ROOT / "active_results.json").write_text(json.dumps(rows, indent=2) + "\n")
