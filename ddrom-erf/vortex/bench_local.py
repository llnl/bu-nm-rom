"""Rotated matched trials. One full time step spacing for all four methods."""

import json
from time import perf_counter
import numpy as np
from local import Local
from adaptive import Adaptive
from adaptive_train import train_smooth
from multiscale import projection_error, SMOOTH_LIMIT
from verify_scale import build_full, full_solve
from scale_adaptive import layout
from run import STEPS, errors
from vortex import ROOT, output


def compare(n, dense, basis, modes, kernel):
    q = layout(n, dense)
    old = Adaptive(basis, modes, n, blocked=True)
    new = Local(basis, modes, n, cutoff=0.0025, tol=0.03)

    def solve(model, steps, history=None):
        score = projection_error(q, basis[:, :64])
        if score > SMOOTH_LIMIT:
            raise ValueError("Mixed branch required")
        if history is None:
            return model.solve(q, steps, False)[0]
        return model.solve(q, steps, False, history)[0]

    run = {
        "full": lambda s: full_solve(q, s, kernel),
        "previous": lambda s: solve(old, s),
        "local_rk3": lambda s: solve(new, s, False),
        "local_history": lambda s: solve(new, s, True),
    }
    for fn in run.values():
        fn(2)
    times = {k: [] for k in run}
    result = {}
    for i in range(3):
        order = list(run)
        for name in order[i:] + order[:i]:
            start = perf_counter()
            y = run[name](STEPS)
            times[name].append(perf_counter() - start)
            if i == 2:
                result[name] = y
            del y
    ref = output(result["full"])
    err = {name: errors(output(y), ref) for name, y in result.items() if name != "full"}
    drift = {
        name: float(abs(y.sum((1, 2)) / q.sum((1, 2)) - 1).max())
        for name, y in result.items()
    }
    assert max(drift.values()) < 1e-11 and all(
        max(e.values()) < 0.01 for e in err.values()
    )
    med = {k: float(np.median(v)) for k, v in times.items()}
    return dict(
        grid=n,
        vortices=8 * (n // 256) ** (2 if dense else 1),
        dense=dense,
        steps=STEPS,
        times=times,
        median_seconds=med,
        speedup={k: med["full"] / v for k, v in med.items()},
        improvement=med["previous"] / med["local_history"],
        final_errors=err,
        relative_drift=drift,
    )


if __name__ == "__main__":
    basis, modes = train_smooth()
    kernel = build_full()
    records = []
    for n in (256, 512, 1024, 2048):
        for dense in [True] if n == 256 else [False, True]:
            row = compare(n, dense, basis, modes, kernel)
            print(
                n,
                dense,
                row["median_seconds"],
                row["speedup"],
                row["final_errors"]["local_history"],
                flush=True,
            )
            records.append(row)
            (ROOT / "local_results.json").write_text(
                json.dumps(records, indent=2) + "\n"
            )
