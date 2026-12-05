"""Single paired 96-step runs with final-only output, separate from movie timings."""

from time import perf_counter
import json
import numpy as np
from adaptive import Adaptive
from adaptive_train import train_smooth
from hyper import compile_kernel
from run import errors, VORTICES, STEPS
from vortex import ROOT, WIND, DT, DX, SOUND, GAMMA, initial, output


def layout(n, dense):
    # Tile an identical periodic case for fixed density. For decreasing density,
    # retain a diagonal chain of clusters and evaluate their periodic tails.
    m = n // 256
    if dense or m == 1:
        return np.tile(initial(256, VORTICES), (1, m, m))
    q = np.empty((3, n, n))
    q[:] = np.array([1.0, *WIND])[:, None, None]
    # With a 32 m margin the outer velocity tails are below double precision.
    tile = initial(384, [(x + 32, y + 32, r, s) for x, y, r, s in VORTICES])
    for i in range(m):
        ids = (np.arange(384) + 256 * i - 64) % n
        q[:, ids[:, None], ids] += tile - np.array([1.0, *WIND])[:, None, None]
    return q


def compare(n, dense, basis, modes, kernel):
    q = layout(n, dense)
    model = Adaptive(basis, modes, n)
    work = np.empty((6, n, n))
    delta = np.empty_like(q)
    ids = np.arange(64, dtype=np.int32)
    dummy = np.zeros(1)

    def rhs(state):
        count = kernel(
            n, 64, ids, dummy, state, work, delta, *WIND, GAMMA, -DT * SOUND / DX, 0.0
        )
        assert count == (n // 8) ** 2
        return delta

    def full(steps):
        state = q
        for _ in range(steps):
            first = state + rhs(state) / 3
            second = state + rhs(first) / 2
            state = state + rhs(second)
        return state

    full(1)
    model.solve(q, 1, False)
    t = perf_counter()
    ref = full(STEPS)
    t1 = perf_counter() - t
    t = perf_counter()
    pred = model.solve(q, STEPS, False)[0]
    t2 = perf_counter() - t
    drift = float(abs(pred.sum((1, 2)) / q.sum((1, 2)) - 1).max())
    assert drift < 1e-11 and pred[0].min() > 0 and np.isfinite(pred).all()
    return dict(
        grid=n,
        vortices=8 * (n // 256) ** (2 if dense else 1),
        layout="tiled" if dense else "diagonal",
        training_area_ratio=(n / 80) ** 2,
        steps=STEPS,
        full_seconds=t1,
        adaptive_seconds=t2,
        speedup=t1 / t2,
        mean_rank=float(model.ranks.mean()),
        final_max_drift=drift,
        errors=errors(output(pred), output(ref)),
    )


if __name__ == "__main__":
    basis, modes = train_smooth()
    kernel = compile_kernel()
    results = []
    for n in (256, 512, 1024, 2048):
        for dense in [True] if n == 256 else [False, True]:
            row = compare(n, dense, basis, modes, kernel)
            results.append(row)
            print(row, flush=True)
            (ROOT / "adaptive_scale.json").write_text(
                json.dumps(results, indent=2) + "\n"
            )
