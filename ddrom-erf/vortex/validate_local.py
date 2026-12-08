"""Check the production settings, longer integrations, and simultaneous scales."""

import json
import numpy as np
from mixed import Mixed, build_mixed
from multiscale import Bank
from local import Local
from verify_scale import full_solve, build_full
from run import VORTICES, errors
from vortex import initial, output, gold, BETA, ROOT, integrate

MIXED = [
    (x, y, r if i % 2 == 0 else [1.05, 1.2, 1.35, 1.1][i // 2], s)
    for i, (x, y, r, s) in enumerate(VORTICES)
]
SHIFTED = [
    ((x - 16.25) % 128, (y + 30.35) % 128, r * (1.03 if i % 2 else 0.98), s * 0.96)
    for i, (x, y, r, s) in enumerate(VORTICES)
]


def check(q, trajectory, ref):
    drift = float(abs(trajectory.sum(axis=(2, 3)) / q.sum(axis=(1, 2)) - 1).max())
    assert (
        drift < 1e-11 and trajectory[:, 0].min() > 0 and np.isfinite(trajectory).all()
    )
    return dict(errors=errors(output(trajectory[-1]), ref), drift=drift)


def main():
    bank = Bank()
    f = build_full()
    kernel = build_mixed()
    results = []
    for name, vs, steps in [
        ("original", VORTICES, 96),
        ("shifted", SHIFTED, 96),
        ("long", VORTICES, 384),
    ]:
        q = initial(256, vs)
        ref = output(full_solve(q, steps, f))
        for k, cutoff, tol in (
            [(28, 0.0025, 0.03)]
            if steps == 96
            else [(28, 0.0025, 0.03), (32, 0.0005, 0.008), (32, 0.0002, 0.004)]
        ):
            m = Local(
                *bank.smooth, 256, k=k, cutoff=cutoff, tol=tol, oversample=k == 28
            )
            for history in (True, False):
                y = m.solve(q, steps, True, history)
                result = dict(
                    case=name,
                    steps=steps,
                    k=k,
                    cutoff=cutoff,
                    tol=tol,
                    history=history,
                    fraction=float(np.mean(m.active) * k / 256**2),
                    **check(q, y, ref),
                )
                print(result, flush=True)
                results.append(result)
                del y
    for name, n, vs, steps in [
        ("archive", 48, [(12, 12, 1, BETA)], 10),
        ("mixed", 256, MIXED, 96),
        (
            "mixed_shift",
            256,
            [((x + 29.3) % 128, (y - 19.8) % 128, r, s) for x, y, r, s in MIXED],
            96,
        ),
    ]:
        q = initial(n, vs)
        m = Mixed(bank, n, kernel)
        y = m.solve(q, steps)
        ref = gold() if n == 48 else output(full_solve(q, steps, f))
        result = dict(
            case=name,
            steps=steps,
            mean_rank=float(m.ranks.mean()),
            average_patches={
                str(r): float(np.mean((m.ranks == r).sum((1, 2)))) for r in (3, 64, 160)
            },
            **check(q, y, ref),
        )
        print(result, flush=True)
        results.append(result)
        if name == "mixed":
            np.savez_compressed(
                ROOT / "mixed_frames.npz",
                ranks=m.ranks,
                density=y[:, 0],
                full=np.array([a[0] for a in integrate(q, steps)]),
            )
        del y
    (ROOT / "local_validation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
