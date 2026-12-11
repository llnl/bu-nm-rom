"""Train on one free-standing strut, then compress and unload paired arches."""

import json, argparse
from time import perf_counter
import numpy as np
from solve import OUT, Lattice, full, reduced, train, run
from solid import kernel

STEPS = (
    np.array(
        [
            0,
            0.5,
            1,
            1.5,
            2,
            2.02,
            2.03,
            2.25,
            2.5,
            2.75,
            3,
            3.5,
            4,
            4.5,
            5,
            5.5,
            6,
            5.5,
            5,
            4.5,
            4,
            3.5,
            3,
            2.75,
            2.5,
            2.25,
            2.03,
            2.02,
            2,
            1.5,
            1,
            0.5,
            0,
        ]
    )
    / 100
)


def benchmark(rows=3, m=2, repeats=1):
    kernel()
    path = OUT / f"rows{rows}_m{m}"
    path.mkdir(exist_ok=True, parents=True)
    t = perf_counter()
    z = train(m)
    offline = perf_counter() - t
    np.savez(path / "basis.npz", **z)
    g = Lattice(rows, m)
    fields = {}
    log = {}
    times = {"full": [], "ddfem": []}
    sizes = {}
    for i in range(repeats):
        for key in list(times)[:: 1 if i % 2 == 0 else -1]:
            print(key, flush=True)
            t = perf_counter()
            T = full(g) if key == "full" else reduced(g, z)
            u, l, r = run(g, T, STEPS)
            elapsed = perf_counter() - t
            if key in fields:
                np.testing.assert_allclose(u, fields[key], atol=1e-8, rtol=1e-7)
            sizes[key] = T.shape[1]
            times[key].append(elapsed)
            fields[key] = u
            fields[key + "_force"] = l
            log[key] = r
            print("elapsed", elapsed, flush=True)
    np.savez(path / "fields.npz", **fields)
    peak = int(np.argmax(STEPS))
    # Counterfactual unconstrained branch, only for detecting overlap.
    free_u, _, no_contact = run(g, full(g), STEPS[: peak + 1], False, False)
    np.savez_compressed(path / "unconstrained.npz", peak=free_u[-1])
    errors = {}
    for k, x, y in [
        ("displacement", fields["full"], fields["ddfem"]),
        ("pair_force", fields["full_force"], fields["ddfem_force"]),
    ] + [
        (q, *[np.array([a[q] for a in log[key]])[:, None] for key in times])
        for q in ["force_N", "contact_N"]
    ]:
        den = np.linalg.norm(x, axis=1)
        errors[k] = [
            float(a / b) if b > 1e-7 else None
            for a, b in zip(np.linalg.norm(x - y, axis=1), den)
        ]
    report = dict(
        rows=rows,
        m=m,
        bricks=len(g.e),
        unknowns=sizes,
        training_s=offline,
        times_s=times,
        speedup=float(np.median(times["full"]) / np.median(times["ddfem"])),
        peak=peak,
        steps=log,
        disabled=no_contact,
        errors=errors,
    )
    (path / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        "speedup",
        report["speedup"],
        {k: v[peak] for k, v in errors.items()},
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=1)
    args = ap.parse_args()
    if args.rows < 1 or args.m < 1 or args.repeats < 1:
        ap.error("positive integers required")
    benchmark(**vars(args))
