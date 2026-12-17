"""Rebuild short-rod training data and time three matched quasi-static solvers."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np

from rod import (
    DS,
    Rod,
    centerline,
    fields,
    quadrature,
    reference,
    run,
    strains,
    train,
)

RANK = 12
SAMPLES = 8
PATCHES = 32
STEPS = 24
FORCE = np.array([1.0, -0.5, 1.6])
MOMENT = np.array([0.08, 0.03, -0.10])


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def metrics(ref, v, rest):
    x, y, _ = ref
    z, w, _ = v
    initial = centerline(rest)
    e = [rel(a - initial, b - initial) for a, b in zip(x, z)]
    return dict(
        displacement=e,
        tip=rel(x[-1, -1] - initial[-1], z[-1, -1] - initial[-1]),
        strain=rel(
            strains(fields(y)) - strains(fields(rest)),
            strains(fields(w)) - strains(fields(rest)),
        ),
        max_abs_position=float(np.linalg.norm(x[-1] - z[-1], axis=1).max()),
    )


def main(repeats=7):
    tick = perf_counter()
    V = train()[:, :RANK].copy()
    ids, w = quadrature(SAMPLES)
    stats = dict(
        training_sec=perf_counter() - tick,
        rank=RANK,
        samples=ids.tolist(),
        weights=w.tolist(),
        training_patches=2,
        training_cases=32,
        test_patches=PATCHES,
        steps=STEPS,
        force=FORCE.tolist(),
        generalized_moment=MOMENT.tolist(),
    )
    rest = reference(PATCHES)
    models = {}
    for key, args in [("full", ()), ("pod", (V,)), ("sampled", (V, (ids, w)))]:
        tick = perf_counter()
        m = Rod(rest, *args)
        models[key] = m
        stats[key] = dict(
            setup_sec=perf_counter() - tick,
            unknowns=m.nd - 3,
            points=len(m.x0),
            runs=[],
        )
    # Warm each solver once. Timed runs start at zero without saved solutions.
    outputs = {k: run(m, FORCE, MOMENT, STEPS) for k, m in models.items()}
    keys = list(models)
    for i in range(repeats):
        for k in keys[i % 3 :] + keys[: i % 3]:
            v = run(models[k], FORCE, MOMENT, STEPS)
            np.testing.assert_allclose(v[0], outputs[k][0], atol=1.0e-10, rtol=1.0e-9)
            stats[k]["runs"].append(v[-1]["seconds"])
    for k, v in outputs.items():
        x, y, r = v
        rec = stats[k]
        rec["seconds"] = float(np.median(rec["runs"]))
        rec["speedup"] = stats["full"]["seconds"] / rec["seconds"]
        rec["max_residual"] = max(i["residual"] for i in r["steps"])
        rec["iterations"] = sum(i["iterations"] for i in r["steps"])
        rec["errors"] = metrics(outputs["full"], v, rest)
        np.testing.assert_allclose(
            np.linalg.norm(np.diff(x, axis=1), axis=2), DS, atol=1.0e-13
        )
        assert rec["max_residual"] < 1.0e-9
        print(
            k,
            rec["seconds"],
            rec["speedup"],
            rec["errors"]["displacement"][-1],
            rec["errors"]["strain"],
        )
    stress = {}
    for key, f, t in [
        ("axial", [0, 0, 3], [0, 0, 0]),
        ("lateral", [1, 0.2, 0.6], [-0.2, 0.1, 0.3]),
    ]:
        a, b = [
            run(models[k], np.array(f), np.array(t), STEPS) for k in ("full", "sampled")
        ]
        stress[key] = dict(force=f, moment=t, **metrics(a, b, rest))
        print(key, stress[key]["displacement"][-1], max(stress[key]["displacement"]))
    stats["additional_tests"] = stress
    stats["initial_tip"] = centerline(rest)[-1].tolist()
    stats["final_tip"] = outputs["full"][0][-1, -1].tolist()
    np.savez_compressed(
        "rod_fields.npz",
        rest=rest,
        basis=V,
        ids=ids,
        weights=w,
        **{k: v[0] for k, v in outputs.items()}
    )
    Path("benchmark.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
