"""Compare first-use trajectories, keeping setup separate and cold-starting each solve."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fast import Fast, lib
from hyper import Sampled, chord, full_chord, predict
from leaf import geometry
from tissue import Model, areas, error
from verify import tips, validate


def trajectory(model, plan, p):
    plan.cache = None
    seq = []
    records = []
    history = [np.zeros(model.nd)]
    solve = full_chord if model.T is None else chord
    for step in range(1, 7):
        start = perf_counter()
        q, info = solve(model, p * (step / 6), predict(history), plan)
        seq.append(model.local(q))
        history.append(q)
        history = history[-3:]
        info["seconds"] = perf_counter() - start
        records.append(info)
    return np.array(seq), dict(
        seconds=sum(row["seconds"] for row in records), steps=records
    )


def run(repeats=3):
    mask, p, labels = geometry()
    data = np.load("rotation_basis.npz")
    result = dict(
        backend="Accelerate" if lib else "SciPy",
        cells=len(p),
        samples=len(data["ids"]),
        basis_sha256=hashlib.sha256(
            Path("rotation_basis.npz").read_bytes()
        ).hexdigest(),
    )
    models = {}
    for key in ("full", "reduced"):
        start = perf_counter()
        M = (
            Model(len(mask), mask=mask)
            if key == "full"
            else Sampled(len(mask), data["T"], 6, (data["ids"], data["weights"]), mask)
        )
        plan = Fast(M)
        models[key] = M, plan
        result[key] = dict(
            setup_seconds=perf_counter() - start,
            free=len(M.free),
            global_size=len(plan.order),
            runs=[],
        )
    states = {}
    for i in range(repeats):
        for key in (("full", "reduced") if i % 2 == 0 else ("reduced", "full")):
            U, record = trajectory(*models[key], p)
            if key in states:
                assert max(error(a, b) for a, b in zip(states[key], U)) < 1.0e-6
            states[key] = U
            result[key]["runs"].append(record)
            print(key, i, record["seconds"], flush=True)
    for key in states:
        result[key]["median"] = float(
            np.median([r["seconds"] for r in result[key]["runs"]])
        )
    xy = models["full"][0].centers
    errs = []
    for a, b in zip(states["full"], states["reduced"]):
        ta, tb = tips(a, xy, labels), tips(b, xy, labels)
        errs.append(
            dict(
                displacement=error(a, b),
                area_change=float(
                    np.linalg.norm(areas(a) - areas(b))
                    / np.linalg.norm(areas(a) - areas(a * 0))
                ),
                tip_relative=float(np.linalg.norm(ta - tb) / np.linalg.norm(ta)),
                min_det_full=validate(a, xy),
                min_det_rom=validate(b, xy),
            )
        )
    result["speedup"] = result["full"]["median"] / result["reduced"]["median"]
    result["errors"] = errs
    if Path("full.npz").exists():
        result["reference_change"] = max(
            error(a, b) for a, b in zip(np.load("full.npz")["U"], states["full"])
        )
        assert result["reference_change"] < 1e-6
    print(result["speedup"], errs[-1])
    np.savez("optimized.npz", **states, centers=xy, p=p, lobe=labels)
    Path("optimized.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    run()
