"""Run after tissue.py. Reuse the same reference, POD and pressure profile."""

from pathlib import Path
import json
from time import perf_counter
import numpy as np
from tissue import Model, training, error, areas, tri, I, B, dofs
from hyper import Sampled, fit, predict, chord, full_chord


def timed(M, p, steps, plan=None):
    history = [np.zeros(M.nd)]
    records = []
    seq = []
    method = full_chord if M.T is None else chord
    for i in range(steps):
        start = perf_counter()
        u, info = method(M, p * ((i + 1) / steps), predict(history), plan)
        seq.append(M.local(u))
        history.append(u)
        info["seconds"] = perf_counter() - start
        records.append(info)
        print(type(M).__name__, i + 1, info, flush=True)
    return np.array(seq), dict(
        seconds=sum(r["seconds"] for r in records), steps=records
    )


def verify(A, Z):
    def det(U):
        F = I + np.einsum("ctj,tij->cti", U.reshape(len(U), -1)[:, dofs(tri)], B)
        return float((F[:, :, 0] * F[:, :, 3] - F[:, :, 1] * F[:, :, 2]).min())

    mins = [det(u) for u in Z]
    assert min(mins) > 0
    return dict(
        relative_L2=[error(a, z) for a, z in zip(A, Z)],
        chamber_area_change_error=[
            float(
                np.linalg.norm(areas(a) - areas(z))
                / np.linalg.norm(areas(a) - areas(a * 0))
            )
            for a, z in zip(A, Z)
        ],
        all_triangle_min_det=mins,
    )


def run():
    base = json.loads(Path("results.json").read_text())
    data = np.load("fields.npz")
    A, V, T, p = data["full"], data["reduced"], data["T"], data["pressure"]
    n, k = base["cells_per_side"], base["edge_modes"]
    samples = training()
    start = perf_counter()
    ids, w = fit(samples, T, 96)
    offline = perf_counter() - start
    result = dict(
        sample_count=len(ids),
        triangles_per_cell=len(tri),
        rule_fit_seconds=offline,
        full_newton_seconds=base["full"]["seconds"],
        dd_newton_seconds=base["reduced"]["seconds"],
    )
    H = Sampled(n, T, k, (ids, w))
    D = Model(n, T, k)
    F = Model(n)
    ref, control = timed(F, p, len(A))
    control.update(verify(A, ref))
    assert max(control["relative_L2"]) < 1.0e-6
    result["full_chord"] = control
    # Alternate order to limit timing bias. Use median whole-trajectory runtime.
    trials = {"dd_chord": [], "hyper": []}
    for pair in [[D, H], [H, D], [D, H]]:
        for M in pair:
            Z, stats = timed(M, p, len(A))
            name = "hyper" if M is H else "dd_chord"
            trials[name].append(stats["seconds"])
            if M is D:
                assert max(error(v, z) for v, z in zip(V, Z)) < 1.0e-6
            else:
                sampled = Z
            stats.update(verify(A, Z))
            result[name] = stats
    for name, times in trials.items():
        result[name]["runs_seconds"] = times
        result[name]["median_seconds"] = float(np.median(times))
    h = result["hyper"]["median_seconds"]
    result.update(
        speedup_full_newton=result["full_newton_seconds"] / h,
        speedup_full_chord=control["seconds"] / h,
        speedup_dd_newton=result["dd_newton_seconds"] / h,
        speedup_sampling=result["dd_chord"]["median_seconds"] / h,
        sampling_relative_L2=[error(v, z) for v, z in zip(V, sampled)],
    )
    Path("hyper_results.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez("hyper_fields.npz", hyper=sampled, ids=ids, weights=w)
    print({k: v for k, v in result.items() if k.startswith("speedup")})


if __name__ == "__main__":
    run()
