"""Matched lung wall mechanics benchmark with fixed and progressively stiffer tissue."""

import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from alveoli import (
    IDENTITY,
    NODES,
    RIM,
    Q,
    Sheet,
    edges,
    geometry,
    groups,
    nominal,
    tdofs,
    tri,
)
from train_lung import snapshots, train

N = 16
PEAK = 0.025
K, R, BUDGET = 8, 8, 56


def scenarios(n=N):
    kinds = np.random.default_rng(42).integers(0, 3, n * n)
    y, x = (np.indices((n, n)).reshape(2, -1) + 0.5) / n
    patch = (x - 0.55) ** 2 + (y - 0.62) ** 2 < 0.22**2
    random = np.random.default_rng(149).uniform(1, 2.5, n * n)
    return (
        kinds,
        patch,
        dict(
            healthy=np.ones(n * n),
            moderate=1.0 + patch,
            localized=1.0 + 3 * patch,
            heterogeneous=random,
        ),
    )


def trajectory(model, loads):
    start = perf_counter()
    states = []
    iterations = []
    residuals = []
    old = older = None
    for j, p in enumerate(loads):
        guess = old
        if j >= 2:
            scale = (p - loads[j - 1]) / (loads[j - 1] - loads[j - 2])
            guess = old + scale * (old - older)
        u, it, res = model.solve(p, guess)
        states.append(model.local(u))
        iterations.append(it)
        residuals.append(res)
        older, old = old, u
    result = np.stack(states)
    return result, dict(
        seconds=perf_counter() - start,
        iterations=iterations,
        max_residual=max(residuals),
    )


def cavity(x):
    rim = x[..., RIM, :].reshape(*x.shape[:-2], -1)
    return 0.5 * np.sum((rim @ Q) * rim, axis=-1)


def position(kinds):
    return np.stack([geometry(k).X for k in kinds])


def wall_fields(kinds, mu, u):
    stress = np.empty((len(kinds), len(tri), 4))
    det = np.empty(stress.shape[:2])
    for kind, ix in groups(kinds):
        F = IDENTITY + np.einsum(
            "tij,btj->bti", geometry(kind).B, u[ix].reshape(len(ix), -1)[:, tdofs]
        )
        det[ix] = F[:, :, 0] * F[:, :, 3] - F[:, :, 1] * F[:, :, 2]
        stress[ix] = mu[ix, None, None] * nominal(F)
    return stress, det


def verify_interfaces(u, n):
    a = u.reshape(len(u), n, n, NODES, 2)
    np.testing.assert_allclose(
        a[:, :, :-1, edges[1]], a[:, :, 1:, edges[3]], rtol=0, atol=2e-11
    )
    np.testing.assert_allclose(
        a[:, :-1, :, edges[2]], a[:, 1:, :, edges[0]], rtol=0, atol=2e-11
    )
    assert (
        np.max(abs(a[:, 0, 0, 0])) < 1e-11
        and np.max(abs(a[:, 0, -1, edges[1, 0], 1])) < 1e-11
    )


def relative(a, b, w=1.0):
    return float(np.sqrt(np.sum(w * (a - b) ** 2) / np.sum(w * b**2)))


def validate(kinds, mu, patch, full, reduced, loads):
    n = int(np.sqrt(len(kinds)))
    X = position(kinds)
    area = np.stack([geometry(k).area for k in kinds])
    weight = np.stack([geometry(k).weights for k in kinds])
    A0 = cavity(X)
    peak = int(np.argmax(loads))
    metrics = {}
    sums = np.zeros(2)
    for key, u in [("full", full), ("reduced", reduced)]:
        verify_interfaces(u, n)
        change = cavity(X + u) - A0
        assert np.min(A0 + change) > 0
        metrics[key] = dict(
            total_area_gain=(change.sum(axis=1) / A0.sum()).tolist(),
            patch_gain_at_peak=float(change[peak, patch].sum() / A0[patch].sum()),
            outside_gain_at_peak=float(change[peak, ~patch].sum() / A0[~patch].sum()),
            min_det=1.0,
        )
    for a, b in zip(full, reduced):
        P, J = wall_fields(kinds, mu, a)
        p, j = wall_fields(kinds, mu, b)
        metrics["full"]["min_det"] = min(metrics["full"]["min_det"], float(J.min()))
        metrics["reduced"]["min_det"] = min(
            metrics["reduced"]["min_det"], float(j.min())
        )
        sums += [
            np.sum(area[:, :, None] * (p - P) ** 2),
            np.sum(area[:, :, None] * P**2),
        ]
    metrics["errors"] = dict(
        displacement=relative(reduced, full, weight[:, :, None]),
        wall_stress=float(np.sqrt(sums[0] / sums[1])),
        cell_area_change=relative(cavity(X + reduced) - A0, cavity(X + full) - A0),
        peak_displacement=relative(reduced[peak], full[peak], weight[:, :, None]),
    )
    return metrics


def compare(kinds, mu, patch, fit, loads, repeats):
    solvers = {}
    rows = {}
    for name, basis in [("full", None), ("reduced", fit)]:
        start = perf_counter()
        model = Sheet(kinds, mu, basis)
        rows[name] = dict(
            setup=perf_counter() - start,
            free_dofs=model.nd - len(model.fixed),
            linear_system_size=len(model.free),
            trials=[],
        )
        solvers[name] = model
        model.solve(0.003)
    data = {}
    for rep in range(repeats):
        for name in ["full", "reduced"] if rep % 2 == 0 else ["reduced", "full"]:
            u, trial = trajectory(solvers[name], loads)
            print(
                name,
                rep,
                round(trial["seconds"], 4),
                max(trial["iterations"]),
                flush=True,
            )
            rows[name]["trials"].append(trial)
            if rep == 0:
                data[name] = u
            else:
                np.testing.assert_allclose(data[name], u, atol=1e-10, rtol=0)
    metrics = validate(kinds, mu, patch, data["full"], data["reduced"], loads)
    print(metrics["errors"], flush=True)
    for name, row in rows.items():
        row.update(metrics[name])
        row["median"] = float(np.median([trial["seconds"] for trial in row["trials"]]))
    rows["speedup"] = rows["full"]["median"] / rows["reduced"]["median"]
    rows["errors"] = metrics["errors"]
    rows["loads"] = loads.tolist()
    return rows, data


def main():
    out = Path("runs")
    out.mkdir(exist_ok=True)
    start = perf_counter()
    samples = snapshots()
    fit = train(samples, K, R, BUDGET)
    report = dict(
        n=N,
        triangles=N * N * len(tri),
        training_seconds=perf_counter() - start,
        snapshots=[len(s) for s in samples],
        edge_modes=K,
        interior_modes=R,
        samples=[len(m[1]) for m in fit.models],
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        cases={},
    )
    fit.save(out / "basis.npz")
    kinds, patch, cases = scenarios()
    for name in ["localized", "healthy", "moderate", "heterogeneous"]:
        print(name, flush=True)
        cycle = name == "localized"
        loads = (
            PEAK * np.sin(np.linspace(0, np.pi, 21)) ** 2
            if cycle
            else np.linspace(0, PEAK, 6)
        )
        if cycle:
            loads[-1] = 0.0
        row, data = compare(kinds, cases[name], patch, fit, loads, 3 if cycle else 1)
        report["cases"][name] = row
        if cycle:
            np.savez(
                out / "states.npz",
                **data,
                kinds=kinds,
                patch=patch,
                mu=cases[name],
                loads=loads,
            )
        (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
