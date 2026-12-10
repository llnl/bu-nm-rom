"""Train only on eight cells, then freeze both local bases for transfer."""

import argparse
import json
from time import perf_counter
import numpy as np
from scipy.linalg import null_space
from model import Cell, Geometry, Model, OUT, PITCH, train, kernel


def snapshots_for_training(c):
    g = Geometry(2, c)
    model = Model(g, c)
    x, y = (g.xyz[g.top, :2] / PITCH - 1).T
    snapshots = []
    for profile in (
        np.ones_like(x),
        1 + 0.35 * x,
        1 + 0.35 * y,
        1 + 0.45 * x * y,
        0.85 + 0.5 * x**2,
        0.85 + 0.5 * y**2,
    ):
        states, _ = model.solve(profile, np.arange(1, 6) * 0.02)
        snapshots.append(states[:, g.ids].reshape(-1, c.x.size))
    return np.vstack(snapshots)


def learn(c):
    # Keep six exact rigid traces. Learn the remaining shapes from nonlinear solves.
    Q = train(c)[0][:, :6]
    W = null_space(Q.T)
    data = snapshots_for_training(c)
    face = data[:, c.faces].reshape(-1, c.face_size).T
    U, sf, _ = np.linalg.svd(W.T @ face, full_matrices=False)
    bubbles = data - data[:, c.faces.ravel()] @ c.H.T
    inside = np.setdiff1d(np.arange(c.x.size), c.faces.ravel())
    V, sb, _ = np.linalg.svd(bubbles[:, inside].T, full_matrices=False)
    B = np.zeros((c.x.size, V.shape[1]))
    B[inside] = V
    return np.column_stack((Q, W @ U)), B, sf, sb


def test(g, c, basis, strains, repeats=1):
    profile = -g.profile("eccentric") / (0.001 * g.n * PITCH)
    times = {k: [] for k in ("full", "ddfem")}
    fields, curves, sizes = {}, {}, {}
    for rep in range(repeats):
        for key in (("full", "ddfem") if rep % 2 == 0 else ("ddfem", "full")):
            start = perf_counter()
            model = Model(g, c, None if key == "full" else basis)
            setup = perf_counter() - start
            fields[key], curves[key] = model.solve(profile, strains)
            total = perf_counter() - start
            sizes[key] = len(model.free)
            times[key].append(dict(setup_s=setup, solve_s=total - setup, total_s=total))
            del model
    errors = []
    for i, (f, r) in enumerate(zip(curves["full"], curves["ddfem"])):
        u, v = fields["full"][i], fields["ddfem"][i]
        errors.append(
            dict(
                displacement=float(np.linalg.norm(u - v) / np.linalg.norm(u)),
                reaction=abs(r["force_N"] / f["force_N"] - 1),
                energy=abs(r["energy_J"] / f["energy_J"] - 1),
            )
        )
    medians = {
        k: {name: float(np.median([t[name] for t in ts])) for name in ts[0]}
        for k, ts in times.items()
    }
    speed = {k: medians["full"][k] / medians["ddfem"][k] for k in medians["full"]}
    return (
        dict(
            free_dofs=sizes,
            steps=curves,
            relative_errors=errors,
            timings=times,
            medians=medians,
            speedup=speed,
            peak_shortening_fraction=float(strains[-1] * profile.max()),
        ),
        fields,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cells", nargs="+", type=int, default=[4, 6])
    parser.add_argument("--face", type=int, default=13)
    parser.add_argument("--bubble", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    c = Cell()
    kernel()
    start = perf_counter()
    F, B, sf, sb = learn(c)
    elapsed = perf_counter() - start
    if not (
        6 <= args.face <= F.shape[1]
        and 0 <= args.bubble <= B.shape[1]
        and args.repeats > 0
    ):
        parser.error("invalid rank or repeat count")
    basis = F[:, : args.face], B[:, : args.bubble]
    np.savez(OUT / "basis.npz", face=basis[0], bubble=basis[1], sf=sf, sb=sb)
    report = dict(training_s=elapsed, face=args.face, bubble=args.bubble, tests={})
    for n in args.cells:
        result, fields = test(
            Geometry(n, c), c, basis, np.arange(1, 9) * 0.01, args.repeats
        )
        report["tests"][n] = result
        print(
            n,
            result["free_dofs"],
            result["relative_errors"][-1],
            result["speedup"],
            flush=True,
        )
        np.savez(OUT / f"fields_{n}.npz", **fields)
        (OUT / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
