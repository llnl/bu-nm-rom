"""Train once, then compare three independent solvers on two held-out loads."""

import json
import math
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter as now
import numpy as np
from ddfem import Cell, Geometry, System, metrics, train
from direct import backend

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
CASES = ("uniform", "eccentric")
METHODS = ("ddfem", "full", "condensed")


def worker(n, method, folder):
    # Process isolation gives a separate memory high-water mark for each method.
    backend()
    c = Cell()
    v = np.load(RESULTS / "basis.npz")["modes"]
    ops = (
        None
        if method == "full"
        else c.operators(v if method == "ddfem" else np.eye(27))
    )
    setups = []
    first = []
    repeats = []
    for i in range(3):
        t = now()
        g = Geometry(n, c)
        model = System(g, c, ops)
        setups.append(now() - t)
        t = now()
        u = model.solve("eccentric")
        first.append(now() - t)
        if i == 0:
            fields = np.stack([model.solve(case) for case in CASES])
            np.save(folder / (method + ".npy"), fields)
        np.testing.assert_allclose(u, fields[1], atol=1e-13, rtol=1e-9)
        for j in range(4):
            t = now()
            u = model.solve(CASES[j % 2])
            repeats.append(now() - t)
            np.testing.assert_allclose(u, fields[j % 2], atol=1e-13, rtol=1e-9)
        unknowns = len(model.free)
        del model, g
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    row = dict(
        unknowns=unknowns,
        setup_s=median(setups),
        repeat_s=median(repeats),
        fresh_s=median(np.add(setups, first)),
        peak_MiB=peak / (2**20 if sys.platform == "darwin" else 1024),
        setup_trials=setups,
        first_solve_trials=first,
        repeat_trials=repeats,
    )
    (folder / (method + ".json")).write_text(json.dumps(row))


def main():
    RESULTS.mkdir(exist_ok=True)
    backend()
    c = Cell()
    costs = []
    for _ in range(5):
        t = now()
        modes, s = train(c)
        fraction = np.cumsum(s * s) / np.dot(s, s)
        count = int(np.searchsorted(fraction, 0.99)) + 1
        v = modes[:, : 6 + count]
        c.operators(v)
        costs.append(now() - t)
    # Archive the only basis available to the transfer workers.
    np.savez(RESULTS / "basis.npz", modes=v, singular_values=s)
    report = dict(
        backend="Accelerate Cholesky" if backend() else "SciPy SuperLU",
        training_cases=18,
        face_snapshots=216,
        rank=v.shape[1],
        fraction=float(fraction[count - 1]),
        offline_s=median(costs),
        offline_trials=costs,
        tests={},
    )
    for n in (4, 6, 10):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            g = Geometry(n, c)
            rows = {}
            for method in METHODS:
                subprocess.run(
                    [sys.executable, __file__, str(n), method, tmp], check=True
                )
                row = json.loads((folder / (method + ".json")).read_text())
                rows[method] = row
                print(
                    n,
                    method,
                    row["unknowns"],
                    row["fresh_s"],
                    row["repeat_s"],
                    row["peak_MiB"],
                    flush=True,
                )
            data = {name: np.load(folder / (name + ".npy")) for name in METHODS}
            for name, row in rows.items():
                row["cases"] = {}
                for j, case in enumerate(CASES):
                    ref = data["full"][j]
                    u = data[name][j]
                    result = metrics(g, c, ref, u)
                    assert np.isfinite(u).all()
                    assert (
                        result["energy_norm"] < 0.01 and result["displacement"] < 0.001
                    )
                    assert result["reaction"] < 0.0002
                    if name == "condensed":
                        assert (
                            max(
                                result[k]
                                for k in ("energy_norm", "displacement", "reaction")
                            )
                            < 1e-8
                        )
                    row["cases"][case] = result
            for name in ("full", "condensed"):
                other = rows[name]
                for key in ("fresh", "repeat"):
                    other[key + "_over_dd"] = (
                        other[key + "_s"] / rows["ddfem"][key + "_s"]
                    )
                saving = other["fresh_s"] - rows["ddfem"]["fresh_s"]
                other["fresh_break_even"] = (
                    math.ceil(median(costs) / saving) if saving > 0 else None
                )
            report["tests"][n] = rows
            print(rows["ddfem"]["cases"], flush=True)
            np.savez_compressed(
                RESULTS / f"fields_{n}.npz",
                xyz=g.xyz,
                full=data["full"].reshape(2, -1, 3),
                ddfem=data["ddfem"].reshape(2, -1, 3),
                cases=CASES,
            )
    (RESULTS / "benchmark.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
