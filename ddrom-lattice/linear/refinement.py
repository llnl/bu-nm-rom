"""Mesh and basis refinement with measured direct and iterative controls."""

from pathlib import Path
from statistics import median
from time import perf_counter as now
import json
import numpy as np
from ddfem import Cell, Geometry, System, metrics, train
from direct import backend
from iterative import ExactIterative

ROOT = Path(__file__).resolve().parent / "results"
OUT = ROOT / "refinement"
CASES = ("uniform", "eccentric")


def transfer(v, width):
    """Bilinear prolongation of the original 3 by 3 nodal face basis."""
    axis = np.linspace(-1.0, 1.0, width)
    hat = np.maximum(1 - np.abs(axis[:, None] - np.arange(-1, 2)), 0)
    interpolation = np.kron(np.kron(hat, hat), np.eye(3))
    return np.linalg.qr(interpolation @ v, mode="reduced")[0]


def test(n, c, ops, basis=None, trials=3):
    fresh, repeat = [], []
    records = []
    for j in range(trials):
        start = now()
        g = Geometry(n, c)
        if basis is None:
            model = System(g, c, ops)
            count = len(model.free)
        else:
            model = ExactIterative(g, c, basis, ops)
            count = model.free_count
        u = model.solve("eccentric")
        fresh.append(now() - start)
        if j == 0:
            fields = {}
        for case in CASES:
            start = now()
            a = model.solve(case)
            repeat.append(now() - start)
            if j == 0:
                fields[case] = a
            else:
                np.testing.assert_allclose(a, fields[case], atol=1e-13, rtol=1e-9)
            if basis is not None:
                records.append((case, model.iterations, float(model.residual)))
        np.testing.assert_allclose(u, fields["eccentric"], atol=1e-13, rtol=1e-9)
        del model, g
    row = dict(
        unknowns=count,
        fresh_s=median(fresh),
        repeat_s=median(repeat),
        fresh_trials=fresh,
        repeat_trials=repeat,
    )
    if records:
        row["cg"] = records
    return row, fields


def study(n, c, bases, ops):
    g = Geometry(n, c)
    out = dict(
        cells_per_side=n,
        elements_per_strut=c.resolution // 3,
        face_size=c.face_size,
        elements=c.elements * n**3,
        free_dofs=g.size - len(g.fixed),
        methods={},
    )
    rows = out["methods"]
    reference = None
    for method in ("full", "exact_cg", "trained13", "trained10", "coarse10"):
        if method == "full" and n == 10:
            continue
        if method == "full":
            row, fields = test(n, c, None)
        elif method == "exact_cg":
            row, fields = test(n, c, ops["trained13"], bases["trained13"])
        else:
            row, fields = test(n, c, ops[method])
        if reference is None:
            reference = fields
        results = {}
        for case in CASES:
            u = fields[case]
            assert np.isfinite(u).all()
            np.testing.assert_allclose(u[3 * g.top + 2], g.profile(case), atol=1e-14)
            m = metrics(g, c, reference[case], u)
            if method == "exact_cg" and n != 10:
                assert (
                    max(m[k] for k in ("energy_norm", "reaction", "displacement"))
                    < 1e-8
                )
            if method == "trained13":
                assert (
                    m["displacement"] < 0.001
                    and m["energy_norm"] < 0.01
                    and m["reaction"] < 0.0002
                )
            results[case] = m
        row["cases"] = results
        rows[method] = row
        print(
            n,
            c.resolution,
            method,
            round(row["fresh_s"], 4),
            round(row["repeat_s"], 5),
            [
                round(results["eccentric"][k] * 100, 6)
                for k in ("displacement", "energy_norm", "reaction")
            ],
            flush=True,
        )
        if n == 10 and method == "trained13":
            np.savez(
                OUT / "transfer_10.npz",
                xyz=g.xyz,
                ddfem=fields["eccentric"].reshape(-1, 3),
                reference=reference["eccentric"].reshape(-1, 3),
            )
        del fields
    if n == 4 and c.resolution % 6 == 0:
        scaled = g.xyz * 6 / 0.01
        common = np.all(np.abs(scaled - np.rint(scaled)) < 1e-8, axis=1)
        np.savez(
            OUT / f"common_{c.resolution}.npz",
            xyz=g.xyz[common],
            **{k: u.reshape(-1, 3)[common] for k, u in reference.items()},
        )
    for name, row in rows.items():
        for kind in ("fresh", "repeat"):
            row[kind + "_over_13"] = row[kind + "_s"] / rows["trained13"][kind + "_s"]
    return out


def main():
    OUT.mkdir(exist_ok=True)
    report = dict(
        backend="Accelerate Cholesky" if backend() else "SciPy SuperLU",
        offline={},
        tests={},
    )
    coarse = np.load(ROOT / "basis.npz")["modes"]
    for r in (6, 9, 12, 15, 18):
        start = now()
        c = Cell(r)
        prep = now() - start
        start = now()
        V, s = train(c)
        training = now() - start
        bases = dict(
            trained13=V[:, :13],
            trained10=V[:, :10],
            coarse10=transfer(coarse, c.face_width),
        )
        np.savez(OUT / f"bases_{r}.npz", singular_values=s, **bases)
        start = now()
        ops = {"trained13": c.operators(bases["trained13"])}
        reduced = now() - start
        ops.update({k: c.operators(b) for k, b in bases.items() if k != "trained13"})
        report["offline"][r] = dict(
            cell_s=prep,
            train_s=training,
            reduced_s=reduced,
            fraction_13=float(s[:7] @ s[:7] / (s @ s)),
        )
        for n in ((4, 6, 10) if r == 12 else (4,)):
            out = study(n, c, bases, ops)
            report["tests"][f"{n}_{r}"] = out
            (OUT / "study.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
    fine = np.load(OUT / "common_18.npz")
    for r in (6, 12, 18):
        a = np.load(OUT / f"common_{r}.npz")
        np.testing.assert_allclose(a["xyz"], fine["xyz"], atol=1e-14)
        report["tests"][f"4_{r}"]["common_nodes_vs_18"] = {
            case: float(
                np.linalg.norm(a[case] - fine[case]) / np.linalg.norm(fine[case])
            )
            for case in CASES
        }
    (OUT / "study.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
