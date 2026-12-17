"""Extra checks for 8 × 8 cases produced by run.sh. Run from the woodpile directory."""

from pathlib import Path
import hashlib
import json
import argparse
import csv
import numpy as np
from finite import Specimen, parallel_contact
from corner_guard import evaluate
from parallel_woodpile import workers
from simulate import ipc


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def onset(p):
    d = read(p / "onset.json")
    states = d["states"]
    assert all(r["parallel_stencils_in_quarter"] == 0 for r in states[:-1])
    assert (
        states[-1]["pairs"] == [[3, 5]]
        and 0 < states[-1]["minimum_parallel_gap_mm"] < 0.0015
    )
    np.testing.assert_allclose(
        d["bracket"], [s["strain"] for s in states[-2:]], rtol=0, atol=2e-14
    )
    assert 0 < np.diff(d["bracket"])[0] <= 0.001250000001
    return d["bracket"]


def check(case):
    root = Path("runs") / case
    rom = root / "volume/guided"
    config = read(rom / "protocol.json")
    audit = read(rom / "contact.json")
    stats = audit["metrics"]
    assert stats["through"] == 0.5
    assert config["training_sizes"] == [2, 4, 6]
    assert (
        config["requested_strains"] == read(Path("schedule.json"))["requested_strains"]
    )
    paths = [root / "condensed/guarded/fem8", rom / "ddfem8"]
    a, b = [read(p / "history.json") for p in paths]
    assert a["coordinates"] == 315562 and all(
        q["quarter_elements"] == 73728 for q in (a, b)
    )
    steps = [
        {round(r["strain"], 8): i for i, r in enumerate(d["states"])} for d in (a, b)
    ]
    levels = config["requested_strains"]
    assert len(levels) == 20
    assert all(set(levels).issubset(s.keys()) for s in steps)
    model = Specimen(8)
    model.guard_enabled = True
    weights = np.prod(1 + (np.abs(model.x[:, :2]) > 1e-10).astype(int), axis=1)

    def sqnorm(x):
        return np.sum(weights * np.sum(x * x, axis=1))

    residuals = []
    fields = []
    for strain in levels:
        (fi, ri) = (idx[strain] for idx in steps)
        r, s = a["states"][fi], b["states"][ri]
        (U, V) = [np.load(p / f"u{i:03d}.npy") for p, i in zip(paths, (fi, ri))]
        reactions = []
        for p, i, row, field in zip(paths, (fi, ri), (r, s), (U, V)):
            D = np.load(p / f"dual{i:03d}.npy")
            assert np.isfinite(D).all() and D.min() >= 0
            top, bottom = 4 * D.sum(axis=1)
            np.testing.assert_allclose(
                [top, bottom], [row["load_N"], row["support_N"]], rtol=1e-7, atol=1e-10
            )
            assert abs(top - bottom) / max(1, top) < 5e-5
            reactions.append(float(top))
            y = (model.x + field)[model.nodes]
            col = ipc.NormalCollisions()
            col.build(model.cm, y, model.dhat)
            count, gap, pairs = parallel_contact(model, field.ravel(), col)
            assert bool(count) == bool(row["parallel_stencils_in_quarter"])
            assert [list(pair) for pair in pairs] == row["pairs"]
            if count:
                assert 0 < gap < model.dhat
                np.testing.assert_allclose(
                    gap, row["minimum_parallel_gap_mm"], rtol=0, atol=1e-11
                )
            if p == paths[0]:
                u = field.ravel()
                energy, f, _, J, _ = model.body.eval(u, False)
                assert np.isfinite(energy) and J > 0
                E, extra, _ = evaluate(model, u, row["travel_mm"])
                assert np.isfinite(E)
                if extra is not None:
                    f += extra
                if len(col):
                    f[model.dofs] += model.B.gradient(col, model.cm, y)
                f[3 * model.nodes + 2] += D[0] - D[1]
                rr = float(np.linalg.norm(f[model.free]) / max(1, top / 4))
                assert rr < 2.05e-7, (strain, rr)
                residuals.append(rr)
        err = float(np.sqrt(sqnorm(V - U) / sqnorm(U))) if strain else None
        fields.append(
            dict(
                strain=strain,
                full_N=reactions[0],
                dd_N=reactions[1],
                displacement_error=err,
                full_reassembled_residual=residuals[-1],
                full_min_J_bound=r["min_J_bound"],
                dd_min_J_bound=s["min_J_bound"],
                full_min_gap_mm=r["minimum_parallel_gap_mm"],
                dd_min_gap_mm=s["minimum_parallel_gap_mm"],
                full_cumulative_seconds=r["online_s"],
                dd_cumulative_seconds=s["online_s"],
            )
        )
    F, G = np.array([[r["full_N"], r["dd_N"]] for r in fields]).T
    error = float(
        np.sqrt(sum((a - b) ** 2 for a, b in zip(F, G)) / sum(a * a for a in F))
    )
    speedup = (
        fields[-1]["full_cumulative_seconds"] / fields[-1]["dd_cumulative_seconds"]
    )
    np.testing.assert_allclose(
        [error, fields[-1]["displacement_error"], speedup],
        [stats[k] for k in ("curve_error", "final_field_error", "speedup")],
        atol=1e-12,
        rtol=1e-10,
    )
    assert all(h["states"][-1]["pairs"] == [[1, 3], [3, 5]] for h in (a, b))
    report = dict(
        full_history_sha256=sha(paths[0] / "history.json"),
        dd_history_sha256=sha(paths[1] / "history.json"),
        full_onset=onset(paths[0]),
        dd_onset=onset(paths[1]),
        full_peak_reassembled_residual=max(residuals),
        dd_peak_projected_residual=stats["peak_reassembled_residual"],
        full_seconds=fields[-1]["full_cumulative_seconds"],
        dd_seconds=fields[-1]["dd_cumulative_seconds"],
        full_final_N=float(F[-1]),
        dd_final_N=float(G[-1]),
        speedup=speedup,
        relative_load_curve_error=error,
        final_displacement_error=fields[-1]["displacement_error"],
        peak_rebuilt_subspace_error=stats["peak_rebuild_error"],
        full_min_J_bound=min(r["full_min_J_bound"] for r in fields),
        dd_min_J_bound=min(r["dd_min_J_bound"] for r in fields),
        full_final_gap_mm=fields[-1]["full_min_gap_mm"],
        dd_final_gap_mm=fields[-1]["dd_min_gap_mm"],
        updates=sum(1 for row in audit["checks"] if row["added"]),
        coordinates=stats["final_modes"],
        points=config["retained"],
        full_max_relative_imbalance=audit["fem"]["max_relative_reaction_imbalance"],
        dd_max_relative_imbalance=audit["rom"]["max_relative_reaction_imbalance"],
        full_intersections=audit["fem"]["surface_intersections"],
        dd_intersections=audit["rom"]["surface_intersections"],
    )
    assert report["updates"] == 8 and report["coordinates"] == 38918
    assert min(report["full_min_J_bound"], report["dd_min_J_bound"]) > 0
    assert report["full_intersections"] == report["dd_intersections"] == 0
    with (root / "independent.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(fields[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(fields)
    (root / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(case, report, flush=True)


if __name__ == "__main__":
    ipc.set_num_threads(workers(4))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cases", nargs="+", help="Case names under runs/ after the verify stage"
    )
    for case in parser.parse_args().cases:
        if not case or Path(case).name != case or case == "..":
            parser.error("Use case names without directory components")
        check(case)
