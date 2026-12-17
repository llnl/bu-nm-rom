"""Compare core counts within each solver at fixed resolution and loading."""

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

from finite import HERE, GRID, OUT, advance
from finite_onset import refine
from parallel_woodpile import workers
from refined_fem import factory
from simulate import ipc
from volume_block import DirectModel
from volume_pod import build
from volume_rule import apply
from woodpile_schur import library


def read(file):
    return json.loads(file.read_text())


def run(folder, model, pitches, contact=False):
    threads = workers(1)
    ipc.set_num_threads(threads)
    cfg = read(HERE / "schedule.json")
    levels = cfg["requested_strains"][: 11 if contact else 3]
    assert GRID == "uniform2" and levels[:3] == [0, 0.025, 0.05]
    if contact:
        assert levels[-1] == 0.3
    out = folder / model / f"t{threads}"
    out.mkdir(parents=True, exist_ok=False)
    lib = library()
    backend = "scipy" if lib is None else "pardiso" if lib.pardiso else "accelerate"
    start = time.perf_counter()
    T = None
    make = factory
    if model == "ddfem":
        folder0 = HERE / "pretrained"
        with np.load(folder0 / "all.npz") as z:
            T, blocks = build(pitches, dict(z), cfg["ranks"])
        with np.load(folder0 / "eqp_all.npz") as z:
            mask = apply(pitches, dict(z))

        def make(n):
            return DirectModel(n, T, blocks, mask, False, True)

    for _ in advance(pitches, out, T, levels, model_factory=make):
        pass
    wall = time.perf_counter() - start
    hist = read(out / "history.json")
    states = hist["states"]
    assert [s["strain"] for s in states if s["strain"] in levels] == levels
    onset = None
    if contact:
        OUT.mkdir(parents=True, exist_ok=True)
        onset = refine(model, T, source=out, model_factory=make)
        (out / "onset.json").write_text(json.dumps(onset, indent=2) + "\n")
    else:
        assert not any(s["parallel_stencils_in_quarter"] for s in states)
    assert max(s["residual"] for s in states) < 2.05e-7
    stats = hist["phase_totals_s"]
    result = dict(
        backend=backend,
        host=socket.gethostname(),
        threads=threads,
        grid=GRID,
        model=model,
        pitches=pitches,
        levels=[s["strain"] for s in states],
        onset=onset["bracket"] if onset else None,
        pairs=onset["states"][-1]["pairs"] if onset else [],
        job=os.getenv("SLURM_JOB_ID"),
        coordinates=hist["coordinates"],
        peak_residual=max(s["residual"] for s in states),
        evaluations=sum(s["newton_evaluations"] for s in states),
        loads=[s["load_N"] for s in states],
        online_s=states[-1]["online_s"],
        tangent_s=stats["tangent"],
        linear_s=stats["projection_and_factorization"],
        search_s=stats["ccd_and_search"],
        wall_s=wall,
    )
    (out / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


def compare(folder):
    summary = []
    for model in ("fem", "ddfem"):
        path = folder / model
        base = read(path / "t1/timing.json")
        for p in sorted(
            path.glob("t*/timing.json"), key=lambda v: int(v.parent.name[1:])
        ):
            row = read(p)
            for key in (
                "host",
                "backend",
                "pitches",
                "levels",
                "model",
                "coordinates",
                "grid",
                "onset",
                "pairs",
                "job",
            ):
                assert row[key] == base[key], key
            uerr = 0.0
            for i in range(1, len(row["levels"])):
                a = np.load(path / f"t1/u{i:03d}.npy")
                b = np.load(p.parent / f"u{i:03d}.npy")
                uerr = max(uerr, float(np.linalg.norm(a - b) / np.linalg.norm(a)))
            diff = np.asarray(row["loads"]) - base["loads"]
            ferr = float(np.linalg.norm(diff) / np.linalg.norm(base["loads"]))
            row.update(
                speedup=base["online_s"] / row["online_s"],
                displacement_change=uerr,
                load_change=ferr,
            )
            assert max(uerr, ferr) < 1.0e-5, row
            print(
                f"{model:6} {row['threads']:2d} cores   {row['online_s']:.3f} s   {row['speedup']:.3f}x   changes in force {ferr:.2e} and field {uerr:.2e}"
            )
            summary.append(row)
    assert [r["threads"] for r in summary if r["model"] == "fem"] == [
        r["threads"] for r in summary if r["model"] == "ddfem"
    ]
    (folder / "scaling.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fem", "ddfem", "compare"])
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--contact",
        action="store_true",
        help="Extend through 30% and refine first contact separately",
    )
    parser.add_argument("--pitches", type=int, choices=(2, 4, 8), default=4)
    args = parser.parse_args()
    if not __debug__:
        sys.exit("Use Python without -O for scaling checks")
    if args.action == "compare":
        compare(args.folder)
    else:
        run(args.folder, args.action, args.pitches, args.contact)
