"""Solve a finite woodpile or training coupon on a selected refined grid."""

import argparse
import hashlib
import json
import shutil
from finite import HERE, GRID, GRIDS, OUT, advance
from finite_onset import refine
from parallel_woodpile import workers
from simulate import ipc
from woodpile_fast import FastSpecimen


def factory(n):
    return FastSpecimen(
        n,
        None,
        None,
        condense=False,
        mixed=True,
        deferred=True,
        metis=True,
        densification=True,
    )


def run(n, onset=False, resume=False, stop=0.5, guard=False, long_snap=False):
    if GRID == "original":
        raise ValueError("Select an independent grid with WOODPILE_GRID")
    reference = OUT / ("condensed/guarded" if guard else "condensed/final")
    folder = {
        2: OUT / "train",
        4: OUT / "volume/coupon4",
        6: OUT / "volume/coupon6",
        (4, 8): OUT / "volume/coupon4x8",
        (8, 4): OUT / "volume/coupon8x4",
        8: reference / "fem8",
    }[n]
    coarse = json.loads((HERE / "schedule.json").read_text())
    levels = [s for s in coarse["requested_strains"] if s <= stop]
    if not levels or not 0 < stop <= 0.5:
        raise ValueError("Specify a positive compression up to 0.5")
    if (
        not resume
        and not (guard and n in (4, 6))
        and (folder / "history.json").exists()
    ):
        raise FileExistsError(f"Use --resume to continue {folder}")
    if guard and not resume:
        from corner_guard import start_for

        guard_start = start_for(n)

        if n == 8:
            origin = OUT / "condensed/final/fem8"
        elif n in (4, 6):
            origin = folder
            folder = origin.with_name(f"guarded{n}")
            if (folder / "history.json").exists():
                raise FileExistsError(folder)
        else:
            raise ValueError("Use a 4, 6 or 8 pitch sample for a guarded continuation")
        prefix = json.loads((origin / "history.json").read_text())
        prefix["states"] = [s for s in prefix["states"] if s["strain"] <= guard_start]
        assert prefix["states"][-1]["strain"] == guard_start
        prefix["phase_totals_s"] = {"prefix_online_s": prefix["states"][-1]["online_s"]}
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(len(prefix["states"])):
            for stem in ("dual", "u"):
                name = f"{stem}{i:03d}.npy"
                shutil.copyfile(origin / name, folder / name)
        (folder / "history.json").write_text(json.dumps(prefix, indent=2) + "\n")
        resume = True
    elif guard and n != 8:
        folder = folder.with_name(f"guarded{n}")
        if not (folder / "history.json").exists():
            raise ValueError("A guarded restart needs a completed checkpoint")
    if n == 8:
        reference.mkdir(parents=True, exist_ok=True)
        spec = {
            k: coarse[k]
            for k in (
                "pitches",
                "requested_strains",
                "mixed_precision",
                "deferred",
                "metis",
                "densification",
                "full_direct",
                "refresh",
                "ipc_threads",
            )
        }
        spec.update(grid=GRID, subdivisions=GRIDS[GRID], max_newton=1600)
        spec["ipc_threads"] = workers(4)
        spec["max_platen_iterations"] = 24
        spec["guard"] = guard
        if guard:
            from corner_guard import START, LIMIT

            spec.update(guard_after=START, guard_limit=LIMIT)
        (reference / "protocol.json").write_text(json.dumps(spec, indent=2) + "\n")
    ipc.set_num_threads(workers(4))

    def model(n):
        m = factory(n)
        m.guard_enabled = guard
        m.long_snap = long_snap
        return m

    for _ in advance(n, folder, None, levels, model_factory=model, resume=resume):
        pass
    if n == 8:
        spec["full_control_history_sha256"] = hashlib.sha256(
            (folder / "history.json").read_bytes()
        ).hexdigest()
        (reference / "protocol.json").write_text(json.dumps(spec, indent=2) + "\n")
    if onset:
        result = refine(folder.name, None, source=folder, model_factory=model)
        (folder / "onset.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result["bracket"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", choices=["2", "4", "6", "8", "4x8", "8x4"])
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--guard",
        action="store_true",
        help="Continue from the last prescribed unguarded level with the corner barrier",
    )
    p.add_argument(
        "--long-snap",
        action="store_true",
        help="Allow the same 1600 Newton steps on a coupon as on the full specimen",
    )
    p.add_argument("--onset", action="store_true")
    p.add_argument("--stop", type=float, default=0.5)
    args = p.parse_args()
    run(
        tuple(map(int, args.n.split("x"))) if "x" in args.n else int(args.n),
        args.onset,
        args.resume,
        args.stop,
        args.guard,
        args.long_snap,
    )
