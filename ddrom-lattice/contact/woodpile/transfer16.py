"""Transfer the frozen uniform2 coupon bases and empirical rule to a 16-pitch specimen."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from contact_coupon import augment
from corner_guard import START, LIMIT
from finite import GRID, HERE, advance
import shutil
from refined_fem import factory
from simulate import ipc
from volume_block import DirectModel
from volume_pod import ROOT, build, describe
from volume_rule import apply
from volume_solve import sha

N = 16
# A snap of multiple bottom rows can span more than 1,600 line-search steps.
# Allow the descent to continue. Keep the residual and contact tests unchanged.
MAX_NEWTON = 6400
TARGET = ROOT / "compression16"
MODELS = ("base", "contact")
FILES = {
    "basis": "all.npz",
    "contact_basis": "contact_modes.npz",
    "rule": "eqp_all.npz",
}


class PackedModel(DirectModel):
    """Use only packed block operators after the reference projection."""

    packed_only = True
    max_newton = MAX_NEWTON


def read(path):
    return json.loads(path.read_text())


def source():
    """Inputs for both the compact pretrained and freshly fitted routes."""
    if GRID != "uniform2":
        raise ValueError("Select WOODPILE_GRID=uniform2")
    cfg = read(HERE / "schedule.json")
    cfg.update(
        grid=GRID,
        training_sizes=[2, 4, 6],
        max_platen_iterations=160,
        strict=False,
        condense=True,
    )
    for key, filename in FILES.items():
        cfg[key + "_sha256"] = sha(ROOT / filename)
    return cfg


def transfer(cfg, model):
    """No target snapshots, 8-pitch checkpoints, predictors or online updates."""
    tic = perf_counter()
    data = dict(np.load(ROOT / FILES["basis"]))
    if model not in MODELS or list(data["sizes"]) != cfg["training_sizes"]:
        raise ValueError("Invalid model or coupon sizes")
    ranks = cfg["ranks"]
    if model == "contact":
        data, ranks = augment(data, ranks, dict(np.load(ROOT / FILES["contact_basis"])))
    T, blocks = build(N, data, ranks)
    mask = apply(N, dict(np.load(ROOT / FILES["rule"])))
    groups = describe(blocks)
    if len(groups) != 32:
        raise ValueError("Different component templates on the target mesh")
    info = dict(
        model=model,
        grid=GRID,
        pitches=N,
        training_sizes=cfg["training_sizes"],
        hashes={key: cfg[key + "_sha256"] for key in FILES},
        requested_strains=cfg["requested_strains"],
        ranks=ranks,
        templates=len(groups),
        components=groups,
        instances=dict(Counter(b.piece.key.split("_")[0] for b in blocks)),
        coordinates=T.shape[1],
        free=sum(len(b.dofs) for b in blocks),
        trial_nonzeros=T.nnz,
        retained=int(np.count_nonzero(mask)),
        total=mask.size,
        guard_after=START,
        guard_limit=LIMIT,
        transfer_s=perf_counter() - tic,
    )
    return T, blocks, mask, info


def full_model(n):
    m = factory(n)
    m.guard_enabled = m.long_snap = True
    if n == N:
        m.max_newton = MAX_NEWTON
    return m


def solve(root, model, stop, resume):
    through_contact = model == "base" and stop is None
    if stop is None:
        stop = 0.5
    cfg = source()
    if stop <= 0 or stop not in cfg["requested_strains"]:
        raise ValueError(f"Choose a positive endpoint from {cfg['requested_strains']}")
    levels = [s for s in cfg["requested_strains"] if s <= stop]
    dest = root / ("fem16" if model == "fem" else model)
    if resume:
        hist = read(dest / "history.json")
        if hist["states"][-1]["strain"] >= stop:
            raise ValueError("Choose a later endpoint to resume")
    else:
        dest.mkdir(parents=True, exist_ok=False)
    T = None
    make = full_model
    if model != "fem":
        T, blocks, mask, info = transfer(cfg, model)
        print(
            "Transferred",
            model,
            info["instances"],
            T.shape,
            info["retained"],
            flush=True,
        )
        path = dest / "protocol.json"
        if resume:
            saved = read(path)
            if any(saved[k] != info[k] for k in info if k != "transfer_s"):
                raise ValueError("Restart transfer protocol changed")
        else:
            path.write_text(json.dumps(info, indent=2) + "\n")

        def make(n):
            m = PackedModel(n, T, blocks, mask, cfg["strict"], cfg["condense"])
            m.padding = cfg["padding"] if model == "base" else cfg["late_padding"]
            m.guard_enabled = m.long_snap = True
            m.max_platen_iterations = cfg["max_platen_iterations"]
            print("Packed material entries", m.assembly.linear.values.size, flush=True)
            return m

    for _ in advance(N, dest, T, levels, model_factory=make, resume=resume):
        if (
            through_contact
            and read(dest / "history.json")["states"][-1][
                "parallel_stencils_in_quarter"
            ]
        ):
            return
    if through_contact:
        raise ValueError("No parallel contact detected along the base trajectory")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def compare_inputs(original, current):
    for k in current:
        if k != "transfer_s" and current[k] != original[k]:
            raise ValueError(f"Changed transfer input {k}")


STEP = 0.00125


def paths(root, model):
    return root / model, root / ("onset_" + model)


def check_start(root, model):
    origin, dest = paths(root, model)
    fine = read(dest / "history.json")
    initial = read(dest / "start.json")
    i = initial["index"]
    assert fine["states"][: i + 1] == read(origin / "history.json")["states"][: i + 1]
    for j in (i - 1, i):
        for field in ("u", "dual"):
            key = f"{field}{j:03d}.npy"
            assert sha(origin / key) == sha(dest / key)
    return initial, fine


def refine_onset(root, model, resume):
    cfg = source()
    origin, dest = paths(root, model)
    if not resume:
        h = read(origin / "history.json")
        first = next(
            i for i, r in enumerate(h["states"]) if r["parallel_stencils_in_quarter"]
        )
        assert first >= 2
        i = first - 1
        a, b = [r["strain"] for r in h["states"][i : first + 1]]
        n = int(np.ceil((b - a) / STEP - 1e-9))
        h["states"] = h["states"][: i + 1]
        h["phase_totals_s"] = {}
        dest.mkdir(exist_ok=False)
        for j in (i - 1, i):
            for field in ("u", "dual"):
                key = f"{field}{j:03d}.npy"
                shutil.copyfile(origin / key, dest / key)
        save(
            dest / "start.json",
            dict(
                index=i, open=a, loaded=b, levels=np.linspace(a, b, n + 1)[1:].tolist()
            ),
        )
        save(dest / "history.json", h)
    initial, h = check_start(root, model)
    T = None
    factory = full_model
    if model == "base":
        T, blocks, mask, info = transfer(cfg, model)
        compare_inputs(read(origin / "protocol.json"), info)

        def factory(n):
            m = PackedModel(n, T, blocks, mask, cfg["strict"], cfg["condense"])
            m.padding = cfg["padding"]
            m.guard_enabled = m.long_snap = True
            m.max_platen_iterations = cfg["max_platen_iterations"]
            return m

    if not h["states"][-1]["parallel_stencils_in_quarter"]:
        for _ in advance(
            N, dest, T, initial["levels"], resume=True, model_factory=factory
        ):
            h = read(dest / "history.json")
            if h["states"][-1]["parallel_stencils_in_quarter"]:
                break
    rows = h["states"][initial["index"] :]
    assert (
        rows[-1]["parallel_stencils_in_quarter"]
        and not rows[-2]["parallel_stencils_in_quarter"]
    )
    assert 0 < rows[-1]["strain"] - rows[-2]["strain"] <= STEP + 1e-10
    result = dict(
        open=rows[-2]["strain"],
        loaded=rows[-1]["strain"],
        pairs=rows[-1]["pairs"],
        extra_s=rows[-1]["online_s"] - rows[0]["online_s"],
        increments=len(rows) - 1,
    )
    save(dest / "bracket.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["fem", "base"])
    parser.add_argument("--output", type=Path, default=TARGET)
    parser.add_argument("--stop", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--onset", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep trajectory checks enabled")
    ipc.set_num_threads(4)
    if args.onset:
        refine_onset(
            args.output, "fem16" if args.model == "fem" else "base", args.resume
        )
    else:
        solve(args.output, args.model, args.stop, args.resume)
