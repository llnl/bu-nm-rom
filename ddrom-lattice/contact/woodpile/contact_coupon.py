"""Extend the smaller six-pitch training run and learn densification modes."""

from collections import defaultdict
import json
from time import perf_counter
import shutil
import numpy as np

from finite import HERE, GRID, advance
from refined_fem import factory
from parallel_woodpile import workers
from simulate import ipc
from volume_pod import ROOT, collection, transforms, family_name, affine
from volume_solve import sha


def continue_coupon():
    if GRID != "uniform2":
        raise ValueError("Use the fully refined grid")
    ipc.set_num_threads(workers(4))
    target = ROOT / "contact6"
    if not target.exists():
        shutil.copytree(ROOT / "guarded6", target)

    def model(n):
        m = factory(n)
        m.guard_enabled = True
        m.long_snap = True
        return m

    for _ in advance(6, target, None, [0.475, 0.5], resume=True, model_factory=model):
        pass


def train(data, ranks):
    """Augment the original ranks with the missing parts of late six-pitch fields."""
    folder = ROOT / "contact6"
    if (folder / "training.json").exists():
        rows = json.loads((folder / "training.json").read_text())
        selected = [
            i
            for i, r in enumerate(rows)
            if r["use_for_contact_modes"] and r["strain"] > 0.45
        ]
        assert rows[selected[-1]]["strain"] == 0.5
        paths = [folder / f"u{i:03d}.npy" for i in selected]
    else:
        h = json.loads((folder / "history.json").read_text())
        assert h["grid"] == GRID and h["pitches"] == 6
        selected = [
            i
            for i, r in enumerate(h["states"])
            if r["strain"] > 0.45 and r["parallel_stencils_in_quarter"]
        ]
        assert h["states"][selected[-1]]["strain"] == 0.5
        paths = [folder / f"u{i:03d}.npy" for i in selected]
    U = np.stack([np.load(p).ravel() for p in paths], axis=1)
    samples = defaultdict(list)
    parts = {}
    for p in collection(6, True):
        k = p.key
        parts[k] = p
        x = p.signs[:, None] * U[p.dofs]
        for i, s in transforms(p):
            samples[k].append(s[:, None] * x[i])
    out = {}
    for k, p in parts.items():
        family = family_name(k, p.xyz)
        n = ranks.get(k, ranks[family])
        V = np.column_stack((affine(p.xyz), data[k][:, :n]))
        A = np.column_stack(samples[k])
        for _ in range(2):
            A -= V @ (V.T @ A)
        U0, s, _ = np.linalg.svd(A, full_matrices=False)
        limit = dict(weld=16, straight=10, short=6, face=3)[family]
        out[k] = U0[:, : min(limit, int(np.sum(s > 1.0e-9)))]
    return out, {p.name: sha(p) for p in paths}


def augment(data, initial, extra):
    extended = dict(data)
    ranks = dict(initial)
    for k, add in extra.items():
        family = family_name(k, data[k + "_xyz"])
        n = initial.get(k, initial[family])
        extended[k] = np.column_stack((data[k][:, :n], add))
        ranks[k] = extended[k].shape[1]
    return extended, ranks


def fit():
    cfg = json.loads((HERE / "schedule.json").read_text())
    start = perf_counter()
    extra, hashes = train(dict(np.load(ROOT / "all.npz")), cfg["ranks"])
    np.savez(ROOT / "contact_modes.npz", **extra)
    meta = dict(
        samples=hashes,
        added={k: v.shape[1] for k, v in extra.items()},
        basis=sha(ROOT / "all.npz"),
        training_s=perf_counter() - start,
    )
    (ROOT / "contact_modes.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta, flush=True)


if __name__ == "__main__":
    continue_coupon()
    fit()
