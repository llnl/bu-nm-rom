"""Package the trained columns and the six-pitch predictor increments only."""

import argparse
import json
import shutil
from pathlib import Path
import numpy as np
from finite import HERE, OUT, mesh
from simulate import PITCH
from volume_pod import ROOT, family_name, collection
from volume_solve import sha
from contact_coupon import fit

FILES = ("all.npz", "eqp_all.npz", "motion.npz", "late.npz")


def pack(folder):
    cfg = json.loads((HERE / "schedule.json").read_text())
    folder.mkdir(parents=True, exist_ok=False)
    data = dict(np.load(ROOT / "all.npz"))
    assert data["sizes"].tolist() == [2, 4, 6]
    # Keep exact double-precision vectors. Discard unused trailing columns.
    for key in sorted({p.key for n in data["sizes"] for p in collection(int(n), True)}):
        family = family_name(key, data[key + "_xyz"])
        rank = cfg["ranks"].get(key, cfg["ranks"][family])
        data[key] = data[key][:, :rank]
    np.savez_compressed(folder / "all.npz", **data)
    shutil.copyfile(ROOT / "eqp_all.npz", folder / "eqp_all.npz")
    src = ROOT / "coupon6"
    h = json.loads((src / "history.json").read_text())
    assert h["pitches"] == 6
    x = mesh(6)[0]
    probe = (x[:, 2] < 1e-9) & np.isclose(x[:, 1], 2 * PITCH)
    motion = {}
    keys = []
    prev = np.load(src / "u000.npy")
    for i, (a, b) in enumerate(zip(h["states"], h["states"][1:])):
        if b["strain"] > float(data["six_stop"]):
            break
        u = np.load(src / f"u{i + 1:03d}.npy")
        delta = u - prev
        if (
            not a["parallel_stencils_in_quarter"]
            and abs(delta[:, :2]).max() > 0.25 * PITCH
        ):
            motion[f"jump{len(keys)}"] = delta
            keys.append((a["strain"], b["strain"]))
        if "row" not in motion and delta[probe, 1].mean() < -0.25 * PITCH:
            motion["row"] = delta
        prev = u
    assert "row" in motion
    np.savez_compressed(folder / "motion.npz", levels=np.array(keys), **motion)
    src = ROOT / "contact6"
    h = json.loads((src / "history.json").read_text())
    assert h["pitches"] == 6
    late = [
        (r["strain"], np.load(src / f"u{i:03d}.npy"))
        for i, r in enumerate(h["states"])
        if r["strain"] > 0.45 and r["parallel_stencils_in_quarter"]
    ]
    np.savez_compressed(
        folder / "late.npz",
        strain=[s for s, u in late],
        fields=np.stack([u for s, u in late]),
    )
    manifest = {name: sha(folder / name) for name in FILES}
    manifest["schedule.json"] = sha(HERE / "schedule.json")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def restore(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    for name in FILES + ("schedule.json",):
        path = (HERE if name == "schedule.json" else folder) / name
        if sha(path) != manifest[name]:
            raise ValueError(f"Changed model input {name}")
    OUT.mkdir(parents=True, exist_ok=False)
    ROOT.mkdir()
    for name in FILES[:3]:
        shutil.copyfile(folder / name, ROOT / name)
    # Refit the late POD from the original six-pitch displacements. These
    # snapshots also let the audit independently check the added subspaces.
    late = ROOT / "contact6"
    late.mkdir()
    rows = []
    with np.load(folder / "late.npz") as data:
        for i, (s, u) in enumerate(zip(data["strain"], data["fields"], strict=True)):
            np.save(late / f"u{i:03d}.npy", u)
            rows.append(dict(strain=float(s), use_for_contact_modes=True))
    (late / "training.json").write_text(json.dumps(rows, indent=2) + "\n")
    fit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pack", "restore"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    (pack if args.action == "pack" else restore)(args.folder)
