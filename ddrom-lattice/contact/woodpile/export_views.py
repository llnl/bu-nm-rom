"""Export a compact display copy from the verified FEM and DD-FEM checkpoints."""

import json
import shutil
import numpy as np
from finite import FACES, mesh, GRID
from volume_pod import collection
from volume_rule import apply
from weld_pod import layout


def read(p):
    return json.loads(p.read_text())


def exterior(e):
    faces = e[:, FACES].reshape(-1, 4)
    _, ix, counts = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    idx = ix[counts == 1]
    return faces[idx], idx // 6


def frames(folder, levels):
    h = read(folder / "history.json")
    assert h["grid"] == GRID == "uniform2"
    lookup = {round(r["strain"], 8): i for i, r in enumerate(h["states"])}
    return [folder / f"u{lookup[round(s, 8)]:03d}.npy" for s in levels]


def export(case, out):
    out.mkdir(parents=True, exist_ok=True)
    vol = case / "volume"
    guided = vol / "guided"
    ref = case / "condensed/guarded/fem8"
    config = read(guided / "protocol.json")
    audit = read(guided / "contact.json")
    assert audit["metrics"]["through"] == 0.50 and config["training_sizes"] == [2, 4, 6]
    levels = [r["strain"] for r in audit["matched"]]
    training = [
        0,
        0.1,
        0.2,
        0.25,
        0.275,
        0.30,
        0.325,
        0.35,
        0.375,
        0.4,
        0.425,
        0.45,
        0.475,
        0.5,
    ]
    data = {}
    summary = dict(
        training=training,
        levels=levels,
        components={},
        measurements=audit["metrics"],
        fem_onset=read(ref / "onset.json")["bracket"],
        retained=config["retained"],
        total=config["total"],
        types=len(config["counts"]),
        samples=audit["matched"],
        correction_at=config["shared_prefix"]["through"],
        counts={
            key: sum(
                m["instances"] for k, m in config["counts"].items() if k.startswith(key)
            )
            for key in ("weld", "straight", "face")
        },
    )
    added = {round(r["strain"], 8): r["coordinates"] for r in audit["checks"]}
    summary["coordinates"] = [added[round(s, 8)] for s in levels]
    mask = apply(6, dict(np.load(vol / "eqp_all.npz")))
    with np.load(vol / "all.npz") as bank:
        for key in ("weld_1165_3_19981_ply1", "straight_765_ply2"):
            part = next(p for p in collection(6, True) if p.key == key)
            _, e, *_ = mesh(6)
            ids = layout(6)[0] == part.owner
            order = np.full(e.max() + 1, -1, dtype=int)
            order[part.nodes] = np.arange(len(part.nodes))
            cells = order[e[ids]]
            assert cells.min() >= 0
            q, i = exterior(cells)
            np.testing.assert_array_equal(part.xyz, bank[key + "_xyz"])
            k = key.split("_")[0]
            data[k + "_nodes"] = part.xyz
            data[k + "_faces"] = q.astype(np.int32)
            data[k + "_modes"] = bank[key][:, :2].T.reshape(2, -1, 3)
            points = np.count_nonzero(mask[ids], axis=1)
            assert set(points.tolist()) <= {4, 8}
            data[k + "_samples"] = points[i].astype(np.int8)
            summary["components"][k] = dict(
                template=key,
                local_dofs=part.dofs.size,
                rank=config["ranks"][key],
                snapshots=int(bank[key + "_dimensions"][1]),
                retained=int(points.sum()),
                total=8 * len(points),
                instances=config["counts"][key]["instances"],
            )

    # Quantize the displacement on visible nodes only, to 0.025 micrometers.
    # All published metrics come from the unrounded double-precision solver states.
    def record(key, paths, nodes, columns):
        U = np.stack([np.load(p, mmap_mode="r")[nodes][:, columns] for p in paths])
        raw = np.rint(U * 40000)
        if np.max(abs(raw)) > 32767:
            raise ValueError("Visualization displacement exceeds the int16 range")
        data[key] = raw.astype(np.int16)

    for n, folder in [
        (2, case / "train"),
        (4, vol / "guarded4"),
        (6, vol / "contact6"),
        (8, guided / "ddfem8"),
    ]:
        if n < 8 and (vol / "motion.npz").is_file():
            # The compact model has no full training trajectories. Read only
            # the training panels of the display archive after both solves.
            from finite import HERE

            with np.load(HERE / "results/views.npz") as published:
                for name in published.files:
                    if name.startswith((f"body{n}", f"section{n}_")):
                        data[name] = published[name]
            if n == 6:
                key = summary["components"]["weld"]
                key["count6"] = sum(
                    p.key == key["template"] for p in collection(6, True)
                )
            continue
        x, e, *_ = mesh(n)
        q, idx = exterior(e)
        owner, weld, *_ = layout(n)
        exposed = ~np.any(np.all(abs(x[q, :2]) < 1e-10, axis=1), axis=1)
        nodes, ix = np.unique(q[exposed].ravel(), return_inverse=True)
        paths = frames(folder, training if n != 8 else levels)
        tag = f"body{n}"
        data[tag + "_x"] = x[nodes].astype(np.float32)
        data[tag + "_q"] = ix.reshape(-1, 4).astype(np.int32)
        data[tag + "_weld"] = weld[owner[idx[exposed]]]
        if n >= 6:
            choice = summary["components"]["weld"]
            selected = [
                part.owner
                for part in collection(n, True)
                if part.key == choice["template"]
            ]
            choice[f"count{n}"] = len(selected)
            data[tag + "_selected"] = np.isin(owner[idx[exposed]], selected)
        record(tag, paths, nodes, [0, 1, 2])
        if n < 6:
            continue
        for normal in (0, 1):
            if n == 6 and normal == 0:
                continue
            columns = [1 - normal, 2]
            cut = q[(abs(x[q, normal]) < 1e-10).all(1)]
            nodes, ix = np.unique(cut.ravel(), return_inverse=True)
            tag = f"section{n}_{normal}"
            data[tag + "_x"] = x[nodes][:, columns]
            data[tag + "_q"] = ix.reshape(-1, 4).astype(np.int32)
            record(tag, paths, nodes, columns)
            if n == 8:
                record(tag + "_fem", frames(ref, levels), nodes, columns)
    out.joinpath("summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(out / "views.npz", **data)
    for src, name in [
        (guided / "contact_loads.csv", "loads.csv"),
        (guided / "contact_checks.csv", "checks.csv"),
        (guided / "contact.json", "audit.json"),
        (guided / "protocol.json", "protocol.json"),
        (guided / "ddfem8/onset.json", "onset_ddfem.json"),
        (ref / "onset.json", "onset_fem.json"),
    ]:
        shutil.copyfile(src, out / name)
