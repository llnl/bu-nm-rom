"""Offline exports for the standalone C++ driver. No test fields in the model file."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np

from ddom_ot import OTDDFOMModel
from vortex_native import NativeCase
from ot_graph import Graph
from ot_hyper import Config, load_trial, window_positions
from ot_patches import PatchDecoder
from ot_pod import SharedPOD, _curl_features


def fit_long(root, folder, p, r, train=(0, 120), stride=1):
    """Use existing t=1 local POD graphs. Fit stacked patch modes on training states."""
    stem = f"p{p}_r{r}"
    original = root/"pareto/models"
    dest = folder/stem
    dest.mkdir(exist_ok=True, parents=True)
    basis = SharedPOD.load(original/f"{stem}.pod.npz")
    path = original/f"{stem}.graph.npz"
    g = Graph.load(path)
    if set(g.meta["train"]) != set(train):
        raise ValueError("Inconsistent training split")
    basis.save(dest/"pod.npz")
    (dest/"silu2.npz").write_bytes(path.read_bytes())
    (dest/"training.json").write_text(json.dumps(g.meta, indent=2)+"\n")
    rows = []
    for i in train:
        case = NativeCase(root/"vortex512", 1, i, 512, p, 101)
        q0 = case.frame(0)
        for j in range(stride, case.frames, stride):
            features = _curl_features(case.model, case.frame(j)-q0).reshape(len(q0), -1)
            rows.append((features @ basis.basis[:, :r]).ravel()/j)
    _, s, vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    np.savez(dest/"spatial.npz", modes=vt.T.copy(), singular=s)
    print(stem, len(rows), "snapshots", flush=True)


def export(path, cfg, models, n=512):
    p, r, d = cfg.patch, cfg.rank, cfg.dimension
    if d < 1:
        raise ValueError("The standalone online solver uses coupled patch modes")
    m = OTDDFOMModel(n, n, n//p, n//p, vortex=True)
    pod, graph, modes = load_trial(models, cfg, -1)
    info = json.loads((models/f"p{p}_r{r}"/"training.json").read_text())
    if graph is None:
        pod = pod.truncate(r)
    if modes.shape != (m.shape[0]*r, d):
        raise ValueError("Unavailable mode count")
    origins, _, _ = window_positions(m, cfg)
    dec = PatchDecoder(m, np.zeros(m.shape), pod)
    depth = len(graph.layers) if graph else 0
    act = {"silu": 1, "sigmoid": 2, "tanh": 3}[graph.activation] if graph else 0
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("wb") as f:
        f.write(b"OTDD0001")
        f.write(struct.pack("<10id", n, p, r, pod.rank, d, cfg.windows, depth, act,
                            cfg.iterations, len(info["train"]), cfg.ridge))
        np.asarray(info["train"], "<i4").tofile(f)
        np.asarray(origins, "<i4").tofile(f)
        for a in (dec.local, dec.edges[0][2], dec.edges[1][2], modes):
            np.asarray(a, "<f8").tofile(f)
        if graph:
            np.asarray(graph.scale, "<f8").tofile(f)
            for w, b in graph.layers:
                f.write(struct.pack("<i", len(b)))
                np.asarray(w, "<f8").tofile(f)
                np.asarray(b, "<f8").tofile(f)
    path.with_suffix(".json").write_text(json.dumps(
        dict(config=vars(cfg), training=info, cells=n), indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--models", type=Path, default=Path("results/t1/models"))
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--plan", type=Path, default=Path("online.json"))
    ap.add_argument("--out", type=Path, default=Path("results/t1/packages"))
    args = ap.parse_args()
    configs = {key: Config(**item) for key, item in json.loads(args.plan.read_text()).items()}
    if args.fit:
        for p, r in sorted({(c.patch, c.rank) for c in configs.values()}):
            fit_long(args.root, args.models, p, r)
    for key, cfg in configs.items():
        export(args.out/(key+".ot"), cfg, args.models)
