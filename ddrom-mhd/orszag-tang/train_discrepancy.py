"""Train local curl POD and Youngkyu graph decoders on paired fine defects."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from discrepancy_data import ROOT, MESHES, BUDGET, STRIDE, TRAIN, fine, pairs, tiles
from export_online import export
from ot_hyper import Config
from ot_pod import SharedPOD, _curl_features
from train_ot_graph import load_architecture, train


class Difference:
    """The moving reference is the analytic fine IC at zero and the lifted forecast later."""
    def __init__(self, root, i, mesh, p):
        if i not in TRAIN:
            raise ValueError("Training split violation")
        self.case = fine(i, p)
        self.index, self.p = i, p
        self.model, self.frames = self.case.model, self.case.frames
        self.b = pairs(root, i, mesh)

    def check_initial(self):
        self.case.check_initial()

    def frame(self, j):
        if j == 0:
            return np.zeros(self.model.shape)
        if j % STRIDE or not 0 < j < self.frames:
            raise ValueError("Unpaired time")
        return self.case.frame(j) - tiles(self.b[j//STRIDE-1], self.p)


def fit(architecture, root, mesh):
    p, r = 16, 20
    directory = root/f"m{mesh}"
    cases = [Difference(root, i, mesh, p) for i in TRAIN]
    train(architecture, None, directory, TRAIN, p, r, 20, 64, 1200, STRIDE, 721, cases=cases,
          provenance=dict(quantity="q512 - lift(q_macro)", mesh=mesh, cfl=.30))
    stem = directory/f"p{p}_r{r}"
    stem.mkdir(exist_ok=True)
    pod = SharedPOD.load(stem.with_suffix(".pod.npz"))
    pod.save(stem/"pod.npz")
    (stem/"silu2.npz").write_bytes(stem.with_suffix(".graph.npz").read_bytes())
    with np.load(stem/"silu2.npz", allow_pickle=False) as f:
        (stem/"training.json").write_text(f["meta"].item()+"\n")
    rows = []
    for c in cases:
        for j in range(STRIDE, c.frames, STRIDE):
            x = _curl_features(c.model, c.frame(j)).reshape(c.model.shape[0], -1)
            rows.append((x @ pod.basis[:, :r]).ravel())
    _, s, vt = np.linalg.svd(np.stack(rows), full_matrices=False)
    np.savez(stem/"spatial.npz", modes=vt.T.copy(), singular=s)
    for network in ("linear", "silu2"):
        cfg = Config(p, r, network, 32, 64, 64, 1)
        export(root/"packages"/f"m{mesh}_{network}.ot", cfg, directory)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--meshes", nargs="+",type=int,default=MESHES+BUDGET)
    args = ap.parse_args()
    torch.set_num_threads(1)
    cls = load_architecture(args.archive)
    for mesh in args.meshes:
        fit(cls,args.root,mesh)
