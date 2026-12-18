"""Construct a joint local training set using only small-domain snapshots."""
import argparse
import json

import numpy as np

from discrepancy_data import CLOSURE, VALID, fine
from vortex import layouts
from transfer_cases import ROOT, folder, read
from transfer_model import PATCHES, center

TRAIN = tuple((1, i) for i in CLOSURE) + ((3, 0),)
VALIDATE = tuple((1, i) for i in VALID)
SCALES = (512, 256, 128, 64)
FRAMES = tuple(range(5, 101, 5))


def snapshot(n, index, j):
    if (n, index) not in TRAIN+VALIDATE or j not in FRAMES:
        raise ValueError("Only designated small-domain trajectories may enter training")
    if n == 1:
        return fine(index).frame(j)[0, :4]
    if n != 3 or layouts(3)[1][index] != "train":
        raise ValueError("Unexpected split")
    path = folder(n, index, 512)/"native"
    stats = json.loads((path/"stats.json").read_text())
    if stats["frames"] != 101 or stats["stride"] != 5:
        raise ValueError("Incomplete training run")
    return read(path, n, 512, j)[:4]


def sample(q, p, budget, rng):
    h = q.shape[1]//p
    indices = rng.choice(h*h, min(h*h,budget), replace=False)
    a = q.reshape(4,h,p,h,p).transpose(1,3,0,2,4)[indices//h,indices%h]
    return center(a.reshape(len(a),4,p*p)).astype("f")


def cache(n, index):
    directory = ROOT/"samples"
    directory.mkdir(parents=True,exist_ok=True)
    rng = np.random.default_rng(2781+1000*n+index)
    batches = {p:[] for p in PATCHES}
    for j in FRAMES:
        q = snapshot(n,index,j)
        for cells in SCALES:
            if cells != 512:
                k = cells*n
                q = q.reshape(4,k,2,k,2).mean((2,4))
            for p in PATCHES:
                batches[p].append(sample(q, p, 64 if n==1 else 320, rng))
    for p,b in batches.items():
        np.save(directory/f"{n}_{index}_p{p}.npy", np.concatenate(b))
    print("Prepared", n, index, flush=True)


def samples(p, cases):
    if cases not in (TRAIN, VALIDATE):
        raise ValueError("Unexpected training or validation split")
    return np.concatenate([np.load(ROOT/f"samples/{n}_{i}_p{p}.npy") for n,i in cases]).astype(float)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", type=int, choices=[1,3])
    args = parser.parse_args()
    for n,i in TRAIN+VALIDATE:
        if args.domain is None or n == args.domain:
            cache(n,i)
