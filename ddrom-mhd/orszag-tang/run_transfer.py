"""Run the frozen small-to-large study without loading a 6x6 reference field."""
import argparse
import hashlib
import json

import numpy as np

from transfer_cases import ROOT, BINS, folder, run
from transfer_data import TRAIN, VALIDATE, SCALES, FRAMES
from transfer_model import PATCHES, RANKS, TOLERANCE

GRIDS = (40,48,64,80,96,128)
SEARCH = (48,64,96)
TARGET = (6,0)
NTHREADS = 12
MODELS = ROOT/"models"


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def frozen():
    manifest = json.loads((MODELS/"frozen.json").read_text())
    if (manifest["train"] != list(map(list,TRAIN)) or
            manifest["validation"] != list(map(list,VALIDATE)) or
            tuple(manifest["frames"]) != FRAMES or tuple(manifest["scales"]) != SCALES or
            manifest["tolerance"] != TOLERANCE or any(n==6 for n,i in TRAIN+VALIDATE)):
        raise ValueError("Inconsistent small-domain training split")
    records = manifest["models"]
    expected = {f"{method}_p{p}_r{r}" for method in ("pod","ae") for p in PATCHES for r in RANKS}
    if len(records) != len(expected) or {m["name"] for m in records} != expected:
        raise ValueError("Missing or duplicate model")
    for m in records:
        if digest(MODELS/(m["name"]+".ot")) != m["sha256"]:
            raise ValueError("Frozen trial space has changed")
    return records


def plan(records):
    # Use only offline validation errors to preselect the two costly 128 runs.
    finalists = [min((m for m in records if m["method"]==kind),
                     key=lambda m:m["valid_fluctuation_error"]) for kind in ("pod","ae")]
    for c in GRIDS:
        yield c,None
        candidates = records if c in SEARCH else finalists if c==128 else []
        for m in candidates:
            yield c,m


def where(c,m):
    return folder(*TARGET,c)/("native" if m is None else m["name"])


def signature(c, m):
    return dict(model=None if m is None else m["sha256"],
                binary=digest(BINS/("native" if m is None else "ddfem")),
                cells=c,threads=NTHREADS,block=c)


def experiment(c,m,refresh=False):
    ref = signature(c,m)
    work = where(c,m)
    stamp = work/"signature.json"
    if not refresh and (work/"q100.bin").is_file() and (work/"stats.json").is_file():
        if stamp.is_file() and json.loads(stamp.read_text())==ref:
            return
    stamp.unlink(missing_ok=True)
    model = None if m is None else MODELS/(m["name"]+".ot")
    if model and digest(model)!=ref["model"]:
        raise ValueError("Changed model")
    run(*TARGET,c,c,NTHREADS,model=model)
    if signature(c,m)!=ref or (model and digest(model)!=ref["model"]):
        raise ValueError("Solver or model changed during integration")
    stamp.write_text(json.dumps(ref,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--cells",nargs="+",type=int,choices=GRIDS,default=GRIDS)
    args=parser.parse_args()
    experiments = [(c,m) for c,m in plan(frozen()) if c in args.cells]
    order=np.random.default_rng(7519).permutation(len(experiments))
    for i in order:
        experiment(*experiments[i],refresh=args.refresh)
