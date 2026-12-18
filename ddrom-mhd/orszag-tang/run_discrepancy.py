"""Time independent C++ forecasts, score only completed endpoints and compare paired controls."""
import argparse
import json
from pathlib import Path

import numpy as np

from discrepancy_data import ROOT, MESHES, TEST
from native_t1 import case
from ot_labels import AUTOENCODER, POD
from run_vortex_tiled import stats
from run_online import invoke

NATIVE = Path("results/t1")
FIELDS = ["density", "mom_x", "mom_y", "energy", "Bx", "By"]


def name(family, mode, mesh):
    return f"{family} {mesh}" if mode == "control" else f"{family} {mode} {mesh}"


def measure(root, mode, mesh, i, family, repeats, base, cfl=.30):
    control = mode == "control"
    net = "silu2" if family == AUTOENCODER else "linear"
    model = root/"packages"/f"m{mesh}_{net}.ot"
    cfg = json.loads(model.with_suffix(".json").read_text())
    if i in cfg["training"]["train"] or cfg["training"]["target"]["mesh"] != mesh:
        raise ValueError("Wrong mesh or training case")
    stride = dict(control=0, coupled=5, prior=0, augmented=5, fast=25)[mode]
    extra = [mesh, stride, cfl, .5]
    if mode in ("prior","augmented","fast"):
        extra.append(str(root/"packages"/f"m{mesh}.cl"))
    label = name(family,mode,mesh)
    samples, walls, setups = [], [], []
    for _ in range(repeats):
        q, row = invoke(model, i, 100, 64, extra)
        row.update(family=family, case=i, mesh=mesh, name=label, mode=mode, cfl=cfl, options=extra)
        if q is None:
            return row
        samples.append(row["cpu"])
        walls.append(row["wall"])
        setups.append(row["setup"])
    return score(row, q, i, base, samples, walls, setups)


def score(row, q, i, base, samples, walls, setups):
    ref = case(NATIVE,i)
    truth = ref.frame(100)
    p = row["patch"]
    state = q.reshape(512//p,512//p,6,p,p).transpose(2,0,3,1,4).reshape(truth.shape)
    fields = stats(ref.model,state,truth)
    drift = (state-ref.frame(0)).mean((0,2,3))
    for k, field in enumerate(FIELDS):
        row["error_"+field] = float(np.linalg.norm(state[:,k]-truth[:,k])/np.linalg.norm(truth[:,k]))
    cpu = float(np.median(samples))
    row.update(fields, cpu=cpu, wall=float(np.median(walls)), setup=float(np.median(setups)),
               samples=samples, walls=walls, speedup=base/cpu,
               density_drift=float(drift[0]), energy_drift=float(drift[3]))
    if not fields["admissible"] or row["max_div_b"]>1.e-7:
        row.update(status="failed", reason="Invalid physical state")
    return row


def study(root, modes, meshes, repeats, cfl, separate=False):
    output = root/(f"independent_{cfl:g}" if separate else f"c{cfl:g}")
    output.mkdir(parents=True,exist_ok=True)
    native = json.loads((NATIVE/"native.json").read_text())
    base = {r["case"]:r["cpu"] for r in native if r["name"]=="Athena++ 512"}
    assert set(base)==set(TEST)
    for mesh in meshes:
        for i in TEST:
            for mode in modes:
                families = ["Predictor"] if mode=="control" else [POD, AUTOENCODER]
                for f in families:
                    row = measure(root,mode,mesh,i,f,repeats,base[i],cfl)
                    dst = output/f"{mode}_{mesh}_{i}_{f.split()[0]}.json"
                    dst.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
                    print(i,row["name"],row["status"],row.get("relative_error"),row["cpu"],flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--meshes",type=int,nargs="+",default=MESHES)
    ap.add_argument("--modes",nargs="+",default=["control","coupled"],
                    choices=["control","coupled","prior","augmented","fast"])
    ap.add_argument("--repeats",type=int,default=1)
    ap.add_argument("--cfl",type=float,default=.30)
    ap.add_argument("--separate",action="store_true",help="Keep independent confirmation runs separate")
    args = ap.parse_args()
    if args.repeats<1:
        ap.error("Need at least one sample")
    study(**vars(args))
