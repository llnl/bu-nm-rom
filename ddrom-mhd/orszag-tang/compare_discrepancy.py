"""Matched-work C++ Pareto trials with one common coarse forecast per case and repeat."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from discrepancy_data import ROOT, MESHES, BUDGET, TEST
from ot_labels import AUTOENCODER, POD
from run_discrepancy import NATIVE, name, score
from run_online import EXE, invoke
from run_ot_pareto import summarize, write_csv

STRIDES = dict(control=0, prior=0, coupled=5, fast=25, augmented=5)
PAIRS = {68:72,72:76,148:152,282:288}


def compare(root, mesh, i, cfl, repeats, base, verify=False):
    stem = root/"packages"/f"m{mesh}"
    record = {}
    with tempfile.TemporaryDirectory() as tmp:
        for rep in range(repeats):
            result = subprocess.run([EXE,"--compare",str(i),str(mesh),str(cfl),stem,tmp],
                                    capture_output=True,text=True,
                                    env=dict(os.environ,VECLIB_MAXIMUM_THREADS="1",OPENBLAS_NUM_THREADS="1"))
            if result.returncode:
                raise RuntimeError(result.stderr+result.stdout)
            for line in result.stdout.splitlines():
                if not line.startswith("PAIR "):
                    continue
                _,mode,net,*values = line.split()
                macro,cost,setup,wall,cycles,recovered,steps,rho,pressure,contractions,limited,factor,retries = map(float,values)
                family = "Predictor" if mode=="control" else (POD if net=="linear" else AUTOENCODER)
                tag = name(family,mode,mesh)
                row = record.setdefault(tag,dict(name=tag,mode=mode,net=net,family=family,
                      case=i,mesh=mesh,cfl=cfl,patch=16,time=1.,status="ok",macro=[],other=[],setups=[],walls=[]))
                row["macro"].append(macro)
                row["other"].append(cost)
                row["setups"].append(setup)
                row["walls"].append(wall)
                row.update(macro_steps=int(cycles),recovered=int(recovered),steps=int(steps),
                           path_min_density=rho,path_min_pressure=pressure,contractions=int(contractions),
                           local_limited=int(limited),local_fraction=factor,retries=int(retries))
                assert int(steps)==(100//STRIDES[mode] if STRIDES[mode] else 0)
        if len(record)!=9 or any(len(r["macro"])!=repeats for r in record.values()):
            raise ValueError("Incomplete benchmark")
        for row in record.values():
            mode,net = row["mode"],row["net"]
            path = Path(tmp)/f"{mode}_{net}.bin"
            q = np.fromfile(path,dtype="<f8").reshape(1024,6,16,16)
            if verify:
                options = [mesh, STRIDES[mode], cfl, .5]
                if mode not in ("control","coupled"):
                    options.append(str(stem)+".cl")
                standalone, info = invoke(str(stem)+f"_{net}.ot",i,100,64,options)
                np.testing.assert_array_equal(standalone,q)
                assert info["macro_steps"]==row["macro_steps"]
                row["standalone_cpu"] = info["cpu"]
                row["verified"] = True
            times = [a+b for a,b in zip(row["macro"],row["other"])]
            score(row,q,i,base,times,row["walls"],row["setups"])
            if row["status"]!="ok" or min(row["path_min_density"],row["path_min_pressure"])<=0:
                raise ValueError("Inadmissible trajectory "+row["name"])
    return list(record.values())


def report(root,cfl):
    out = root/f"matched_{cfl:g}"
    native = json.loads((NATIVE/"native.json").read_text())
    rows = []
    for file in sorted(out.glob("mesh*.json")):
        data = json.loads(file.read_text())
        if len(data)!=18 or {q["case"] for q in data}!=set(TEST):
            raise ValueError("Incomplete cases")
        rows.extend(data)
    if not rows:
        raise ValueError("No paired results")
    summary = summarize(native+rows, TEST)
    by = {r["name"]:r for r in summary}
    for r in rows:
        a=by[r["name"]]
        m=r["mesh"]
        a.update(mesh=m,mode=r["mode"],cfl=cfl)
        ref = by[f"Predictor {m}"]
        a.update(delta_pp=100*(ref["error"]-a["error"]),overhead=100*(a["cpu"]/ref["cpu"]-1))
        if m in PAIRS and f"Predictor {PAIRS[m]}" in by:
            other=by[f"Predictor {PAIRS[m]}"]
            a.update(compare_to=PAIRS[m],cross_speedup=other["cpu"]/a["cpu"],
                     cross_delta_pp=100*(other["error"]-a["error"]),
                     beats_larger=(a["cpu"]<other["cpu"] and a["error"]<other["error"]))
    write_csv(out/"measurements.csv",native+rows)
    write_csv(out/"pareto.csv",summary)
    (out/"study.json").write_text(json.dumps(dict(tests=TEST,cfl=cfl,summary=summary,
                                                  measurements=native+rows),indent=2,allow_nan=False)+"\n")


def run(root,meshes,repeats,cfl,verify):
    out = root/f"matched_{cfl:g}"
    out.mkdir(parents=True,exist_ok=True)
    native = json.loads((NATIVE/"native.json").read_text())
    base = {r["case"]:r["cpu"] for r in native if r["name"]=="Athena++ 512"}
    for mesh in meshes:
        records = []
        for i in TEST:
            rows = compare(root,mesh,i,cfl,repeats,base[i],verify)
            for r in rows:
                print(i,r["name"],round(100*r["relative_error"],5),round(r["cpu"],4),flush=True)
            records.extend(rows)
        (out/f"mesh{mesh}.json").write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
    report(root,cfl)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--meshes",type=int,nargs="*",default=MESHES+BUDGET)
    ap.add_argument("--cfl",type=float,default=.30)
    ap.add_argument("--repeats",type=int,default=1)
    ap.add_argument("--verify",action="store_true")
    args=ap.parse_args()
    if args.repeats<1:
        ap.error("Need at least one timing")
    run(**vars(args))
