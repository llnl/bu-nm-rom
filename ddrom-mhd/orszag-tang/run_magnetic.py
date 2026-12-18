"""Paired standalone C++ sweep with independent calibration and evaluation."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from magnetic_data import ANCHORS, FRESH, MESHES, ROOT, PAIRED, TEST, VALID, fine
from magnetic_history import path
from native_t1 import case
from ot_labels import AUTOENCODER, POD
from run_vortex_tiled import stats
from run_online import EXE
from run_ot_pareto import write_csv
from run_discrepancy import FIELDS, NATIVE

FAMILIES={"pod":POD,"ae":AUTOENCODER}
CALIBRATE=(72,152)
GROUPS={"main":(TEST,MESHES,.42),"transfer":(TEST,ANCHORS,.30),"fresh":(FRESH,(72,152,288),.42)}


def configuration(mesh,family,mode,stride,steps=64,memory=.5):
    anchor=min(ANCHORS,key=lambda a:abs(np.log(a/mesh)))
    models=json.loads((ROOT/"selection"/f"m{anchor}.json").read_text())
    selection=mode if mode in ("matched","cheap") else "best"
    item=next(r for r in models if r["family"]==family and r["selection"]==selection)
    net="linear" if family=="pod" else "silu2"
    model=PAIRED/"packages"/f"m{anchor}_{net}.ot"
    label=FAMILIES[family] if mode!="control" else "Predictor"
    local=ROOT/"weights"/(item["id"]+".mag") if mode!="control" else "-"
    return dict(name=f"{label} {mode} {mesh}",family=label,mode=mode,mesh=mesh,anchor=anchor,
                model=str(model),local=str(local),patch=item["p"],rank=item["r"],stride=stride,
                steps=steps,memory=memory,it=item["it"],gh=item["gh"],gb=0. if mode=="hydro" else item["gb"])


def plan(mesh,tuning=None):
    if tuning is None:
        return [configuration(mesh,f,"validation",stride,steps,memory)
                for f,stride,steps,memory in product(FAMILIES,(50,25,10),(16,64),(0.,.8))]
    rows=[configuration(mesh,"pod","control",0)]
    for f in FAMILIES:
        rows.append(configuration(mesh,f,"local",0))
        selected=tuning[f]
        for mode in ["tuned","cheap"]:
            rows.append(configuration(mesh,f,mode,**selected))
        if mesh in ANCHORS:
            for mode in ["hydro","matched"]:
                rows.append(configuration(mesh,f,mode,**selected))
            rows.append(configuration(mesh,f,"four",25))
    return rows


def grid_plan(mesh,tuning,export=False):
    """Complete all nine patch/rank combinations with validation-selected settings."""
    existing = plan(mesh,tuning)
    result = []
    for f in FAMILIES:
        base = next(r for r in existing if r["family"]==FAMILIES[f] and r["mode"]=="tuned")
        with (ROOT/f"selection/m{base['anchor']}_physical.csv").open() as stream:
            candidates = [r for r in csv.DictReader(stream) if r["family"]==f]
        for p,r in product((8,16,32),(8,20,48)):
            choice = min((v for v in candidates if (int(v["p"]),int(v["r"]))==(p,r)),
                         key=lambda v:float(v["physical2"]))
            file = ROOT/"weights"/(choice["id"]+".mag")
            cfg = dict(base,mode="grid",name=f"{FAMILIES[f]} p{p} r{r} {mesh}",patch=p,rank=r,
                       local=str(file),it=int(choice["it"]),gh=float(choice["gh"]),gb=float(choice["gb"]))
            attributes = ("model","local","it","gh","gb","steps","stride","memory")
            if any(all(q[k]==cfg[k] for k in attributes) for q in existing):
                continue
            if export and not file.exists():
                from magnetic_models import Model
                patch,rank,design,step,family = choice["id"].split("_")
                model = Model(dict(patch=int(patch[1:]),rank=int(rank[1:]),family=family,
                                   design=int(design[1:]),step=int(step[1:])))
                assert model.id==file.stem
                model.save(file)
            result.append(cfg)
    return result


def forecast(index,mesh,cfl,configs,truth,ref,verify=False):
    result=[]
    with tempfile.TemporaryDirectory() as temp:
        directory=Path(temp)
        manifest=directory/"plan"
        lines=[]
        for j,c in enumerate(configs):
            fields=[c[k] for k in ("model","local","stride","steps","memory","it","gh","gb")]
            lines.append(" ".join(map(str,[j]+fields)))
        manifest.write_text("\n".join(lines)+"\n")
        cmd=[EXE,"--mag-batch",str(index),str(mesh),str(cfl),path(index,mesh,cfl),manifest,temp]
        run=subprocess.run(cmd,text=True,capture_output=True)
        if run.returncode:
            raise RuntimeError(run.stdout+run.stderr)
        for line in run.stdout.splitlines():
            status,j,*numbers=line.split()
            cfg=configs[int(j)]
            row=dict(cfg,case=index,cfl=cfl,status="ok")
            result.append(row)
            if status=="FAIL":
                row.update(status="failed",reason=" ".join(numbers))
                continue
            assert status=="MAG"
            macro,cost,setup,wall,cycles,recovered,steps,rho,p,contract,limited,factor,retries=map(float,numbers)
            assert steps==(100//cfg["stride"] if cfg["stride"] else 0)
            file=directory/(j+".bin")
            q=np.fromfile(file,dtype="<f8").reshape(1024,6,16,16)
            if verify:
                from run_online import invoke
                args=[mesh,cfg["stride"],cfl,cfg["memory"]]
                if cfg["local"]!="-":
                    args.extend([cfg[key] for key in ("local","it","gh","gb")])
                separate,info=invoke(cfg["model"],index,100,cfg["steps"],args)
                np.testing.assert_array_equal(q,separate)
                row.update(standalone=info["cpu"],verified=True)
            u=q.reshape(32,32,6,16,16).transpose(2,0,3,1,4).reshape(truth.shape)
            score=stats(ref.model,u,truth)
            drift=(u-ref.frame(0)).mean((0,2,3))
            for k,field in enumerate(FIELDS):
                row["err_"+field]=float(np.linalg.norm(u[:,k]-truth[:,k])/np.linalg.norm(truth[:,k]))
            error_b=float(np.linalg.norm(u[:,4:]-truth[:,4:])/np.linalg.norm(truth[:,4:]))
            row.update(score,err_B=error_b,macro=macro,other=cost,cpu=macro+cost,wall=wall,setup=setup,
                       cycles=int(cycles),recovered=int(recovered),updates=int(steps),path_rho=rho,path_p=p,
                       contracted=int(contract),limited=int(limited),fraction=factor,retries=int(retries),
                       drift_density=float(drift[0]),drift_energy=float(drift[3]))
            if min(rho,p)<=0 or not score["admissible"] or score["max_div_b"]>1e-7:
                row.update(status="failed",reason="Invalid physical state")
    assert len(result)==len(configs)
    return result


def calibrate():
    out=ROOT/"selection"
    rows=[]
    for m in CALIBRATE:
        for i in VALID:
            ref=fine(i)
            rows.extend(forecast(i,m,.42,plan(m),ref.frame(100),ref))
            print("validated",m,i,flush=True)
    write_csv(out/"coupling.csv",rows)
    choices={}
    for f,label in FAMILIES.items():
        groups=[]
        for stride,steps,mem in product((50,25,10),(16,64),(0.,.8)):
            points=[r for r in rows if (r["family"],r["stride"],r["steps"],r["memory"])==(label,stride,steps,mem)]
            if len(points)!=4 or any(r["status"]!="ok" for r in points):
                continue
            e=np.sqrt(np.mean([r["relative_error"]**2 for r in points]))
            groups.append((e,sum(r["cpu"] for r in points),stride,steps,mem))
        # Fastest configuration within 0.01 percentage points of the best validation error.
        threshold=min(groups)[0]+.0001
        e,cost,stride,steps,mem=min((g for g in groups if g[0]<=threshold),key=lambda g:g[1])
        choices[f]=dict(stride=stride,steps=steps,memory=mem)
        print(f,choices[f],e,cost,flush=True)
    (out/"coupling.json").write_text(json.dumps(choices,indent=2)+"\n")


def run(group,meshes=None,verify=False):
    indices,default,cfl=GROUPS["main" if group=="grid" else group]
    out=ROOT/group
    out.mkdir(exist_ok=True,parents=True)
    choices=json.loads((ROOT/"selection/coupling.json").read_text())
    for m in meshes or default:
        if m not in default:
            raise ValueError("Unsupported evaluation mesh")
        rows=[]
        configs=grid_plan(m,choices,export=True) if group=="grid" else plan(m,choices)
        for i in indices:
            ref=case(ROOT if group=="fresh" else NATIVE,i)
            rows.extend(forecast(i,m,cfl,configs,ref.frame(100),ref,verify))
        (out/f"m{m}.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
        print(group,m,len(rows),sum(r["status"]!="ok" for r in rows),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group",choices=["calibrate","grid",*GROUPS])
    ap.add_argument("--meshes",type=int,nargs="+")
    ap.add_argument("--verify",action="store_true")
    args=ap.parse_args()
    if args.group=="calibrate":
        calibrate()
    else:
        run(**vars(args))
