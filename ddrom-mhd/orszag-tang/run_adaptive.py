"""Deploy the locked t=1 C++ choices and time sampled-residual ablations."""
import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from adaptive_data import PATCHES, ROOT, ANCHORS, HOLDOUT, VALID
from adaptive_model import RANKS, PatchModel, pairs
from magnetic_data import MESHES,TEST,FRESH,ROOT as MAG
from magnetic_history import path
from native_t1 import case
from run_online import EXE
from run_discrepancy import NATIVE
from run_magnetic import FAMILIES
from select_adaptive import CONTROL
from run_ot_pareto import write_csv

GROUPS={"main":(TEST,MESHES,NATIVE),"fresh":(HOLDOUT,(70,72,94,96,150,152,286,288),ROOT),
        "repeat":(FRESH,(72,152,288),MAG)}
FIELDS="model bank gh gb budget policy ridge clip blend gain local".split()


@lru_cache(None)
def selection(p):
    return json.loads((ROOT/f"p{p}/selection.json").read_text())


def lock():
    entries=[]
    for p,f,r in product(PATCHES,FAMILIES,RANKS):
        rows=[q for q in selection(p)["rows"] if q["family"]==f and q["rank"]==r]
        assert sorted((q["mesh"],q["case"]) for q in rows)==sorted(product(ANCHORS,VALID))
        e={k:float(np.sqrt(np.mean([q[k] for q in rows]))) for k in ("weighted2","base2")}
        entries.append(dict(p=p,r=r,f=f,base=e["base2"],adaptive=e["weighted2"]))
    write_csv(ROOT/"validation.csv",entries)
    best={f:{key:min((v for v in entries if v["f"]==f),key=lambda v:v[key])
             for key in ("adaptive","base")} for f in FAMILIES}
    print(best,flush=True)
    (ROOT/"choices.json").write_text(json.dumps(best,indent=2)+"\n")


def config(m,f,p,r,mode,**options):
    anchor=min(ANCHORS,key=lambda a:abs(np.log(a/m)))
    meta=selection(p)
    d=meta["design"]
    q=next(row for row in meta["rows"] if (row["mesh"],row["family"],row["rank"])==(anchor,f,r))
    weights={k:meta["selected"][k] for k in CONTROL}
    weights.update(options)
    folder=ROOT/f"p{p}"
    return dict(mesh=m,anchor=anchor,f=f,family=FAMILIES[f],mode=mode,patch=p,rank=r,design=d,
                gh=q["gh"],gb=q["gb"],model=str(folder/f"p{p}_r{r}_d{d}_{f}.mag"),
                bank=str(folder/f"m{anchor}_d{d}.bank"),**weights)


def plan(m,group):
    best=json.loads((ROOT/"choices.json").read_text())
    cfg=[]
    for f in FAMILIES:
        v=best[f]["adaptive"]
        p,r=v["p"],v["r"]
        b=best[f]["base"]
        cfg.append(config(m,f,p,r,"learned",**CONTROL))
        cfg.append(config(m,f,p,r,"adaptive"))
        cfg.append(config(m,f,p,r,"uniform",policy=0))
        cfg.append(config(m,f,p,r,"neural",gain=0.,local=1.))
        cfg.append(config(m,f,p,r,"global",local=0.))
        if (b["p"],b["r"])!=(p,r):
            cfg.append(config(m,f,b["p"],b["r"],"best_local",**CONTROL))
        for option in selection(p)["options"]:
            if option["budget"]!=selection(p)["selected"]["budget"]:
                cfg.append(config(m,f,p,r,"budget",**{k:option[k] for k in CONTROL}))
    # Each actual combination is timed once, even if two named ablations coincide.
    unique={}
    for c in cfg:
        unique.setdefault(tuple(c[k] for k in FIELDS),c)
    return list(unique.values())


def launch(i,m,configs,trace,folder,cfl=.42):
    planfile=folder/"plan"
    write_plan(planfile,configs)
    run=subprocess.run([EXE,"--adaptive",str(i),str(m),str(cfl),trace,planfile,folder],
                       capture_output=True,text=True)
    if run.returncode:
        raise RuntimeError(run.stderr+run.stdout)
    logs=run.stdout.splitlines()
    assert len(logs)==len(configs)
    for j,(c,line) in enumerate(zip(configs,logs)):
        status,index,*v=line.split()
        assert int(index)==j
        row=dict(c,case=i,status="ok",cfl=cfl)
        if status=="FAIL":
            yield dict(row,status="failed",reason=" ".join(v)),None
            continue
        assert status=="ADAPT"
        base,cost,setup,wall,cycles,recovered,rho,pressure,limited,fraction=map(float,v[:10])
        row.update(cpu=base+cost,advance=base,extra=cost,setup=setup,wall=wall,
                   cycles=int(cycles),recovered=int(recovered),rho=rho,pressure=pressure,
                   limited=int(limited),fraction=fraction,selection=v[10],dz2=float(v[11]))
        field=np.fromfile(folder/f"{j}.bin",dtype="<f8").reshape(6,512,512)
        yield row,field


def write_plan(planfile,configs):
    lines=[" ".join(map(str,[j]+[c[k] for k in FIELDS])) for j,c in enumerate(configs)]
    planfile.write_text("\n".join(lines)+"\n")


def examples():
    folder=ROOT/"plans"
    folder.mkdir(exist_ok=True)
    for m in sorted({m for _,meshes,_ in GROUPS.values() for m in meshes}):
        choices=plan(m,"main")
        configs=[next(c for c in choices if c["f"]==f and c["mode"]==mode)
                 for f in FAMILIES for mode in ("learned","adaptive")]
        write_plan(folder/f"m{m}.txt",configs)


def score(i,m,configs,source,standalone=False):
    truth=case(source,i).frame(100)[0]
    initial=case(source,i).frame(0)[0]
    norm=np.linalg.norm(truth)
    norm_b=np.linalg.norm(truth[4:])
    rows=[]
    for j in range(0,len(configs),16):
        with tempfile.TemporaryDirectory() as folder:
            trace="-" if standalone else path(i,m,.42)
            for row,q in launch(i,m,configs[j:j+16],trace,Path(folder)):
                rows.append(row)
                if q is None:
                    continue
                div=(np.roll(q[4],-1,1)-q[4]+np.roll(q[5],-1,0)-q[5])*512
                row.update(error=float(np.linalg.norm(q-truth)/norm),
                           magnetic=float(np.linalg.norm(q[4:]-truth[4:])/norm_b),
                           div=float(abs(div).max()),mass=float((q[0]-initial[0]).mean()),
                           energy=float((q[3]-initial[3]).mean()))
                assert row["div"]<1.e-7 and min(row["rho"],row["pressure"])>0
                assert (row["dz2"]>0)==bool(row["budget"])
    return rows


def verify():
    rows=[]
    for m,p in [(72,24),(152,32)]:
        meta=selection(p)
        net=PatchModel(p,meta["design"])
        b=pairs(ROOT,VALID[0],m,.42)[-1]
        bank=net.read_bank(m)
        configs=[]
        for f in FAMILIES:
            configs.extend([config(m,f,p,20,"learned",**CONTROL),config(m,f,p,20,"adaptive"),
                            config(m,f,p,20,"uniform",policy=0)])
        with tempfile.TemporaryDirectory() as folder:
            for row,q in launch(VALID[0],m,configs,path(VALID[0],m,.42),Path(folder)):
                net.select(row["rank"],row["f"])
                expected=net.field(b,net.response(b,m,bank,row),row["gh"],row["gb"])
                np.testing.assert_allclose(q,expected,atol=1.e-10,rtol=1.e-10)
                rows.append(dict(row,max_error=float(abs(q-expected).max())))
    write_csv(ROOT/"parity.csv",rows)
    print("max discrepancy",max(r["max_error"] for r in rows))


def run(group,meshes):
    tests,grid,source=GROUPS[group]
    folder=ROOT/group
    folder.mkdir(exist_ok=True)
    for m in meshes or grid:
        assert m in grid
        configs=plan(m,group)
        rows=[]
        for i in tests:
            rows.extend(score(i,m,configs,source))
        (folder/f"m{m}.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
        print(group,m,len(rows),sum(r["status"]!="ok" for r in rows),flush=True)


def gridplan(m,p):
    rows=selection(p)["rows"]
    cfg=[]
    for f in FAMILIES:
        def err(r):
            return sum(q["weighted2"] for q in rows if q["family"]==f and q["rank"]==r)
        for r in (RANKS if m in ANCHORS else [min(RANKS,key=err)]):
            cfg.extend([config(m,f,p,r,"grid_local",**CONTROL),config(m,f,p,r,"grid")])
    return cfg


def grid(patches,group="main"):
    folder=ROOT/("grid" if group=="main" else "grid_fresh")
    folder.mkdir(exist_ok=True)
    tests,meshes,source=GROUPS[group]
    for p in patches:
        for m in meshes:
            configs=gridplan(m,p)
            rows=[q for i in tests for q in score(i,m,configs,source)]
            (folder/f"p{p}_m{m}.json").write_text(json.dumps(rows,allow_nan=False)+"\n")
        print("grid",p,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("group",choices=["lock","verify","grid","grid_fresh","plans",*GROUPS])
    ap.add_argument("--patches",type=int,nargs="+",default=PATCHES)
    ap.add_argument("--meshes",type=int,nargs="+")
    args=ap.parse_args()
    if args.group=="lock":
        lock()
    elif args.group=="plans":
        examples()
    elif args.group=="verify":
        verify()
    elif args.group in ("grid","grid_fresh"):
        grid(args.patches,"main" if args.group=="grid" else "fresh")
    else:
        run(args.group,args.meshes)
