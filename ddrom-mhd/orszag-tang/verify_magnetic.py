"""Time selected standalone solvers and compare endpoints to paired measurements."""
import json
import argparse
import csv
from pathlib import Path
import numpy as np

from magnetic_data import ROOT,TEST,VALID,PAIRED,pairs,tiles
from magnetic_models import Model,screen,key,project,correct
from run_magnetic import plan,EXE,NATIVE,case
from run_online import invoke
from run_ot_pareto import write_csv

CHECKS=((44,72,3),(88,152,3),(240,288,1),(96,152,3),(276,288,1))


def args(row,cfl):
    controls=[row["mesh"],row["stride"],cfl,row["memory"]]
    if row["local"]!="-":
        controls.extend([row[k] for k in ("local","it","gh","gb")])
    return controls


def check_projections():
    rows=[]
    candidates=screen(ROOT)
    choices=json.loads((ROOT/"selection/coupling.json").read_text())
    for m in [72,152]:
        b=pairs(PAIRED,VALID[0],m)[-1]
        for row in plan(m,choices):
            if row["mode"]!="local":
                continue
            cfg=next(c for c in candidates if key(c)==Path(row["local"]).stem)
            model=Model(cfg)
            for it in (4,-1):
                row["it"]=it
                raw=model.raw(b,m,1.)
                raw[4:]=project(raw[4:],it)
                expected=tiles(correct(b,raw,row["gh"],row["gb"]),16)
                q,info=invoke(row["model"],VALID[0],100,64,args(row,.30))
                np.testing.assert_allclose(q,expected,atol=1.e-11,rtol=1.e-11)
                rows.append(dict(mesh=m,model=model.id,it=it,max_error=float(np.max(abs(q-expected))),
                                 limited=info["local_limited"]))
    write_csv(ROOT/"projection_checks.csv",rows)


def standalone(resume=False):
    rows=[]
    target=ROOT/"standalone.csv"
    if resume and target.exists():
        with target.open() as f:
            rows=list(csv.DictReader(f))
    for small,large,repeats in CHECKS:
        data=sum([json.loads((ROOT/f"main/m{m}.json").read_text()) for m in (small,large)],[])
        for i in TEST:
            truth=case(NATIVE,i).frame(100)
            for r in data:
                if r["case"]!=i or (r["mode"],r["mesh"]) not in [("tuned",small),("control",large)]:
                    continue
                previous=next((q for q in rows if (int(q["case"]),int(q["mesh"]),q["family"],int(q["control"]))
                               ==(i,r["mesh"],r["family"],large)),None)
                if previous:
                    np.testing.assert_allclose([float(previous["error"]),float(previous["magnetic"])],
                                               [r["relative_error"],r["err_B"]],atol=1e-12,rtol=0)
                    continue
                cpu=[]
                for _ in range(repeats):
                    q,info=invoke(r["model"],i,100,r["steps"],args(r,r["cfl"]))
                    assert info["status"]=="ok" and info["macro_steps"]==r["cycles"]
                    u=q.reshape(32,32,6,16,16).transpose(2,0,3,1,4).reshape(truth.shape)
                    error=float(np.linalg.norm(u-truth)/np.linalg.norm(truth))
                    err_b=float(np.linalg.norm(u[:,4:]-truth[:,4:])/np.linalg.norm(truth[:,4:]))
                    np.testing.assert_allclose([error,err_b],[r["relative_error"],r["err_B"]],atol=1e-12,rtol=0)
                    cpu.append(info["cpu"])
                item=dict(case=i,mesh=r["mesh"],family=r["family"],control=large,
                          error=error,magnetic=err_b,cpu=float(np.median(cpu)),samples=cpu)
                print(item,flush=True)
                rows.append(item)
                write_csv(target,rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--projection-only",action="store_true")
    ap.add_argument("--resume",action="store_true",help="Reuse already measured endpoints in this sweep")
    opt=ap.parse_args()
    check_projections()
    if not opt.projection_only:
        standalone(opt.resume)
