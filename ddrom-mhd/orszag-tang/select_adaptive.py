"""Training-only dictionaries and validation-only search for t=1 residual updates."""
import argparse
import csv
from itertools import product
import json
import numpy as np

from adaptive_data import PATCHES,ROOT,VALID,ANCHORS,extract
from adaptive_model import PatchModel,dense,choose,coefficients,RANKS,DESIGNS,fine,pairs,project,correct
from run_ot_pareto import write_csv

FAMILIES=("pod","ae")
GAINS=(.5,.75,1.,1.125)
CONTROL=dict(budget=0,policy=0,ridge=1.,clip=0,blend=0.,gain=0.,local=0.)


def screen(p):
    folder=ROOT/f"p{p}"
    table=[]
    log=[]
    scores=[]
    with np.load(ROOT/f"data{p}.npz") as f:
        x,y,r=[f[key].astype(float) for key in ("vx","vy","vr")]
    for d in DESIGNS:
        net=PatchModel(p,d)
        with (folder/f"d{d}.csv").open() as f:
            rows=list(csv.DictReader(f))
        for tag,val in net.meta["losses"].items():
            trace=[q for q in rows if q["component"]==tag]
            assert [int(q["stage"]) for q in trace if q["plateau"]=="True"]==[0,1,2]
            assert float(trace[-1]["best"])==val==min(float(q["valid"]) for q in trace)
            assert int(trace[-1]["stale"])==net.meta["patience"]
            log.append(dict(patch=p,design=d,component=tag,steps=int(trace[-1]["steps"]),
                            best_step=int(trace[-1]["best_step"]),best=val,final=float(trace[-1]["valid"]),
                            converged=True))
        z=dense(x,net.net,net.act)
        dz=net.local_weight(x,z,r)
        for h,rank,fam in product((0.,.5,1.,1.5),RANKS,FAMILIES):
            a=(z+h*dz)[:,:rank]
            if fam=="ae":
                a=net.graphs[rank].lift(a)
            for g in GAINS:
                # Include the unexplained tail for fair comparisons across ranks.
                loss=1+np.sum(g*a*(g*a-2*y[:,:a.shape[1]]))/np.sum(y**2)
                table.append(dict(patch=p,design=d,rank=rank,family=fam,local=h,gain=g,relative2=float(loss)))
        # Choose a common architecture by the local-only performance of all heads.
        scores.append(np.mean([min(v["relative2"] for v in table if v["design"]==d and
                     v["family"]==fam and v["rank"]==rank and v["local"]==0)
                     for fam,rank in product(FAMILIES,RANKS)]))
    write_csv(folder/"screen.csv",table)
    write_csv(folder/"convergence.csv",log)
    return PatchModel(p,int(np.argmin(scores)))


def budgets(p):
    count=min(512,((512+p-1)//p)**2)
    return sorted({max(8,int(count*q)) for q in (.125,.25,.5,.75)})


def alternatives(net,b,m,truth,bank):
    """Compare regularization, template centering, gain and budget on validation codes."""
    xy=net.xy
    x,z=net.inputs(b,m)
    target=extract(truth-b,xy,np.arange(net.p)).reshape(len(z),-1)@net.full[:,:48]
    a=net.rhs(b,net.pool)
    local=net.local_weight(x[net.pool],z[net.pool],a)
    R,Y,Z=bank
    # Evaluate the quadratic loss in the small span of train-only update directions.
    base=z-target
    directions=np.concatenate([base[None],Y-Z,Z-z]).reshape(11,-1)
    scale=np.sum(truth**2)*len(z)*net.p**2/512**2
    gram=directions@directions.T/scale
    settings=[]
    for budget in budgets(net.p):
        order=choose(net.pool,z,budget,1)
        ids=net.pool[order]
        sub=local[order]
        subgram=np.empty((12,12))
        subgram[:11,:11]=gram
        subgram[11,:11]=subgram[:11,11]=np.einsum("ijk,jk->i",directions.reshape(11,len(z),48)[:,ids],sub)/scale
        subgram[11,11]=np.sum(sub**2)/scale
        for ridge,clip in product((.02,.2,1.,4.),(0,1)):
            w=coefficients(R[:,order],a[order],ridge,clip)
            for blend,gain,h in product((0.,.5,1.),(.25,.5,.75,1.,1.5),(0.,.75)):
                v=np.concatenate([[1.],gain*w,blend*gain*w,[h]])
                settings.append(dict(budget=budget,policy=1,ridge=ridge,clip=clip,blend=blend,gain=gain,
                                     local=h,score=float(v@subgram@v-gram[0,0])))
    return settings


def fit_weights(net):
    folder=ROOT/f"p{net.p}"
    trials=[]
    for m in ANCHORS:
        bank=net.dictionary(m)
        net.export(m,bank)
        for i in VALID:
            b=pairs(ROOT,i,m,.42)[-1]
            truth=fine(i).frame(100)[0]
            trials.append(alternatives(net,b,m,truth,bank))
    rows=trials[0]
    for j,row in enumerate(rows):
        vals=[v[j]["score"] for v in trials]
        row["score"]=float(np.mean(vals))
        row["wins"]=sum(v<0 for v in vals)
    write_csv(folder/"weights.csv",rows)
    options=[min((v for v in rows if v["budget"]==b),key=lambda v:v["score"]) for b in budgets(net.p)]
    return min(options,key=lambda v:v["score"]),options


def evaluate(net,selected):
    folder=ROOT/f"p{net.p}"
    trials=[]
    for m in ANCHORS:
        for i in VALID:
            b=pairs(ROOT,i,m,.42)[-1]
            q=fine(i).frame(100)[0]
            delta=q-b
            z=net.inputs(b,m)[1]
            for rank,family in product(RANKS,FAMILIES):
                net.select(rank,family)
                if m==ANCHORS[0] and i==VALID[0]:
                    net.save(folder/f"{net.id}.mag")
                raw=net.decode(z)
                raw[4:]=project(raw[4:],-1)
                def gain(s):
                    return float(np.clip(np.sum(delta[s]*raw[s])/np.sum(raw[s]**2),.25,1.5))
                # Gains are estimated from the standalone learned correction.
                trials.append(dict(mesh=m,case=i,rank=rank,family=family,gh=gain(slice(4)),gb=gain(slice(4,6))))
    results=[]
    for m in ANCHORS:
        bank=net.read_bank(m)
        for i in VALID:
            b=pairs(ROOT,i,m,.42)[-1]
            q=fine(i).frame(100)[0]
            norm=np.sum(q**2)
            z=net.inputs(b,m)[1]
            u=net.response(b,m,bank,selected)
            for rank,family in product(RANKS,FAMILIES):
                net.select(rank,family)
                pair=[v for v in trials if (v["mesh"],v["rank"],v["family"])==(m,rank,family)]
                gh,gb=[float(np.mean([v[k] for v in pair])) for k in ("gh","gb")]
                base=net.field(b,z,gh,gb)
                weighted=net.field(b,u,gh,gb)
                results.append(dict(mesh=m,case=i,patch=net.p,design=net.index,rank=rank,family=family,
                                gh=gh,gb=gb,base2=float(np.sum((q-base)**2)/norm),
                                weighted2=float(np.sum((q-weighted)**2)/norm)))
    write_csv(folder/"validation.csv",results)
    return results


def select(p):
    folder=ROOT/f"p{p}"
    net=screen(p)
    selected,options=fit_weights(net)
    rows=evaluate(net,selected)
    print(p,net.index,selected,flush=True)
    (folder/"selection.json").write_text(json.dumps(dict(patch=p,design=net.index,selected=selected,
                    options=options,rows=rows),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patches",type=int,nargs="+",default=PATCHES)
    for p in ap.parse_args().patches:
        select(p)
