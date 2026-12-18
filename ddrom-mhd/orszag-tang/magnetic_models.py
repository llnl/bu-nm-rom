"""Independent NumPy inference and validation of divergence-free discrepancy models."""
import csv
import json
from pathlib import Path
import struct
import numpy as np
from scipy.special import expit
from magnetic_data import ANCHORS, ROOT, CLOSURE, VALID, features, snapshots, tiles
from ot_graph import Graph
from run_ot_pareto import write_csv

ACT={"silu":1,"sigmoid":2,"tanh":3}
GAIN=(.5,.75,1.,1.2)
PROJECTIONS=(4,16,-1)


def project(v,iterations):
    """C(C* C)^+ C* on staggered increments. Positive iteration counts use damped Jacobi."""
    bx,by=v
    rhs=np.roll(bx,1,0)-bx+by-np.roll(by,1,1)
    if iterations<0:
        d=4*np.sin(np.pi*np.fft.fftfreq(len(bx)))**2
        denom=d[:,None]+d[None,:]
        denom[0,0]=np.inf
        az=np.fft.ifft2(np.fft.fft2(rhs)/denom).real
    else:
        az=np.zeros_like(rhs)
        for _ in range(iterations):
            az=.2*(rhs+az+np.roll(az,1,0)+np.roll(az,-1,0)+np.roll(az,1,1)+np.roll(az,-1,1))
    return np.stack([np.roll(az,-1,0)-az,az-np.roll(az,-1,1)])


def squared(b):
    return (.5*(b[0]+np.roll(b[0],-1,1)))**2+(.5*(b[1]+np.roll(b[1],-1,0)))**2


def correct(b,raw,gh,gb):
    """Keep each hydro sum and preserve a tenth of the incoming internal energy."""
    base=b[3]-.5*((b[1]**2+b[2]**2)/b[0]+squared(b[4:]))
    delta=gh*raw[:4]
    delta-=delta.mean((1,2),keepdims=True)
    q=b.copy()
    for j in range(12):
        q[:4]=b[:4]+delta
        q[4:]=b[4:]+gb*raw[4:]
        if np.all(q[0]>.1*b[0]):
            bound=.1*base+.5*((q[1]**2+q[2]**2)/q[0]+squared(q[4:]))
            free=np.maximum(q[3]-bound,0)
            deficit=np.maximum(bound-q[3],0).sum()
            if free.sum()>deficit:
                q[3]=bound+free*(1-deficit/free.sum())
                return q
        delta*=.5
        gb*=.5
    raise ValueError("Admissibility failure")


def key(row):
    return f"p{row['patch']}_r{row['rank']}_d{row['design']}_s{row['step']}_{row['family']}"


class Model:
    def __init__(self,row,root=ROOT):
        self.p,self.r=int(row["patch"]),int(row["rank"])
        self.k=self.r*(2 if row["family"]=="ae" else 1)
        folder=root/"networks"/f"p{self.p}"
        with np.load(folder/"common.npz") as f:
            self.basis=f["basis"][:,:self.k]
            self.mean,self.scale=f["mean"],f["scale"]
            scales=f["scales"][:self.r].astype(float)
        self.graph=None
        with np.load(folder/f"d{row['design']}_s{row['step']}.npz") as f:
            self.meta=json.loads(f["meta"].item())
            if tuple(self.meta["train"])!=CLOSURE or tuple(self.meta["valid"])!=VALID:
                raise ValueError("Model split mismatch")
            _,d,self.act,_,gd,ga,*_=self.meta["design"]
            def layers(prefix,depth):
                return [(f[f"{prefix}w{i}"].astype(float),f[f"{prefix}b{i}"].astype(float))
                        for i in range(depth+1)]
            self.net=layers("p",d)
            w,b=self.net[-1]
            self.net[-1]=w[:self.r],b[:self.r]
            if self.k>self.r:
                self.graph=Graph(scales,layers(f"g{self.r}_",gd),dict(activation=ga))
        self.id=key(row)

    def raw(self,b,m,t):
        x=(features(b,self.p,m,t)-self.mean)/self.scale
        for w,d in self.net[:-1]:
            u=x@w.T+d
            x=u*expit(u) if self.act=="silu" else np.tanh(u)
        z=x@self.net[-1][0].T+self.net[-1][1]
        a=z if self.graph is None else self.graph.lift(z)
        p=self.p
        return (a@self.basis.T).reshape(512//p,512//p,6,p,p).transpose(2,0,3,1,4).reshape(6,512,512)

    def save(self,path):
        g=self.graph
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open("wb") as f:
            f.write(b"OTMG0001")
            f.write(struct.pack("<8i",self.p,self.r,self.k,len(self.net),ACT[self.act],
                                len(g.layers) if g else 0,ACT[g.activation] if g else 0,len(CLOSURE)))
            np.asarray(CLOSURE,dtype="<i4").tofile(f)
            def put(x):
                np.asarray(x,dtype="<f8").tofile(f)
            def layers(seq):
                for w,b in seq:
                    f.write(struct.pack("<i",len(b)))
                    put(w); put(b)
            put(self.mean); put(self.scale); put(self.basis)
            layers(self.net)
            if g:
                put(g.scale)
                layers(g.layers)


def screen(root):
    rows=[]
    for p in (8,16,32):
        for j in range(6):
            with (root/f"networks/p{p}/d{j}.csv").open() as f:
                rows.extend(csv.DictReader(f))
    assert len(rows)==1296
    write_csv(root/"screen.csv",rows)
    return rows


def choose_candidates(rows,m):
    # Take the best checkpoint/design for each patch, rank and family.
    best={}
    for row in rows:
        group=(row["patch"],row["rank"],row["family"])
        if group not in best or float(row[f"m{m}"])<float(best[group][f"m{m}"]):
            best[group]=row
    return list(best.values())


def choose(root,m):
    candidates=choose_candidates(screen(root),m)
    models=[Model(r,root) for r in candidates]
    stats={}
    for _,mesh,frame,b,q in snapshots(VALID,[90,100],[m]):
        ref=q-b
        norm=np.sum(q**2)
        for model in models:
            raw=model.raw(b,mesh,frame*.01)
            for it in PROJECTIONS:
                field=project(raw[4:],it)
                for part,d,t in [(0,raw[:4],ref[:4]),(1,field,ref[4:])]:
                    a=np.sum(d*d); c=np.sum(t*d); e=np.sum(t*t)
                    for gain in GAIN:
                        idx=(model.id,it,part,gain)
                        stats[idx]=stats.get(idx,0.)+(a*gain**2-2*c*gain+e)/norm/4
    rows=[]
    for model in models:
        for it in PROJECTIONS:
            for gh in GAIN:
                for gb in GAIN:
                    score=stats[model.id,it,0,gh]+stats[model.id,it,1,gb]
                    rows.append(dict(mesh=m,id=model.id,family=model.id.split("_")[-1],
                                     p=model.p,r=model.r,it=it,gh=gh,gb=gb,rms=np.sqrt(score)))
    directory=root/"selection"
    directory.mkdir(exist_ok=True,parents=True)
    write_csv(directory/f"m{m}_gains.csv",rows)
    # Re-evaluate each finalist with conservative positivity and actual curl.
    finalists=[]
    for model in models:
        for it in PROJECTIONS:
            trial=min((t for t in rows if t["id"]==model.id and t["it"]==it),key=lambda t:t["rms"])
            finalists.append(dict(trial,physical2=0.,magnetic2=0.,control2=0.,bcontrol2=0.))
    for _,mesh,frame,b,q in snapshots(VALID,[90,100],[m]):
        norm,bnorm=np.sum(q*q),np.sum(q[4:]**2)
        for model in models:
            raw=model.raw(b,mesh,frame*.01)
            for trial in (t for t in finalists if t["id"]==model.id):
                v=raw.copy()
                v[4:]=project(raw[4:],trial["it"])
                pred=correct(b,v,trial["gh"],trial["gb"])
                trial["physical2"]+=float(np.sum((q-pred)**2)/norm/4)
                trial["magnetic2"]+=float(np.sum((q[4:]-pred[4:])**2)/bnorm/4)
                trial["control2"]+=float(np.sum((q-b)**2)/norm/4)
                trial["bcontrol2"]+=float(np.sum((q[4:]-b[4:])**2)/bnorm/4)
    write_csv(directory/f"m{m}_physical.csv",finalists)
    choices=[]
    for f in ("pod","ae"):
        group=[t for t in finalists if t["family"]==f]
        best=min(group,key=lambda t:t["physical2"])
        fixed=min((t for t in group if t["r"]==20 and t["p"]==16),key=lambda t:t["physical2"])
        cheap=min((t for t in group if t["it"]==4 and t["p"]>=16),key=lambda t:t["physical2"])
        for label,row in [("best",best),("matched",fixed),("cheap",cheap)]:
            choices.append(dict(row,selection=label))
        print(m,f,best["id"],best["it"],np.sqrt(best["physical2"]),np.sqrt(best["magnetic2"]),flush=True)
    for model in models:
        if any(c["id"]==model.id for c in choices):
            model.save(root/"weights"/(model.id+".mag"))
    (directory/f"m{m}.json").write_text(json.dumps(choices,indent=2)+"\n")


if __name__=="__main__":
    import sys
    for m in ([int(v) for v in sys.argv[1:]] or ANCHORS):
        choose(ROOT,m)
