"""NumPy reference decoder, residual projection and binary serialization."""
import json
import struct
import numpy as np
from scipy.special import expit
from adaptive_data import ROOT, CLOSURE, VALID, ANCHORS, DT, origins, stencil, extract, assemble
from magnetic_models import Model, correct, project
from ot_graph import Graph
from ot_windows import Windows
from discrepancy_data import fine,pairs,ROOT as PAIRS

RANKS=(8,20,32,48)
DESIGNS=range(4)


def dense(x,layers,act="silu"):
    for w,b in layers[:-1]:
        x=x@w.T+b
        x=np.tanh(x) if act=="tanh" else x*expit(x)
    return x@layers[-1][0].T+layers[-1][1]


class PatchModel(Model):
    def __init__(self,p,index):
        self.p=p
        self.index=index
        folder=ROOT/f"p{p}"
        with np.load(folder/"common.npz") as f:
            self.mean,self.scale,self.rs,self.full=[f[k] for k in ("mean","scale","rs","basis")]
        with np.load(folder/f"d{index}.npz") as f:
            self.meta=json.loads(f["meta"].item())
            if (tuple(self.meta["train"])!=CLOSURE or tuple(self.meta["valid"])!=VALID or
                self.meta["dt"]!=DT or self.meta["index"]!=index or self.meta["p"]!=p):
                raise ValueError("Incorrect training metadata")
            _,d,self.act,_,gd,ga,*_=self.meta["design"]
            self.scales=f["scales"].astype(float)
            def layers(prefix,depth):
                return [(f[f"{prefix}w{i}"].astype(float),f[f"{prefix}b{i}"].astype(float))
                        for i in range(depth+1)]
            self.net=layers("p",d)
            self.weights=layers("w",2)
            self.graphs={r:Graph(self.scales[:r],layers(f"g{r}_",gd),dict(activation=ga)) for r in RANKS}
        self.xy=origins(p)
        self.pool=np.random.default_rng(721).permutation(len(self.xy))[:512]
        self.select(48,"pod")

    def select(self,rank,family):
        self.r=rank
        self.k=rank if family=="pod" else 2*rank
        self.basis=self.full[:,:self.k]
        self.graph=None if family=="pod" else self.graphs[rank]
        self.id=f"p{self.p}_r{rank}_d{self.index}_{family}"
        return self

    def inputs(self,b,m):
        x=(stencil(b,self.xy,self.p,m,1.)-self.mean)/self.scale
        return x,dense(x,self.net,self.act)

    def local_weight(self,x,z,r):
        features=np.column_stack([x,z/self.scales[:48]])
        return (dense(np.column_stack([features,r]),self.weights)-
                dense(np.column_stack([features,np.zeros_like(r)]),self.weights))

    def decode(self,z):
        a=z[:,:self.r]
        if self.graph:
            a=self.graph.lift(a)
        return assemble(a@self.basis.T,self.p)

    def field(self,b,z,gh,gb):
        raw=self.decode(z)
        raw[4:]=project(raw[4:],-1)
        return correct(b,raw,gh,gb)

    def rhs(self,b,idx):
        w=Windows(fine(CLOSURE[0]).model,(self.xy[idx]+self.p//2-2)%512)
        return w.rhs(b[None],DT).reshape(len(idx),96)*DT/self.rs

    def dictionary(self,m):
        if m not in ANCHORS:
            raise ValueError("Training meshes only")
        mats=[]
        for i in CLOSURE:
            b=pairs(PAIRS,i,m)[-1]
            _,z=self.inputs(b,m)
            y=extract(fine(i).frame(100)[0]-b,self.xy,np.arange(self.p)).reshape(len(z),-1)
            mats.append((self.rhs(b,self.pool),y@self.full[:,:48],z))
        return tuple(np.stack(x) for x in zip(*mats))

    def export(self,m,bank):
        path=ROOT/f"p{self.p}/m{m}_d{self.index}.bank"
        with path.open("wb") as f:
            f.write(b"OTRW0001")
            f.write(struct.pack("<5i",self.p,m,len(self.pool),len(CLOSURE),self.index))
            np.asarray(CLOSURE,dtype="<i4").tofile(f)
            np.asarray(self.pool,dtype="<i4").tofile(f)
            def put(x):
                np.asarray(x,dtype="<f8").tofile(f)
            put(self.rs)
            put(self.scales[:48])
            for w,b in self.weights:
                put(w)
                put(b)
            for v in bank:
                put(v)

    def read_bank(self,m):
        path=ROOT/f"p{self.p}/m{m}_d{self.index}.bank"
        n=len(self.xy)
        size=5*len(self.pool)*96+10*n*48
        data=np.memmap(path,dtype="<f8",offset=path.stat().st_size-size*8,mode="r")
        R,Y,Z=np.split(data,[-10*n*48,-5*n*48])
        return R.reshape(5,-1,96),Y.reshape(5,n,48),Z.reshape(5,n,48)

    def response(self,b,m,bank,options):
        x,z=self.inputs(b,m)
        if not options["budget"]:
            return z
        order=choose(self.pool,z,options["budget"],options["policy"])
        ids=self.pool[order]
        a=self.rhs(b,ids)
        R,Y,Z=bank
        w=coefficients(R[:,order],a,options["ridge"],options["clip"])
        update=np.einsum("i,ijk->jk",w,Y-Z+options["blend"]*(Z-z))
        z[ids]+=options["local"]*self.local_weight(x[ids],z[ids],a)
        return z+options["gain"]*update


def choose(pool,z,budget,policy):
    if policy==0:
        return np.arange(budget)
    return np.argsort(-np.sum(z[pool]**2,axis=1),kind="stable")[:budget]


def coefficients(R,r,ridge,clip):
    V=R.reshape(len(R),-1)
    gram=V@V.T
    w=np.linalg.solve(gram+ridge*gram.trace()/len(R)*np.eye(len(R)),V@r.ravel())
    return np.clip(w,0.,1.) if clip else w
