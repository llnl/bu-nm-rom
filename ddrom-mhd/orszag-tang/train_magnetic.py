"""Train conditional POD codes and Youngkyu graph decoders on six-field discrepancies."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from magnetic_data import ROOT, CLOSURE, VALID, ANCHORS, features, snapshots, tiles, NFEATURES
from train_ot_graph import REVISION, load_architecture
from run_ot_pareto import write_csv

# Conditional hidden dimension/depth/activation, graph width/depth/activation,
# fraction of final graph-layer weights, learning rate and seed.
DESIGNS = [
    (64,1,"silu",48,1,"tanh",.5,.003,721),
    (96,2,"tanh",64,1,"silu",.25,.002,722),
    (128,2,"silu",64,2,"silu",1.,.002,723),
    (160,3,"silu",96,2,"tanh",.5,.0015,724),
    (192,2,"silu",96,3,"silu",1.,.002,725),
    (128,2,"silu",96,1,"sigmoid",.5,.001,726)]
RANKS=(8,20,48)
STEPS=(500,1500,3000)
ACT = {"tanh":nn.Tanh, "sigmoid":nn.Sigmoid, "silu":nn.SiLU}


def mlp(n,m,w,d,a):
    modules=[]
    for _ in range(d):
        modules += [nn.Linear(n,w),ACT[a]()]
        n=w
    return nn.Sequential(*modules,nn.Linear(w,m))


def validation(p,basis,mean,scale):
    records=[]
    for i,m,j,b,q in snapshots(VALID,[75,90,100]):
        x=(features(b,p,m,j*.01)-mean)/scale
        delta=tiles(q-b,p).reshape(len(x),-1)
        records.append((i,m,j,x.astype("f"),(delta@basis).astype("f"),
                        np.sum(delta**2),np.sum(q**2)))
    return (torch.from_numpy(np.stack([r[3] for r in records])),
            torch.from_numpy(np.stack([r[4] for r in records])),
            torch.tensor([r[5] for r in records]),torch.tensor([r[6] for r in records]))


def graph_net(cls,p,r,basis,scales,cfg):
    _,_,_,w,d,act,fraction,_,seed=cfg
    k=min(96,2*r)
    ae=cls(input_shape=(6,p,p),latent_dimension=r,correction_dimension=k-r,
           hidden_width=w,seed=seed,basis_mode="fixed_pod",conserve=False).float()
    with torch.no_grad():
        modes=torch.from_numpy(basis.T.copy()).float()
        for module in (ae.encoder,ae.decoder):
            module.pod_basis.copy_(modes[:r])
            module.fitted.fill_(True)
        ae.decoder.correction_basis.copy_(modes[r:k])
        ae.decoder.latent_scale.copy_(scales[:r])
    ae.decoder.mlp=mlp(r,k-r,w,d,act)
    net=ae.decoder.mlp
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    width=round(fraction*w)
    off=torch.arange(w)[None,:]-torch.linspace(0,w-width,k-r).round()[:,None]
    return ae, (off>=0)&(off<width)


def store_net(out,prefix,net):
    for j,layer in enumerate(net[::2]):
        out[f"{prefix}w{j}"]=layer.weight.detach().numpy()
        out[f"{prefix}b{j}"]=layer.bias.detach().numpy()


def train(p,root,cls,designs):
    directory=root/"networks"/f"p{p}"
    directory.mkdir(parents=True,exist_ok=True)
    with np.load(root/f"train{p}.npz") as f:
        assert tuple(f["train"])==CLOSURE and tuple(f["anchors"])==ANCHORS
        x,y=torch.from_numpy(f["x"]),torch.from_numpy(f["y"])
        basis,mean,scale=f["basis"],f["mean"],f["scale"]
    scales=y.square().mean(0).sqrt().clamp_min(1.e-7)
    vx,vy,res2,norm2=validation(p,basis,mean,scale)
    np.savez(directory/"common.npz",basis=basis,mean=mean,scale=scale,scales=scales.numpy())
    for index in designs:
        start=time.perf_counter()
        cfg=DESIGNS[index]
        w,d,a,gw,gd,ga,frac,lr,seed=cfg
        torch.manual_seed(seed)
        prior=mlp(NFEATURES,max(RANKS),w,d,a)
        graphs=[graph_net(cls,p,r,basis,scales,cfg) for r in RANKS]
        optimizer=torch.optim.AdamW([*prior.parameters(),*(v for ae,_ in graphs for v in ae.decoder.mlp.parameters())],lr=lr)
        rows=[]
        for step in range(1,max(STEPS)+1):
            batch=torch.randint(len(x),(256,))
            truth=y[batch]
            z=prior(x[batch])
            loss=(z-truth[:,:z.shape[1]]).square().mean()/scales[:z.shape[1]].square().mean()
            for r,(ae,mask) in zip(RANKS,graphs):
                # Shared conditional estimate. Optimize the graph against both
                # encoded targets and predicted inputs without changing the POD baseline.
                net=ae.decoder.mlp
                u=torch.cat([truth[:64,:r],z.detach()[:192,:r]])/scales[:r]
                target=torch.cat([truth[:64,r:2*r],truth[:192,r:2*r]])
                pred=net(u)-net(torch.zeros_like(u[:1]))
                loss=loss+(pred-target).square().mean()/scales[r:2*r].square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                for ae,mask in graphs:
                    ae.decoder.mlp[-1].weight.mul_(mask)
            if step not in STEPS:
                continue
            with torch.no_grad():
                out={}
                store_net(out,"p",prior)
                z=prior(vx)
                for r,(ae,_) in zip(RANKS,graphs):
                    net=ae.decoder.mlp
                    store_net(out,f"g{r}_",net)
                    u=z[:,:,:r]
                    correction=net(u/scales[:r])-net(torch.zeros(1,r))
                    code=torch.cat([u,correction],dim=-1)
                    test=u[0,:12]
                    original=ae.decoder.raw_decode(test)-ae.decoder.raw_decode(test*0)
                    decoded=code[0,:12]@torch.from_numpy(basis[:,:2*r].T).float()
                    torch.testing.assert_close(original.flatten(1),decoded,rtol=1e-5,atol=3e-6)
                    for family,b in [("pod",u),("ae",code)]:
                        # Exact unprojected relative error from orthonormality.
                        v1=(b*vy[:,:,:b.shape[2]]).sum((1,2))
                        v2=b.square().sum((1,2))
                        for gain in (.5,.75,1.,1.2):
                            rel=(res2+gain*gain*v2-2*gain*v1)/norm2
                            val=rel.reshape(-1,len(ANCHORS)).mean(0).sqrt().numpy()
                            rows.append(dict(family=family,patch=p,rank=r,design=index,step=step,
                                    gain=gain,width=w,depth=d,activation=a,graph_width=gw if family=="ae" else 0,
                                    graph_depth=gd if family=="ae" else 0,graph_act=ga if family=="ae" else "",
                                    fraction=frac if family=="ae" else 0,lr=lr,seed=seed,
                                    rms=float(rel.mean().sqrt()),**{f"m{m}":float(e) for m,e in zip(ANCHORS,val)}))
                out["meta"]=json.dumps(dict(design=cfg,index=index,p=p,train=CLOSURE,valid=VALID,
                                 rev=REVISION,step=step,anchors=ANCHORS,rows=len(x)))
                np.savez(directory/f"d{index}_s{step}.npz",**out)
        if not np.isfinite([row["rms"] for row in rows]).all():
            raise ValueError("Diverged training")
        write_csv(directory/f"d{index}.csv",rows)
        print(p,index,round(time.perf_counter()-start,1),min(q["rms"] for q in rows),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--patches",nargs="+",type=int,default=[8,16,32])
    ap.add_argument("--designs",nargs="+",type=int,default=list(range(len(DESIGNS))))
    args=ap.parse_args()
    torch.set_num_threads(1)
    cls=load_architecture(args.archive)
    for p in args.patches:
        train(p,ROOT,cls,args.designs)
