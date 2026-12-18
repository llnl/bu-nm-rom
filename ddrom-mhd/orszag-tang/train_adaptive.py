"""Fit and convergence-check conditional POD coordinates, residual weights and AE heads."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

from adaptive_data import ROOT, PATCHES, CLOSURE, VALID, ANCHORS, DT
from train_magnetic import graph_net, mlp, store_net
from train_ot_graph import load_architecture, REVISION
from run_ot_pareto import write_csv

# prior width/depth/activation, graph width/depth/activation/mask, AdamW LR and seed
DESIGNS = [
    (160,3,"silu",96,2,"tanh",.5,.0015,724),
    (96,2,"tanh",64,1,"silu",.25,.002,725),
    (192,2,"silu",96,3,"silu",1.,.002,726),
    (128,2,"silu",96,1,"sigmoid",.5,.001,727)]
RANKS = (8,20,32,48)
TOL = 0.0002
PATIENCE = 6


def fit(net,objective,n,lr,period,history,name,mask=None):
    """Stop only after three validation plateaus, reducing the LR by four each time."""
    best = anchor = float("inf")
    steps = 0
    for stage in range(3):
        rate = lr/(4**stage)
        optimizer = torch.optim.AdamW(net.parameters(),lr=rate)
        stale = 0
        while stale<PATIENCE:
            if steps>=60000:
                raise RuntimeError(f"{name} failed to plateau at {steps} steps")
            for _ in range(period):
                batch = torch.randint(n,(256,))
                loss = objective(batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if mask is not None:
                    with torch.no_grad():
                        net[-1].weight.mul_(mask)
            steps += period
            with torch.no_grad():
                score = float(objective(None))
            if not np.isfinite(score):
                raise FloatingPointError(f"{name} diverged")
            if score<best:
                best,checkpoint,best_step = score,copy.deepcopy(net.state_dict()),steps
            stale += 1
            if best < anchor*(1-TOL):
                anchor,stale = best,0
            history.append(dict(component=name,stage=stage,steps=steps,lr=rate,
                                train_batch=float(loss.detach()),valid=score,best=best,
                                best_step=best_step,stale=stale,plateau=stale==PATIENCE))
        net.load_state_dict(checkpoint)
    with torch.no_grad():
        assert np.isclose(float(objective(None)),best,rtol=1.e-6)
    return best


def residual_input(x,z,r):
    # Use the same predictor features with and without sampled residuals.
    a = torch.cat((x,z),dim=1)
    return torch.cat((torch.cat((a,r),1),torch.cat((a,torch.zeros_like(r)),1)))


def weighting(net,x,z,r):
    plus,zero=net(residual_input(x,z,r)).chunk(2)
    return plus-zero


def train(p,index,cls):
    directory = ROOT/f"p{p}"
    directory.mkdir(parents=True,exist_ok=True)
    prefix = directory/f"d{index}"
    if prefix.with_suffix(".npz").exists():
        return
    cfg=DESIGNS[index]
    w,d,a,gw,gd,ga,mask,lr,seed = cfg
    torch.manual_seed(seed+100*p)
    with np.load(ROOT/f"data{p}.npz") as f:
        assert tuple(f["train"])==CLOSURE and tuple(f["valid"])==VALID
        assert tuple(f["mesh"])==ANCHORS and f["dt"]==DT
        x,y,r,vx,vy,vr=[torch.from_numpy(f[k]) for k in ("x","y","r","vx","vy","vr")]
        basis=f["basis"]
        if index==0:
            np.savez(directory/"common.npz",basis=basis,mean=f["mean"],scale=f["scale"],rs=f["rs"])
    n=len(x)
    scales=y.square().mean(0).sqrt().clamp_min(1.e-7)
    out=dict(scales=scales.numpy())
    losses={}
    history=[]
    prior=mlp(386,48,w,d,a)
    denom=scales[:48].square().mean()
    def prior_loss(batch):
        xx,yy=(vx,vy) if batch is None else (x[batch],y[batch])
        return (prior(xx)-yy[:,:48]).square().mean()/denom
    losses["prior"]=fit(prior,prior_loss,n,lr,250,history,"prior")
    store_net(out,"p",prior)
    with torch.no_grad():
        z,vz=prior(x),prior(vx)
        ts=scales[:48]
        u,vu=z/ts,vz/ts
    # A continuous nonlinear weighting of the actual fine-grid spatial residual.
    # The offset shares all weights. No correction survives when R=0.
    gate=mlp(386+48+96,48,128,2,"silu")
    def gate_loss(batch):
        if batch is None:
            xx,uu,rr,zz,yy=vx,vu,vr,vz,vy
        else:
            xx,uu,rr,zz,yy=x[batch],u[batch],r[batch],z[batch],y[batch]
        return (zz+weighting(gate,xx,uu,rr)-yy[:,:48]).square().mean()/denom
    losses["residual"]=fit(gate,gate_loss,n,.001,200,history,"residual")
    store_net(out,"w",gate)
    with torch.no_grad():
        dz=torch.cat([weighting(gate,x[s:s+4096],u[s:s+4096],r[s:s+4096])
                      for s in range(0,n,4096)])
        vdz=weighting(gate,vx,vu,vr)
    for rank in RANKS:
        ae,mask=graph_net(cls,p,rank,basis,scales,cfg)
        net=ae.decoder.mlp
        name=f"graph{rank}"
        # Match both encoded and forecast codes with the same frozen decoder.
        def graph_loss(batch):
            if batch is None:
                code=torch.cat([vy[:,:rank],vz[:,:rank],(vz+vdz)[:,:rank]])
                delta=vy[:,rank:2*rank].repeat(3,1)
            else:
                code=torch.cat([y[batch[:86],:rank],z[batch[86:171],:rank],
                                (z[batch[171:],:rank]+dz[batch[171:],:rank])])
                delta=y[batch,rank:2*rank]
            value=net(code/scales[:rank])-net(torch.zeros(1,rank))
            return (value-delta).square().mean()/scales[rank:2*rank].square().mean()
        losses[name]=fit(net,graph_loss,n,lr,150,history,name,mask)
        store_net(out,f"g{rank}_",net)
        with torch.no_grad():
            code=(vz+vdz)[:10,:rank]
            aux=net(code/scales[:rank])-net(torch.zeros(1,rank))
            ref=ae.decoder.raw_decode(code)-ae.decoder.raw_decode(code*0)
            reconstructed=torch.cat([code,aux],1)@torch.from_numpy(basis[:,:2*rank].T).float()
            torch.testing.assert_close(ref.flatten(1),reconstructed,rtol=1.e-5,atol=1.e-5)
    out["meta"]=json.dumps(dict(p=p,index=index,design=cfg,rev=REVISION,train=CLOSURE,
                    valid=VALID,losses=losses,n=n,dt=DT,patience=PATIENCE,tol=TOL))
    write_csv(prefix.with_suffix(".csv"),history)
    tmp=directory/f"d{index}.tmp.npz"
    np.savez(tmp,**out)
    tmp.replace(prefix.with_suffix(".npz"))
    print(p,index,[(q["component"],q["steps"],round(q["best"],5)) for q in history
                   if q["plateau"] and q["stage"]==2],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path,required=True)
    ap.add_argument("--patches",type=int,nargs="+",default=PATCHES)
    ap.add_argument("--designs",type=int,nargs="+",default=list(range(len(DESIGNS))))
    args=ap.parse_args()
    torch.set_num_threads(1)
    cls=load_architecture(args.archive)
    for index in args.designs:
        for p in args.patches:
            train(p,index,cls)
