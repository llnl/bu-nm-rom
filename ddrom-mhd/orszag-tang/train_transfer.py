"""Fit shared POD and Youngkyu graph trial spaces on one- and nine-vortex data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ot_graph import Graph
from run_ot_pareto import write_csv
from train_adaptive import fit
from train_magnetic import graph_net
from train_ot_graph import load_architecture, REVISION
from transfer_cases import ROOT
from transfer_data import TRAIN, VALIDATE, SCALES, FRAMES, samples
from transfer_model import PATCHES, RANKS, TOLERANCE, modes, export

# Width, hidden layers, activation, final-layer density.
DESIGNS = [(32,1,"silu",1.),(48,2,"tanh",.5)]


def train_graph(architecture, p, rank, basis, y, vy, design, history):
    seed = 1340+p*100+rank*10+design
    torch.manual_seed(seed)
    cfg = (None,None,None,*DESIGNS[design],.003,seed)
    scale = y.square().mean(0).sqrt().clamp_min(1.e-8)
    # The two CT slots are zero. Only the four hydro fields are compressed.
    full = np.pad(basis, ((0,2*p*p),(0,0)))
    ae, mask = graph_net(architecture,p,rank,full,scale,cfg)
    net = ae.decoder.mlp
    zero = torch.zeros(1,rank)
    denom = scale[rank:2*rank].square().mean()
    def objective(batch):
        a = vy if batch is None else y[batch]
        pred = net(a[:,:rank]/scale[:rank])-net(zero)
        return (pred-a[:,rank:2*rank]).square().mean()/denom

    name = f"p{p}_r{rank}_d{design}"
    best = fit(net,objective,len(y),.003,80,history,name,mask)
    with torch.no_grad():
        graph = Graph(scale[:rank].numpy().astype(float),
                      [(layer.weight.numpy().astype(float),layer.bias.numpy().astype(float))
                       for layer in net[::2]], dict(activation=DESIGNS[design][2]))
        z = vy[:256,:rank]
        expected = net(z/scale[:rank])-net(zero)
        np.testing.assert_allclose(graph.lift(z.numpy())[:,rank:],expected.numpy(),
                                   atol=2.e-6,rtol=1.e-5)
    print(name, best, history[-1]["steps"],flush=True)
    return best, graph


def train(archive):
    torch.set_num_threads(1)
    architecture = load_architecture(archive)
    dest = ROOT/"models"
    dest.mkdir(parents=True,exist_ok=True)
    history, records = [], []
    for p in PATCHES:
        x, vx = samples(p,TRAIN), samples(p,VALIDATE)
        basis = modes(x,2*max(RANKS))
        y, vy = [torch.from_numpy((a@basis).astype("f")) for a in (x,vx)]
        for r in RANKS:
            fits = [train_graph(architecture,p,r,basis,y,vy,i,history) for i in range(len(DESIGNS))]
            pick = int(np.argmin([f[0] for f in fits]))
            graph = fits[pick][1]
            for method,g,k in [("pod",None,r),("ae",graph,2*r)]:
                file = dest/f"{method}_p{p}_r{r}.ot"
                v = basis[:,:k]
                export(file,p,v,r,g)
                z = vx @ v[:,:r]
                pred = (z if g is None else g.lift(z)) @ v.T
                error = np.linalg.norm(pred-vx)/np.linalg.norm(vx)
                records.append(dict(name=file.stem,patch=p,rank=r,method=method,
                                    design=None if g is None else pick,
                                    valid_fluctuation_error=float(error),n_train=len(x),
                                    n_validation=len(vx),sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
            write_csv(dest/"history.csv",history)
    assert sum(h["plateau"] for h in history)==3*len(PATCHES)*len(RANKS)*len(DESIGNS)
    manifest = dict(train=TRAIN,validation=VALIDATE,scales=SCALES,frames=FRAMES,
                    ae_revision=REVISION,designs=DESIGNS,tolerance=TOLERANCE,models=records)
    (dest/"frozen.json").write_text(json.dumps(manifest,indent=2)+"\n")
    write_csv(dest/"models.csv",records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    train(parser.parse_args().archive)
