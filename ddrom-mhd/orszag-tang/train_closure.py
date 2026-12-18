"""Learn the local hydro part of the moving reference from predictor stencils."""
import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn

from discrepancy_data import BUDGET, CLOSURE, MESHES, ROOT, STRIDE, VALID, fine, pairs, tiles
from discrepancy_data import FEATURES, hydro_change, inputs
from ot_graph import Graph
from ot_pod import SharedPOD
from run_ot_pareto import write_csv

P, R = 16, 20
CHECKPOINTS = (400, 1000, 1800, 3000)
GAINS = (.25, .5, .75, 1.)


def batches(root, mesh, h):
    # Ridge projection onto the hydro rows avoids fitting the nearly pure gauge modes.
    w = np.linalg.solve(h.T@h+.005*np.eye(R),h.T)
    xs, ys = [], []
    for i in CLOSURE:
        case = fine(i,P)
        case.check_initial()
        for j,b in enumerate(pairs(root,i,mesh),1):
            delta = case.frame(STRIDE*j)-tiles(b,P)
            xs.append(inputs(b).astype("f"))
            ys.append((delta[:,:4].reshape(1024,-1)@w.T).astype("f"))
    return torch.from_numpy(np.concatenate(xs)),torch.from_numpy(np.concatenate(ys))


def save(path, mesh, net, mean, scale, gain):
    with path.open("wb") as f:
        f.write(b"OTCL0001")
        f.write(struct.pack("<5id",mesh,P,R,len(CLOSURE),3,gain))
        np.asarray(CLOSURE,dtype="<i4").tofile(f)
        for x in [mean, scale]:
            np.asarray(x,dtype="<f8").tofile(f)
        for layer in [net[0],net[2],net[4]]:
            f.write(struct.pack("<i",layer.out_features))
            for a in (layer.weight,layer.bias):
                np.asarray(a.detach(),dtype="<f8").tofile(f)


def train(root, mesh):
    start = time.perf_counter()
    torch.manual_seed(721)
    stem = root/f"m{mesh}/p16_r20"
    graph = Graph.load(stem/"silu2.npz")
    basis = SharedPOD.load(stem/"pod.npz").basis[:4*P*P]
    x,y = batches(root,mesh,basis[:,:R])
    mean,scale = x.mean(0),x.std(0)
    if scale.min()<=0:
        raise ValueError("Constant stencil column")
    x.sub_(mean).div_(scale)
    net = nn.Sequential(nn.Linear(FEATURES,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,R))
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    val = []
    for i in VALID:
        for frame in (75,90,100):
            b = pairs(root,i,mesh)[frame//STRIDE-1]
            q = fine(i).frame(frame)[0]
            val.append((b,q,(torch.tensor(inputs(b),dtype=torch.float32)-mean)/scale))
    best, history = np.inf, []
    for step in range(1,max(CHECKPOINTS)+1):
        idx = torch.randint(len(x),(256,))
        loss = nn.functional.mse_loss(net(x[idx]),y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step not in CHECKPOINTS:
            continue
        estimates = []
        with torch.no_grad():
            for b,q,u in val:
                z = net(u).numpy().astype(float)
                estimates.append([z@basis[:,:R].T,graph.lift(z)@basis.T])
        for gain in GAINS:
            err = []
            for (b,q,_), ds in zip(val,estimates):
                error = b-q
                norm = np.linalg.norm(q)
                pair = [np.linalg.norm(error)/norm]
                for d in ds:
                    corrected = error.copy()
                    corrected[:4] += hydro_change(b,gain*d)
                    pair.append(np.linalg.norm(corrected)/norm)
                err.append(pair)
            rms = np.sqrt(np.mean(np.square(err),axis=0))
            score = float(np.mean(rms[1:]**2))
            entry = dict(mesh=mesh,step=step,gain=gain,control=float(rms[0]),pod=float(rms[1]),
                         autoencoder=float(rms[2]),score=score)
            history.append(entry)
            if score < best:
                best, choice = score, entry
                save(root/"packages"/f"m{mesh}.cl",mesh,net,mean,scale,gain)
    write_csv(stem/"validation.csv",history)
    result = dict(choice=choice,train=CLOSURE,valid=VALID,validation_frames=[75,90,100],
                  n=len(x),seed=721,seconds=time.perf_counter()-start)
    (root/"packages"/f"m{mesh}.closure.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--meshes",type=int,nargs="+",default=MESHES+BUDGET)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for mesh in args.meshes:
        train(args.root,mesh)
