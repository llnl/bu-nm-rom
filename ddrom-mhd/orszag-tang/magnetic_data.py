"""Local six-field discrepancy data for the MHD magnetic study."""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import eigh

from discrepancy_data import CLOSURE, VALID, TEST, ROOT as PAIRED, fine, pairs, tiles

ROOT = Path("results/magnetic")
FRESH = (39,101)
ANCHORS = (44,72,104,152,204,288)
# Evaluation grid fixed before model selection.
MESHES = (32,36,40,44,48,52,56,60,64,68,72,76,80,88,96,104,112,120,128,136,
          144,148,152,160,168,176,184,192,204,216,228,240,252,264,276,282,288)
TRAIN_FRAMES = (10,20,25,30,40,50,60,70,75,80,85,90,95,100)
NFEATURES = 386


def features(b,p,mesh,t):
    """Six 8x8 channels on a 2p-wide periodic stencil plus resolution and time."""
    step=p//4
    pos=np.arange(-p//2+step//2,512-p//2+step//2,step)
    q=np.take(np.take(b,pos,axis=1,mode="wrap"),pos,axis=2,mode="wrap")
    q=np.pad(q,((0,0),(0,4),(0,4)),mode="wrap")
    stencil=np.lib.stride_tricks.sliding_window_view(q,(8,8),axis=(1,2))
    result=np.empty(((512//p)**2,NFEATURES))
    result[:,:384]=stencil[:,::4,::4].transpose(1,2,0,3,4).reshape(-1,384)
    result[:,384:]=[np.log(mesh/128.),t]
    return result


def snapshots(indices,frames,anchors=ANCHORS):
    if not set(indices)<=set(CLOSURE+VALID):
        raise ValueError("Training and validation data only")
    for i in indices:
        truth=fine(i)
        forecasts={m:pairs(PAIRED,i,m) for m in anchors}
        for j in frames:
            q=truth.frame(j)[0]
            for m,b in forecasts.items():
                yield i,m,j,b[j//5-1],q


def prepare(p,root):
    root.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(721)
    count={8:1024,16:512,32:128}[p]
    rows=count*len(TRAIN_FRAMES)*len(CLOSURE)*len(ANCHORS)
    x=np.empty((rows,NFEATURES),np.float32)
    y=np.empty((rows,6*p*p),np.float32)
    for j,(_,m,frame,b,q) in enumerate(snapshots(CLOSURE,TRAIN_FRAMES)):
        idx=rng.choice((512//p)**2,count,replace=False)
        sl=slice(j*count,(j+1)*count)
        x[sl]=features(b,p,m,frame*.01)[idx]
        y[sl]=tiles(q-b,p).reshape(-1,6*p*p)[idx]
    # Project onto one orthonormal basis for all meshes and all patches.
    # Randomized range finder for the wide 32² patch matrix.
    if p==32:
        v=rng.standard_normal((y.shape[1],160)).astype("f")
        for _ in range(3):
            v=np.linalg.qr(y.T@(y@v),mode="reduced")[0]
        z=y@v
        _,u=eigh((z.T@z).astype(float))
        basis=v@u[:,::-1][:,:96]
    else:
        _,u=eigh((y.T@y).astype(float),subset_by_index=(y.shape[1]-96,y.shape[1]-1))
        basis=u[:,::-1]
    basis=np.linalg.qr(basis)[0]
    codes=y@basis.astype("f")
    mean=x.mean(0,dtype=float)
    scale=x.std(0,dtype=float)
    x-=mean
    x/=scale
    np.savez(root/f"train{p}.npz",x=x,y=codes,basis=basis,mean=mean,scale=scale,
             train=CLOSURE,anchors=ANCHORS,frames=TRAIN_FRAMES)
    print("patch",p,rows,"samples, captured",np.square(codes).sum()/np.square(y).sum(),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patches",nargs="+",type=int,default=[8,16,32])
    for p in ap.parse_args().patches:
        prepare(p,ROOT)
