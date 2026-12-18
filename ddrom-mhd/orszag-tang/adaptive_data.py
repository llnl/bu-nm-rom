"""Offline paired data for the patch-local sampled Athena++ residual study."""
import argparse
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from magnetic_data import ANCHORS, CLOSURE, VALID, TRAIN_FRAMES, snapshots
from discrepancy_data import fine
from ot_windows import Windows

ROOT = Path("results/adaptive")
PATCHES = (4,8,12,16,20,24,28,32,36,40,48,56,64)
HOLDOUT = (47,93)
DT = .01/64


def origins(p):
    """Spread any overlap evenly across a periodic axis, including the wrap."""
    if p not in PATCHES:
        raise ValueError("Unknown patch size")
    n = (512+p-1)//p
    return np.indices((n,n)).reshape(2,-1).T*512//n


def extract(b,xy,offset):
    j,i = ((xy[:,:,None]+offset)%512).transpose(1,0,2)
    return b[:,j[:,:,None],i[:,None,:]].transpose(1,0,2,3).copy(order="C")


def stencil(b,xy,p,m,t):
    h = p//4
    x = extract(b,xy,np.arange(8)*h+h//2-p//2).reshape(len(xy),-1)
    return np.column_stack([x,np.full(len(x),np.log(m/128)),np.full(len(x),t)])


def assemble(y,p):
    xy = origins(p)
    if 512%p==0:
        return y.reshape(512//p,512//p,6,p,p).transpose(2,0,3,1,4).reshape(6,512,512)
    q = np.zeros((6,512,512))
    count = np.zeros((512,512))
    for (j,i),v in zip(xy,y.reshape(-1,6,p,p)):
        rows = (j+np.arange(p)[:,None])%512
        cols = (i+np.arange(p))%512
        q[:,rows,cols] += v
        count[rows,cols] += 1
    return q/count


def sample(p,ids,frames,count,seed):
    loc = origins(p)
    rng = np.random.default_rng(seed)
    n = len(ids)*len(frames)*len(ANCHORS)*count
    x = np.empty((n,386),"f")
    y = np.empty((n,6*p*p),"f")
    r = np.empty((n,96),"f")
    # One 4x4 sample at each training patch center. The state is the uncorrected lift.
    w = Windows(fine(CLOSURE[0]).model,loc[:count])
    for j,(_,m,frame,b,q) in enumerate(snapshots(ids,frames)):
        xy = loc[rng.choice(len(loc),count,replace=False)]
        sl = slice(j*count,(j+1)*count)
        x[sl] = stencil(b,xy,p,m,frame*.01)
        y[sl] = extract(q-b,xy,np.arange(p)).reshape(count,-1)
        w.origins = np.ascontiguousarray(xy+p//2-2,np.int32)%512
        r[sl] = w.rhs(b[None],DT).reshape(count,96)*DT
    return x,y,r


def prepare(p):
    path = ROOT/f"data{p}.npz"
    if path.exists():
        return
    ROOT.mkdir(exist_ok=True,parents=True)
    count = min(len(origins(p)),384, max(48,160000//(p*p)))
    x,y,r = sample(p,CLOSURE,TRAIN_FRAMES,count,724)
    # Train-only orthonormal basis. The larger patch matrices use randomized POD.
    if p<=12:
        _,u = eigh((y.T@y).astype(float),subset_by_index=(y.shape[1]-96,y.shape[1]-1))
        basis = u[:,::-1]
    else:
        u = np.random.default_rng(725).standard_normal((y.shape[1],144),dtype=np.float32)
        for _ in range(3):
            u = np.linalg.qr(y.T@(y@u),mode="reduced")[0]
        v = y@u
        _,a = eigh((v.T@v).astype(float))
        basis = u@a[:,::-1][:,:96]
    basis = np.linalg.qr(basis)[0]
    z = y@basis.astype("f")
    del y
    vx,vy,vr = sample(p,VALID,(75,90,100),min(count,128),727)
    vz = vy@basis.astype("f")
    mean,scale = x.mean(0,dtype=float),x.std(0,dtype=float)
    rs = np.sqrt(np.mean(r.astype(float)**2,axis=0))
    assert min(scale.min(),rs.min())>0
    np.savez(path,x=((x-mean)/scale).astype("f"),y=z,r=(r/rs).astype("f"),
             vx=((vx-mean)/scale).astype("f"),vy=vz,vr=(vr/rs).astype("f"),
             mean=mean,scale=scale,rs=rs,basis=basis,train=CLOSURE,valid=VALID,
             mesh=ANCHORS,frames=TRAIN_FRAMES,dt=DT)
    print(p,len(x),len(vx),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patches",type=int,nargs="+",default=PATCHES)
    ap.add_argument("--workers",type=int,default=1)
    args=ap.parse_args()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(prepare,args.patches))
