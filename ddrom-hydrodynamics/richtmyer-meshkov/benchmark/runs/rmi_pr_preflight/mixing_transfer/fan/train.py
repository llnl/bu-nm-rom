"""Learn normalized donor concentration profiles in moving volume coordinates."""
from pathlib import Path
from train_fan import wave
from fit_donors import D,read,sha,store
import numpy as np
HERE=Path(__file__).resolve().parent
MAX=96
AMPLITUDE=.09
def coordinates(c,q):
    speed,rs,us,ps,p,u,rl,rh,sr=wave(c)
    xi=c['interface_x']
    light=(q[...,0]-q[...,4]).sum(-1).mean(-1)/192
    d=light-rs*xi
    ref=np.maximum(0.,xi+d*sr/(rs*us))
    center=np.where(d>0,(light-(rs-rl)*ref)/rl,xi)
    return center

def sample(parent):
    path=D/parent['path']
    assert parent['split']=='train' and sha(path)==parent['trajectory_sha256']
    c=parent['config']
    with np.load(path,allow_pickle=False) as f:
        q=f['states'][:,:96]
    assert c['nx']/c['width']==192 and c['ny']==192 and c['mode']==2
    theta=2*np.pi*(np.arange(96)+.5)/96+c['phase']
    levels=np.argsort(-np.cos(theta))
    center=coordinates(c,q)
    delta=center-c['interface_x']
    grid=(np.arange(c['nx'])+.5)/192
    z=q[...,4]/q[...,0]
    vals=[]
    for f,b in enumerate(center):
        request=b+(np.arange(-MAX,MAX)+.5)*(c['amplitude']/AMPLITUDE)/192
        v=np.asarray([np.interp(request,grid,z[f,i],left=0.,right=1.) for i in levels])
        vals.append(v.reshape(12,8,2*MAX))
    return np.asarray(vals),delta

def train():
    meta=read(D/'manifest.json')
    parents=[p for p in meta['parents'] if p['split']=='train']
    assert len(parents)==8
    rows=[sample(p) for p in parents]
    values,coord=(np.concatenate(x,axis=0) for x in zip(*rows))
    # Fixed longitudinal projection. All phases contribute equally within one folded bin.
    knots=np.arange(0,1.851,.05)
    bandwidth=.085
    weights=np.exp(-.5*((knots[:,None]-coord[None,:])/bandwidth)**2)
    weights[0]=coord<=0
    weights/=weights.sum(1,keepdims=True)
    def regress(a):
        return (weights@a.mean(2).reshape(len(coord),-1)).reshape(len(knots),12,2*MAX)
    avg=regress(values)
    mixed=(values>=.05)&(values<=.95)
    mixed_occupancy=regress(mixed)
    mixed_numerator=regress(values*mixed)
    dest=HERE/'shoulders.npz'
    with dest.open('xb') as fp:
        np.savez_compressed(fp,avg=avg.astype('f'),mixed_numerator=mixed_numerator.astype('f'),
                            mixed_occupancy=mixed_occupancy.astype('f'),knots=knots)
    record=dict(source=sha(Path(__file__)),file=dest.name,model_sha256=sha(dest),
                donor_manifest=sha(D/'manifest.json'),training={p['id']:p['trajectory_sha256'] for p in parents},
                seed=meta['seed'],optimizer='closed-form normalized Gaussian regression',samples=len(coord),
                center='volume lift from light material column',max_coordinate=float(coord.max()),bandwidth=bandwidth,
                bins=12,reference_amplitude=AMPLITUDE)
    store(HERE/'shoulders.json',record)
    print('train',record['samples'],record['max_coordinate'],record['model_sha256'])
    for i in [0,4,12,20,28,34,37]:
        print(knots[i],np.round(MAX-avg[i].sum(-1),1))
if __name__=='__main__':train()
