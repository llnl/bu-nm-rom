"""Learn mean-preserving axial details and three-band transverse density contrast from donor parents."""
from pathlib import Path
import json,hashlib
import numpy as np
P=Path(__file__).resolve().parent
R=P.parents[2]
D=R/'rmi_dg_fine_20261225/donors'
A=R/'rmi_ddonly_full_gate/ultrafast/shape'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def store(p,record):
    with p.open('x') as f:json.dump(record,f,indent=2,allow_nan=False);f.write('\n')
def train():
    m=read(D/'manifest.json')
    rows=[row for row in m['parents'] if row['split']=='train']
    assert len(rows)==8
    # Distinct native widths in cells. Use four different coarse grid origins.
    groups=[24,28,32,36,40,44,48,52,56,60,64,72,80,96]
    stats={k:np.zeros((3,5)) for k in groups}
    transverse=np.zeros((24,3))
    for parent in rows:
        source=D/parent['path']
        assert sha(source)==parent['trajectory_sha256']
        data=np.load(source)
        q=data['states'][:,:96].astype(float)
        cfg=parent['config']
        assert cfg['nx']/cfg['width']==cfg['ny']==192 and cfg['mode']==2
        phase=cfg['phase']
        rho=q[...,0]
        mu=rho.mean(1)
        trg=mu[:,None]
        tr=q[...,4].mean(1)
        r=cfg['density_right']
        predicted=(r-1)*np.minimum(mu-tr,tr/r)
        predicted*=((tr>.05*mu)&(tr<.95*mu))
        for k in range(1,25):
            y=np.arange(96)
            order=np.argsort(np.cos(2*np.pi*(y+.5)/96+phase))
            phi=np.zeros(96)
            phi[order[:2*k]]=1
            phi[order[-2*k:]]=-1
            coef=np.einsum('tyx,y->tx',rho-trg,phi,optimize=True)/(4*k)
            transverse[k-1]+=np.array([(predicted**2).sum(),(predicted*coef).sum(),(coef**2).sum()])
        ax=q.mean(axis=1)
        ax[...,0]-=ax[...,4]
        for k in groups:
            for start in range(0,k,k//4):
                n=(ax.shape[1]-start)//k
                v=ax[:,start:start+k*n].reshape(len(q),n,2,k//2,5).mean(axis=3)
                means=v.mean(axis=2)
                a,b=np.diff(means,axis=1)[:,:-1],np.diff(means,axis=1)[:,1:]
                # Opposed slope, independent regression by conservative component.
                u=np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
                target=.5*(v[:,1:-1,1]-v[:,1:-1,0])
                stats[k]+=np.array([(u**2).sum((0,1)),(u*target).sum((0,1)),(target**2).sum((0,1))])
    models={}
    for k,(uu,ut,tt) in stats.items():
        coeff=ut/np.maximum(uu,1.e-12)
        beta=float((ut[0]+ut[4])/(uu[0]+uu[4]))
        models[k]=dict(components=coeff.tolist(),overall=float(ut.sum()/uu.sum()),materials=beta,
                        common=float(np.clip(ut.sum()/uu.sum(),0,1)),cross_products=stats[k].tolist())
    result=dict(source=sha(Path(__file__)),parents={r['id']:r['trajectory_sha256'] for r in rows},
            manifest=sha(D/'manifest.json'),axial=models,transverse=transverse.tolist(),
            contrast=(transverse[:,1]/transverse[:,0]).tolist(),objective='least squares opposing symmetric detail, independent training parents only')
    store(P/'trained.json',result)
    print({k:round(models[k]['common'],4) for k in groups})
    print('training contrasts',np.round(result['contrast'],3))
if __name__=='__main__':train()
