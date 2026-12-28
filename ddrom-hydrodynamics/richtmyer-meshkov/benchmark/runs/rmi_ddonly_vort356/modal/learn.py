"""Fit and export a compact translating axial shear basis on train-01..08 only."""
from train import P, F, sha, parents, riemann, metrics
import numpy as np
import json
W,K,R=72,12,24
X=(np.arange(W)+.5-W/2)/192.
S=np.sin(np.arange(1,K+1)*2*np.pi/96)*192.
angles=2*np.pi*(np.arange(96)+.5)/96
def strength(c,ust):
    return ust*(c['density_right']-1)/(c['density_right']+1)*c['amplitude']*4*np.pi

def build():
    obs=[]
    ids={}
    for parent,q,t in parents():
        c,D,rs,us,ps,ust,rst,ta,vort,e,xc,ac,y=metrics(parent,q,t)
        ids[parent['id']]=parent['trajectory_sha256']
        phi=np.outer(np.arange(1,K+1),angles+c['phase'])
        basis=2./96*np.sin(phi)
        projected=basis@vort
        amplitude=strength(c,ust)
        x=(np.arange(e.shape[1])+.5)/192-c['interface_x']
        mask=ta>-.08
        for frame in np.where(mask)[0]:
            obs.append((c,ust*ta[frame],xc[frame]-c['interface_x'],e[frame].sum(),x,projected[frame],amplitude))
    # Linear least squares for transport in a frame moving with the Riemann speed.
    # Distant shifts contribute no data from this project's development benchmark.
    regression=[];target=[]
    for c,s,xc,ee,x,v,a in obs:
        if s>.04:
            regression.append([1,s,s*(c['density_right']-2.5),s*(c['amplitude']-.09),s*(c['mach']-1.35)])
            target.append(xc)
    beta=np.linalg.lstsq(regression,target,rcond=None)[0]
    vrows=[];inputs=[];energy=[];mass=[];amplitudes=[]
    for c,s,xc,ee,x,v,a in obs:
        center=beta@[1,s,s*(c['density_right']-2.5),s*(c['amplitude']-.09),s*(c['mach']-1.35)]
        aligned=np.array([np.interp(X+center,x,row) for row in v])
        vrows.append(aligned/a)
        amplitudes.append(a)
        inputs.append([s,c['mach'],c['density_right'],c['amplitude']])
        energy.append(ee);mass.append(.5*np.sum(aligned**2))
    data=np.array(vrows).reshape(len(vrows),-1)
    u,d,v=np.linalg.svd(data,full_matrices=False)
    amps=u[:,:R]*d[:R]
    modes=v[:R].reshape(R,K,W)
    assert np.max(abs(modes.reshape(R,-1)@modes.reshape(R,-1).T-np.eye(R)))<1e-12
    np.savez(P/'model.npz',beta=beta,modes=modes,amps=amps,inputs=inputs)
    meta=dict(manifest_sha256=sha(F/'manifest.json'),parents=ids,source={p:sha(P/p) for p in ('train.py','learn.py')},samples=len(obs),width=W,harmonics=K,rank=R,model_sha256=sha(P/'model.npz'),beta=beta.tolist(),
              transport_rms=float(np.std(np.array(regression)@beta-target)),
              projected_energy_fraction=sum(mass)/sum(energy),
              retained_modal_fraction=(np.cumsum(d*d)[:R]/np.sum(d*d)).tolist())
    (P/'training.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(json.dumps(meta,indent=2))

def export(cfg,rank=R):
    c=vars(cfg)
    D,rs,us,ps,ust,rst=riemann(c)
    pstar=ps+rs*us**2+rs*us*(ust-us)/(1-rs/rst)-rs*us*ust if False else ps+rs*rst*(ust-us)**2/(rst-rs)
    corr=(rs*us-rst*ust)/(pstar+rst*ust**2-ps-rs*us**2)
    impulse=rs*us+corr*(ps+rs*us**2)
    inj=ust/impulse
    offset=-ust*(cfg.interface_x-cfg.shock_x)/D
    m=np.load(P/'model.npz')
    beta=m['beta']
    stretch=beta@[0,1,cfg.density_right-2.5,cfg.amplitude-.09,cfg.mach-1.35]
    center=cfg.interface_x+beta[0]
    abscissa=np.arange(-.06,1.56,.02)
    x,g,r,a=m['inputs'].T
    sigma=.019+.031*np.maximum(abscissa,0)
    weight=-.5*((x[None,:]-abscissa[:,None])/sigma[:,None])**2
    weight-=.5*(((g-cfg.mach)/.06)**2+((r-cfg.density_right)/.38)**2+((a-cfg.amplitude)/.015)**2)
    w=np.exp(weight-np.max(weight,axis=1,keepdims=True))
    w/=w.sum(1,keepdims=True)
    coeff=w@m['amps'][:,:rank]
    vort=(coeff@m['modes'][:rank].reshape(rank,-1)).reshape(len(coeff),K,W)
    # Constant extension in the moving frame beyond the donor range. Damped
    # smoothly according to a diffusive square-root width past transport 1.3.
    angle=np.outer(np.arange(1,K+1),angles+cfg.phase)
    ux=np.cos(angle).T@(vort/S[None,:,None])*strength(c,ust)
    band=np.minimum(1,np.maximum(0,(1.55-abscissa)/.25))
    band*=np.clip((abscissa+.06)/.055,0.,1.)
    ux*=band[:,None,None]
    ux-=ux.mean(axis=1,keepdims=True)
    print('closure',corr,inj,offset,center,stretch,'max shift',np.max(abs(ux)))
    density=np.max(abs(ux),axis=1)
    meta=np.array([corr, inj, offset, center, stretch, abscissa[0], 1./.02,len(abscissa)])
    return np.concatenate([meta,density.ravel(),ux.ravel()]).astype(np.float32)
if __name__=='__main__':build()
