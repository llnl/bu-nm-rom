"""Co-moving donor shear map. Only the eight independent training parents enter."""
import hashlib, json
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parent
F=P/'../../rmi_dg_fine_20261225/donors'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def parents():
    parents=[f for f in json.loads((F/'manifest.json').read_text())['parents'] if f['split']=='train']
    assert len(parents)==8
    for parent in parents:
        file=F/parent['path']
        assert sha(file)==parent['trajectory_sha256']
        a=np.load(file)
        yield parent,a['states'][:,:96].astype(np.float64),a['times']

def riemann(cfg):
    M=cfg['mach']
    g=cfg['gamma']
    r=cfg['density_right']
    D=M*np.sqrt(g)
    rs=(g+1)*M*M/(2+(g-1)*M*M)
    us=D*(1-1/rs)
    ps=1+2*g*(M*M-1)/(g+1)
    def vel(p,r0,p0):return (p-p0)*np.sqrt(2/(r0*((g+1)*p+(g-1)*p0)))
    a,b=ps,4*ps
    for _ in range(60):
        p=.5*(a+b)
        if vel(p,rs,ps)+vel(p,r,1)>us:b=p
        else:a=p
    ust=vel(p,r,1)
    rst=rs*((g+1)*p+(g-1)*ps)/((g-1)*p+(g+1)*ps)
    return D,rs,us,ps,ust,rst

def metrics(parent,q,t):
    c=parent['config']
    D,rs,us,ps,ust,rst=riemann(c)
    d=(c['interface_x']-c['shock_x'])
    x0=c['interface_x']
    ta=t-d/D
    u=q[...,1]/q[...,0];v=q[...,2]/q[...,0]
    vort=192*(np.gradient(v,axis=2)+.5*(np.roll(u,1,axis=1)-np.roll(u,-1,axis=1)))
    e=(vort*vort).mean(axis=1)
    x=(np.arange(e.shape[-1])+.5)/192
    xc=e@x/(e.sum(axis=-1)+1.e-10)
    mass=(q[...,0]-q[...,4]).mean(axis=1).sum(axis=1)/192
    ac=(mass-mass[0]-d*(rs-1))/rst
    y=(1-q[...,4]/q[...,0]).mean(1).sum(1)/192
    return c,D,rs,us,ps,ust,rst,ta,vort,e,xc,ac,y

if __name__=='__main__':
    for p,q,t in parents():
        c,D,rs,us,ps,ust,rst,ta,vort,e,xc,ac,y=metrics(p,q,t)
        print(p['id'],ust,rs*us/rst)
        for j in (4,6,8,10,14,18,22,26,29):
            print(' '.join(f'{v:8.4f}' for v in [ta[j],e[j].sum(),xc[j]-c['interface_x'],ta[j]*ust,ac[j],y[j]-c['interface_x']]))
