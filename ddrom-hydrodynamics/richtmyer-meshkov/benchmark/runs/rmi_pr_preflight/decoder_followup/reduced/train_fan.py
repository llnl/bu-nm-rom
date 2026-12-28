"""Fit a low-order transport curve from donor material-column integrals."""
from fit_donors import *
def wave(c):
    mach=c['mach'];g=c['gamma'];rho=c['density_right']
    S=mach*np.sqrt(g);rs=(g+1)*mach**2/(2+(g-1)*mach**2);us=S*(1-1/rs)
    ps=1+2*g*(mach**2-1)/(g+1)
    def drop(p,r,b):return (p-b)*np.sqrt(2/(r*((g+1)*p+(g-1)*b)))
    a,b=ps,4*ps
    for _ in range(60):
        p=(a+b)/2
        if drop(p,rs,ps)+drop(p,rho,1)>us:b=p
        else:a=p
    U=drop(p,rho,1)
    L=rs*((g+1)*p+(g-1)*ps)/((g-1)*p+(g+1)*ps)
    H=rho*((g+1)*p+(g-1))/((g-1)*p+(g+1))
    R=(L*U-rs*us)/(L-rs)
    return S,rs,us,ps,p,U,L,H,R
def train():
    stats=[]
    parents=read(D/'manifest.json')['parents']
    for m in parents:
        if m['split']!='train':continue
        assert sha(D/m['path'])==m['trajectory_sha256']
        a=np.load(D/m['path']);c=m['config']
        q=a['states'][:,:96];t=a['times']
        X=np.sum(1-q[...,4]/q[...,0],axis=2)/192
        phi=np.cos(2*np.pi*(np.arange(96)+.5)/96+c['phase'])
        S,rs,us,ps,p,U,L,H,R=wave(c)
        s=U*(t-(c['interface_x']-c['shock_x'])/S)
        coef=2*X@phi/96
        for b,v in zip(s,coef,strict=True):
            if b>=0:stats.append([float(b),float(v/c['amplitude'])])
    coord,amp=np.array(stats).T
    knots=np.arange(0,2.61,.1)
    ts=[]
    for point in knots:
        weights=np.exp(-.5*((coord-point)/.12)**2)
        ts.append(float(weights@amp/weights.sum()))
    info=dict(source=sha(Path(__file__)),parents={m['id']:m['trajectory_sha256'] for m in parents if m['split']=='train'},
              coords=knots.tolist(),response=ts,samples=len(stats),max_train_coord=float(coord.max()),kernel_width=.12)
    store(P/'fan.json',info)
    print(info['max_train_coord'],np.round(ts,3))
if __name__=='__main__':train()
