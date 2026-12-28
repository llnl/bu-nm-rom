"""Moving-fan tracer projection with frozen donor profiles and native four-row output."""
from pathlib import Path
import ctypes as ct
import numpy as np
import driver
from fit_donors import read,sha
HERE=Path(__file__).resolve().parent
Report=driver.Report

def compile_native(source):
    tmp,fp,cmd=driver.compile_native(source)
    fp.set_profile=fp.lib.set_profile
    fp.set_profile.argtypes=[ct.c_void_p]
    fp.set_profile.restype=None
    return tmp,fp,cmd

def transfer(cfg,bands,wm):
    record=read(HERE/'shoulders.json')
    assert sha(HERE/'train.py')==record['source'] and sha(HERE/'shoulders.npz')==record['model_sha256']
    assert cfg.phase==0 and cfg.mode==2 and cfg.nx==768 and cfg.ny==192
    edge={3:[0,5,7],12:list(range(12))}[bands]
    with np.load(HERE/'shoulders.npz',allow_pickle=False) as data:
        stats=data['avg'].astype(float)+wm*data['mixed_numerator']
        denom=1+wm*data['mixed_occupancy']
    val=np.add.reduceat(stats,edge,axis=1)/np.add.reduceat(denom,edge,axis=1)
    x=np.arange(-96,96)+.5
    s=record['reference_amplitude']/cfg.amplitude
    if abs(s-1)>1e-6:
        for u in val.reshape(-1,len(x)):u[:]=np.interp(x*s,x,u,left=0,right=1)
    assert val.shape==(38,bands,192) and np.isfinite(val).all()
    return np.ascontiguousarray(np.clip(val,0,1),dtype='f')

def calculate(args,fp,cfg,patch):
    table=transfer(cfg,args.phases,args.mix_weight)
    fp.set_profile(table.ctypes.data)
    return driver.calculate(args,fp,cfg,patch)
