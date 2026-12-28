"""Reconstruct a compact donor harmonic dictionary before solving the new initial condition."""
from pathlib import Path
import ctypes as ct
import numpy as np
import driver,learn
from fit_donors import read,sha
HERE=Path(__file__).resolve().parent
Report=driver.Report
def compile_native(source):
    tmp,fp,cmd=driver.compile_native(source)
    fp.install_shear=fp.lib.install_shear
    fp.install_shear.argtypes=[ct.c_void_p]
    fp.install_shear.restype=None
    return tmp,fp,cmd

def harmonic(cfg,rank):
    assert cfg.phase==0 and cfg.mode==2 and cfg.nx==768 and cfg.ny==192
    training=read(learn.P/'training.json')
    assert len(training['parents'])==8 and sha(learn.P/'model.npz')==training['model_sha256']
    raw=learn.export(cfg,rank)
    n=int(raw[7])
    half=raw[8+n*72:].reshape(n,96,72)[:,:48,20:52].astype(float)
    rows=half.reshape(n,24,2,32).mean(2)
    rows-=rows.mean(1,keepdims=True)
    amp=np.max(np.abs(rows),axis=(1,2))
    meta=raw[[5,6,7,3,4]]
    table=np.concatenate((meta,amp,rows.ravel())).astype('f')
    assert np.isfinite(table).all()
    return table
def calculate(args,fp,cfg,patch):
    table=harmonic(cfg,args.shear_rank)
    fp.install_shear(table.ctypes.data)
    return driver.calculate(args,fp,cfg,patch)
