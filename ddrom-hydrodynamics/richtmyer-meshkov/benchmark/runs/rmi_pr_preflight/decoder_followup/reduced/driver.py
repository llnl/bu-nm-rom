"""Advance the reduced fan, then decode all 105 frames into dense storage."""
from train_fan import wave
from fit_donors import P,sha,read
from dataclasses import asdict
import run_sampled as parent
import ctypes as ct
from time import perf_counter
import numpy as np
Report=parent.Report
def compile_native(source):
    tmp,fp,cmd=parent.compile_native(source)
    fp.lib=ct.CDLL(cmd[-2])
    fp.install=fp.lib.fan_setup
    fp.install.argtypes=[ct.c_void_p]
    fp.install.restype=None
    fp.emit=fp.lib.materialize
    fp.emit.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]
    fp.emit.restype=None
    return tmp,fp,cmd
def calculate(args,fp,cfg,patch):
    assert cfg.nx==768 and cfg.ny==192 and cfg.frames==105 and cfg.mode==2 and cfg.phase==0
    assert cfg.density_left==1 and cfg.pressure==1 and cfg.gamma==1.4
    s,rs,us,ps,p,u,L,H,R=wave(asdict(cfg))
    c=read(P/'fan.json')
    assert c['source']==sha(P/'train_fan.py')
    params=np.zeros(64,np.float32)
    X=[rs,us,ps,p,u,L,H,R,cfg.density_right,cfg.interface_x]+c['response']
    params[:len(X)]=X
    fp.install(params.ctypes.data)
    sub=parent.repeated_config(cfg,2,patch.tile)
    init=parent.period_data(parent.fom.initial(cfg),sub.ny,2).astype(np.float32)
    inflow=parent.fom.inflow(sub).astype(np.float32)
    op=parent.run_fast.make_map(patch,args)
    times=np.linspace(0.,cfg.final_time,cfg.frames)
    compact=np.empty((cfg.frames*96 if args.check else 96+cfg.frames-1,768,5),np.float32)
    budgets=np.empty((cfg.frames,5));steps=np.empty(24000);history=np.empty((cfg.frames,4))
    rec=Report()
    matrices=parent.fit.matrices(args.m)
    rule=parent.Rule(args.m,args.stride,args.pad,parent.MODES.index(args.mode),int(args.check),
              args.cutoff,args.tracer,args.floor,*(a.ctypes.data for a in matrices),
              args.velocity_weight,args.contact_floor,args.tail_floor,args.tail_start,args.tail_pad,
              args.tracer_mode,int(args.condense_budget),int(args.harmonic_everywhere),args.outer_width,
              args.fine_floor)
    start=perf_counter()
    code=fp(sub.nx,sub.dx,sub.dy,sub.gamma,sub.cfl,init,inflow,len(times),times,
        ct.byref(op),ct.byref(rule),compact,budgets,steps,len(steps),ct.byref(rec),history)
    staged=perf_counter()
    if code:state=None
    elif args.check:state=np.tile(compact.reshape(105,96,768,5),(1,2,1,1))
    else:
        state=np.empty((105,192,768,5),np.float32)
        fp.emit(state.ctypes.data,compact.ctypes.data,cfg.frames)
    end=perf_counter()
    fp.core,fp.restore=staged-start,end-staged
    return code,state,times,budgets*2,steps[:int(rec.steps)],history,rec,end-start
