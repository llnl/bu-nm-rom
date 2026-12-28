"""Frozen width-96 projected shear model with a rank-one flank decoder."""
import run_sampled as parent
from run_sampled import repeated_config,period_data,fit,learn,run_fast,fom,Rule,Report,MODES
import ctypes as ct
import numpy as np
from time import perf_counter

def compile_native(source):
    tmp,fp,cmd=parent.compile_native(source)
    fp.lib=ct.CDLL(cmd[-2])
    fp.emit=fp.lib.shear_output
    fp.emit.argtypes=[parent.run_case.F32]*4+[ct.c_int]
    fp.emit.restype=None
    return tmp,fp,cmd

def calculate(args,fp,cfg,patch):
    assert (cfg.frames,cfg.nx,cfg.ny)==(105,768,192)
    sub=repeated_config(cfg,2,patch.tile)
    init=period_data(fom.initial(cfg),sub.ny,2).astype(np.float32)
    inflow=fom.inflow(sub).astype(np.float32)
    op=run_fast.make_map(patch,args)
    times=np.linspace(0.,cfg.final_time,cfg.frames)
    sparse=(args.mode==MODES[0] and not args.check and min(args.tracer,args.floor,args.cutoff)>10)
    state=np.empty((sub.ny+2*(cfg.frames-1),sub.nx,5) if sparse else (cfg.frames,sub.ny,sub.nx,5),dtype=np.float32)
    budgets=np.empty((cfg.frames,5))
    steps=np.empty(24000)
    history=np.empty((cfg.frames,4))
    rec=Report()
    matrices=fit.matrices(args.m)
    param=learn.export(cfg,rank=getattr(args,"rank",24)) if cfg.nx==768 else None
    samples=np.zeros((cfg.frames,1000),np.float32)
    rule=Rule(args.m,args.stride,args.pad,MODES.index(args.mode),int(args.check),
              args.cutoff,args.tracer,args.floor,*(a.ctypes.data for a in matrices),
              args.velocity_weight,args.contact_floor,args.tail_floor,args.tail_start,args.tail_pad,
              args.tracer_mode,int(args.condense_budget),int(args.harmonic_everywhere),args.outer_width,
              args.fine_floor,None if param is None else param.ctypes.data,samples.ctypes.data)
    start=perf_counter()
    code=fp(sub.nx,sub.dx,sub.dy,sub.gamma,sub.cfl,init,inflow,len(times),times,
        ct.byref(op),ct.byref(rule),state,budgets,steps,len(steps),ct.byref(rec),history)
    staged=perf_counter()
    if not code and sparse:
        compact=state
        state=np.empty((cfg.frames,cfg.ny,cfg.nx,5),np.float32)
        fp.emit(state,compact,param,samples,cfg.frames)
    elif not code:
        state=np.tile(state,(1,2,1,1))
    elapsed=perf_counter()-start
    fp.core=staged-start
    fp.restore=elapsed-fp.core
    args.samples=samples
    return code,state,times,budgets*2,steps[:int(rec.steps)],history,rec,elapsed
