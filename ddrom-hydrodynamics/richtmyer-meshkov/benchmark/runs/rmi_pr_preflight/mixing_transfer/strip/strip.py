"""Production-only decoder replacement, unmodified archival diagnostic."""
import ctypes as ct
from time import perf_counter
import numpy as np
import run_sampled as parent
from run_sampled import repeated_config,period_data,fit,run_fast,fom,Rule,Report,MODES

def compile_native(source):
    tmp,fp,cmd=parent.compile_native(source)
    fp.lib=ct.CDLL(cmd[-2])
    fp.emit=fp.lib.write_strip
    fp.emit.argtypes=[parent.run_case.F32,parent.run_case.F32,ct.POINTER(ct.c_int),parent.run_case.F32,ct.c_int]
    fp.emit.restype=None
    return tmp,fp,cmd

def calculate(args,fp,cfg,patch):
    sub=repeated_config(cfg,2,patch.tile)
    init=period_data(fom.initial(cfg),sub.ny,2).astype(np.float32)
    inflow=fom.inflow(sub).astype(np.float32)
    op=run_fast.make_map(patch,args)
    times=np.linspace(0.,cfg.final_time,cfg.frames)
    compact = args.mode == MODES[0] and not args.check
    state = np.empty((cfg.frames, sub.nx, 5) if compact else (cfg.frames, sub.ny, sub.nx, 5),
                     dtype=np.float32)
    segments = np.empty((cfg.frames, 1+sub.nx//2), dtype=np.int32)
    tiles = np.empty(cfg.frames*sub.ny*sub.nx*5 if compact else 1, dtype=np.float32)
    budgets=np.empty((cfg.frames,5))
    steps=np.empty(24000)
    history=np.empty((cfg.frames,4))
    rec=Report()
    matrices=fit.matrices(args.m)
    rule=Rule(args.m,args.stride,args.pad,MODES.index(args.mode),int(args.check),
              args.cutoff,args.tracer,*(a.ctypes.data for a in matrices),args.weak,args.buffer,args.strong,args.front,args.gradient,args.hold,getattr(args,"delay",0),getattr(args,"enrich",.22),getattr(args,"onset",0))
    start=perf_counter()
    code=fp(sub.nx,sub.dx,sub.dy,sub.gamma,sub.cfl,init,inflow,len(times),times,
        ct.byref(op),ct.byref(rule),state,budgets,steps,len(steps),ct.byref(rec),history,
        segments.ctypes.data_as(ct.POINTER(ct.c_int)),tiles)
    staged=perf_counter()
    if not code and compact:
        assert (cfg.nx,cfg.ny,sub.ny)==(768,192,96)
        packed=state
        state=np.empty((cfg.frames,cfg.ny,cfg.nx,5),dtype=np.float32)
        fp.emit(state,packed,segments.ctypes.data_as(ct.POINTER(ct.c_int)),tiles,cfg.frames)
    elif not code:
        state=np.tile(state,(1,2,1,1))
    elapsed=perf_counter()-start
    fp.core=staged-start
    fp.restore=elapsed-fp.core
    return code,state,times,budgets*2,steps[:int(rec.steps)],history,rec,elapsed
