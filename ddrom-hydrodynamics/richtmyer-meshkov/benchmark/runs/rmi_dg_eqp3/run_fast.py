"""Evaluate the mixed-precision RMI sweep with the existing scoring protocol."""
import argparse
import ctypes as ct
from functools import cache
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np

from donors import digest
import fom
import run_case as old
from run_new import period_data, repeated_config


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/"solver_float.c"


class FastReceipt(ct.Structure):
    _fields_ = old.Receipt._fields_ + [(k,ct.c_double) for k in
        ("skipped_tiles","linear_tiles","visited_tiles","rhs_seconds","decode_seconds","gas_seconds")]


class TileMap(ct.Structure):
    _fields_ = [
        ("test",ct.c_float*320), ("lift",ct.c_float*320), ("input",ct.c_float*320),
        ("output",ct.c_float*16), ("bias",ct.c_float*4), ("centered_bias",ct.c_float*4),
        ("tangent",ct.c_float*80), ("tangent_lift",ct.c_float*4),
        ("quiet",ct.c_float), ("linear",ct.c_float), ("tracer_slack",ct.c_float),
        ("nh",ct.c_int), ("compensate",ct.c_int),
    ]


@cache
def native():
    scratch = TemporaryDirectory(prefix="rmi-float-")
    libpath = Path(scratch.name)/"float.so"
    subprocess.run(["cc","-O3","-ffp-contract=fast","-std=c11","-fPIC",
                    "-dynamiclib" if sys.platform=="darwin" else "-shared",
                    str(SOURCE),"-o",str(libpath),"-lm"],check=True)
    lib=ct.CDLL(str(libpath))
    f=lib.rmi_float_solve
    f.argtypes=[ct.c_int,ct.c_int,*([ct.c_double]*4),old.F32,old.F32,ct.c_int,old.F64,
                ct.POINTER(TileMap),ct.c_int,ct.c_float,old.F32,old.F64,old.F64,ct.c_int,
                ct.POINTER(FastReceipt)]
    f.restype=ct.c_int
    return scratch,f


def make_map(model,args):
    test,lift,inputs,outputs,bias=old.operators(model)
    if model.tile!=4 or len(test)!=4 or len(inputs) not in (0,4):
        raise ValueError("This specialist solver expects the frozen 4×4 rank-68 checkpoints")
    holder=TileMap()
    for key,val in (("test",test),("lift",lift),("input",inputs),("output",outputs),
                    ("bias",bias[:4]),("centered_bias",bias[4:])):
        field=getattr(holder,key)
        field[:val.size]=np.asarray(val,dtype=np.float32).ravel()
    if len(inputs):
        b=bias[:4]
        derivative=.5*(1+(1-b*b)/(1+b*b)**2)
        tangent=outputs.T@(derivative[:,None]*inputs)
        u,s,v=np.linalg.svd(tangent,full_matrices=False)
        holder.tangent[:]=v[0].astype(np.float32)
        holder.tangent_lift[:]=(u[:,0]*s[0]).astype(np.float32)
    holder.nh=len(inputs)
    holder.quiet=args.quiet
    holder.linear=args.linear
    holder.tracer_slack=args.tracer_slack
    holder.compensate=int(args.compensate)
    return holder


def main():
    global SOURCE
    cli=argparse.ArgumentParser(add_help=False)
    cli.add_argument("--flux-variant",choices=("fp32-hllc","fp32-acoustic"),default="fp32-hllc")
    cli.add_argument("--quiet",type=float,default=0.)
    cli.add_argument("--linear",type=float,default=0.)
    cli.add_argument("--tracer-slack",type=float,default=1e-6)
    cli.add_argument("--compensate",action="store_true")
    cli.add_argument("--kernel",default="solver_float.c")
    cli.add_argument("--secondary-reference",type=Path)
    args,remaining=cli.parse_known_args()
    if min(args.quiet,args.linear,args.tracer_slack)<0:
        cli.error("Closure thresholds and tracer slack must be nonnegative")
    SOURCE=ROOT/args.kernel
    original_write,original_score=old.write,old.assessment.score
    telemetry={}

    def solve(cfg,q0,model,wx,wy,mode,tolerance):
        if args.flux_variant=="fp32-acoustic" and (np.any(wx) or np.any(wy)):
            raise ValueError("Acoustic mode uses binary guarded sampling")
        sub=repeated_config(cfg,2,model.tile)
        init=period_data(q0,sub.ny,2).astype(np.float32)
        inflow=fom.inflow(sub).astype(np.float32)
        op=make_map(model,args)
        ts=np.linspace(0.,cfg.final_time,cfg.frames)
        state=np.empty((cfg.frames,sub.ny,sub.nx,5),dtype=np.float32)
        budgets=np.empty((cfg.frames,5))
        steps=np.empty(int(np.ceil(cfg.final_time*cfg.nx*40)))
        stats=FastReceipt()
        f=native()[1]
        measured=perf_counter()
        code=f(sub.nx,sub.ny,sub.dx,sub.dy,sub.gamma,sub.cfl,init,inflow,len(ts),ts,
               ct.byref(op),int(args.flux_variant=="fp32-acoustic"),tolerance,
               state,budgets,steps,len(steps),ct.byref(stats))
        if code:
            raise FloatingPointError(f"Mixed-precision failure {code}, step {int(stats.steps)}")
        state=np.tile(state,(1,2,1,1))
        elapsed=perf_counter()-measured
        budgets*=2
        stats.peak_conservation*=2
        telemetry.update({key:float(getattr(stats,key)) for key in
                          ("skipped_tiles","linear_tiles","visited_tiles","rhs_seconds","decode_seconds","gas_seconds")})
        telemetry["computed_ny"]=sub.ny
        return state,ts,budgets,steps[:int(stats.steps)],stats,elapsed

    def write(path,value):
        if path.name in ("protocol.json","summary.json"):
            value.update({"translated_periods":2,"flux_variant":args.flux_variant,
                          "closure_quiet":args.quiet,"closure_linear":args.linear,
                          "tracer_repair_slack":args.tracer_slack,
                          "compensated_state":args.compensate,"backend":"SIMD float32",**telemetry})
            for dependency in (Path(__file__),ROOT/"flux_v1.h"):
                value["compiled_sources"][dependency.name]=digest(dependency)
        original_write(path,value)

    def both_scores(candidate,reference):
        result=original_score(candidate,reference)
        if args.secondary_reference is not None:
            original_write(candidate/"same-cfl-score.json",original_score(candidate,args.secondary_reference))
        return result

    sys.argv=[sys.argv[0],*remaining]
    with (patch.object(old,"SOURCE",SOURCE),patch.object(old,"solve",solve),
          patch.object(old,"write",write),patch.object(old.assessment,"score",both_scores)):
        old.main()


if __name__=="__main__":
    main()
