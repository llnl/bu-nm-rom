"""Advance a single RMI transverse POD and sampled face candidate."""
import argparse
import ctypes as ct
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter
from tempfile import TemporaryDirectory

import numpy as np
import fom
import fit,learn
import run_fast
import run_case
from donors import digest,write
from reduced import PatchModel
from run_new import period_data,repeated_config
from fold_check import persistent_report

ROOT=Path(__file__).resolve().parent
E3=ROOT.parents[1]/"rmi_dg_eqp3"
REF=E3/"fine-fp32"
FINE=ROOT.parents[1]/"rmi_dg_fine_20261225"
MODES=["sampled-pod","full-support-pod","dense-parent"]
class Rule(ct.Structure):
    _fields_=[(k,ct.c_int) for k in ("m","stride","pad","mode","check")]+[
             (k,ct.c_float) for k in ("cutoff","tracer","floor")]+[
             (k,ct.c_void_p) for k in ("decode","test","D","sensor")]+[
             (k,ct.c_float) for k in ("velocity_weight","contact_floor","tail_floor")]+[
             (k,ct.c_int) for k in ("tail_start","tail_pad","tracer_mode","condense_budget",
                                    "harmonic_everywhere","outer_width")]+[("fine_floor",ct.c_float),("table",ct.c_void_p),("samples",ct.c_void_p)]
class Report(ct.Structure):
    _fields_=run_fast.FastReceipt._fields_+[(k,ct.c_double) for k in (
       "low","visits","cfl_full","cfl_maxerr","reassign","n_seams",
       "t_space","t_transfer","t_cfl","t_save","mean","rich","limited","active","sampled_seam",
       "audit_states","rho_min","p_min","y_min","y_max","split_cells","trial_count","budget_difference")]
def compile_native(source):
    scratch=TemporaryDirectory(prefix="rmi-sample-")
    out=Path(scratch.name)/"sampled.so"
    cmd=["cc","-O3","-ffp-contract=fast","-std=c11","-fPIC",
         "-dynamiclib" if sys.platform=="darwin" else "-shared",str(source),"-o",str(out),"-lm"]
    subprocess.run(cmd,check=True)
    lib=ct.CDLL(str(out))
    fp=lib.solve_sampled
    f32,f64=run_case.F32,run_case.F64
    fp.argtypes=[ct.c_int,*[ct.c_double]*4,f32,f32,ct.c_int,f64,ct.POINTER(run_fast.TileMap),
                 ct.POINTER(Rule),f32,f64,f64,ct.c_int,ct.POINTER(Report),f64]
    fp.restype=ct.c_int
    fp.lift=lib.lift_outputs
    fp.lift.argtypes=[f32,f32,f32,ct.c_int]
    fp.lift.restype=None
    return scratch,fp,cmd
def score(q,cfg,times,summary,output):
    from unittest.mock import patch
    import score as assessment
    load=assessment.load_trajectory
    def own(p):
        if p==output: return summary,times,q
        return load(p)
    with patch.object(assessment,"load_trajectory",own):
        verdict=assessment.score(output,REF)
    write(output/"score.json",verdict)
    folds=persistent_report(q,cfg,times,REF)
    write(output/"persistent-fold.json",folds)
    print("Direct",verdict["error_percent"],"masks",folds["persistent_masks_identical"],
          "branches",folds["terminal_branch_cells_identical"])
def setup(family):
    model=FINE/"models"/("t04-r068" if family=="pod" else "t04-r068-ae4-continued")
    info=json.loads((model/"model.json").read_text())
    assert digest(model/"model.npz")==info["model_sha256"]
    assert family=="pod" or info["optimizer"]["converged"]
    cfg=fom.Config(**json.loads((REF/"summary.json").read_text())["config"])
    return cfg,model,info,PatchModel.from_checkpoint(model/"model.npz",family)

def calculate(args,fp,cfg,patch):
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
    if not code and sparse:
        # At each positive output the rank-one transverse decoder has
        # identical rows. Expand that repeated row and both periods in
        # the measured interval. Restore the nonuniform initial frame.
        initial=state[:sub.ny]
        rows=state[sub.ny-2:].reshape(cfg.frames,2,sub.nx,5)
        state=np.tile(rows,(1,sub.ny,1,1))
        state[0,:sub.ny]=initial
        state[0,sub.ny:]=initial
        fp.lift(state,param,samples,cfg.frames)
    elif not code: state=np.tile(state,(1,2,1,1))
    elapsed=perf_counter()-start
    args.samples=samples
    return code,state,times,budgets*2,steps[:int(rec.steps)],history,rec,elapsed

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("family",choices=("pod","autoencoder"))
    cli.add_argument("tag")
    cli.add_argument("--mode",choices=MODES,default=MODES[0])
    cli.add_argument("--rank",type=int,default=24)
    cli.add_argument("--m",type=int,default=3)
    cli.add_argument("--cutoff",type=float,default=.002)
    cli.add_argument("--tracer",type=float,default=.00001)
    cli.add_argument("--stride",type=int,default=24)
    cli.add_argument("--floor",type=float,default=-1.)
    cli.add_argument("--pad",type=int,default=2)
    cli.add_argument("--quiet",type=float,default=0.)
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--archive",action="store_true")
    cli.add_argument("--frames",type=int,default=105)
    cli.add_argument("--velocity-weight",type=float,default=0.)
    cli.add_argument("--contact-floor",type=float,default=1.)
    cli.add_argument("--tail-floor",type=float,default=.03)
    cli.add_argument("--tail-start",type=int,default=24000)
    cli.add_argument("--tail-pad",type=int,default=1)
    cli.add_argument("--tracer-mode",type=int,choices=(0,1,2),default=0)
    cli.add_argument("--condense-budget",action="store_true")
    cli.add_argument("--harmonic-everywhere",action="store_true")
    cli.add_argument("--outer-width",type=int,choices=(4,8,16,32,64,128),default=4)
    cli.add_argument("--fine-floor",type=float,default=20.)
    cli.add_argument("--kernel",default="banded.c")
    cli.set_defaults(compensate=False,linear=0.,tracer_slack=1e-6)
    args=cli.parse_args()
    if not 0<=args.velocity_weight<=1 or not 0<args.contact_floor<=1 or min(args.tail_start,args.tail_pad)<0:
        cli.error("Require a velocity weight in [0, 1], a contact factor in (0, 1], and nonnegative tail settings.")
    cfg,model,info,patch=setup(args.family)
    if args.frames!=105:
        cfg=replace(cfg,frames=args.frames,final_time=.05*(args.frames-1))
    source=ROOT/args.kernel
    scratch,fp,cmd=compile_native(source)
    out=ROOT/"online"/args.tag
    out.mkdir(parents=True)
    src=[source,ROOT/"fit.py",ROOT/"run_sampled.py",ROOT/"launch.sh",E3/"solver_bulk.c",
         E3/"flux_v1.h",Path(run_fast.__file__),Path(run_case.__file__),Path(fom.__file__)]
    src+=[ROOT/"shear.h",ROOT/"learn.py",ROOT/"train.py",ROOT/"model.npz"]
    for p in src[:4]+src[-4:-1]: shutil.copy2(p,out/p.name)
    protocol={"family":args.family,"settings":vars(args),"command":sys.argv,"compile":cmd,
        "config":asdict(cfg),"computed_ny":96,"translated_periods":2,"blas_threads":1,
        "integrator":"SSPRK2","platform":platform.platform(),"flux_variant":"fp32-hllc",
        "backend":"SIMD float32","compensated_state":False,
        "compiled_sources":{p.name:digest(p) for p in src},"reference":str(REF),
        "reference_summary_sha256":digest(REF/"summary.json"),"model_path":str(model),
        "model_sha256":info["model_sha256"],"donor_manifest_sha256":info["manifest_sha256"],
        "transverse_fit_sha256":digest(ROOT/"transverse.json"),
        "patch_cells":4,"learned_rank":68,"analytic_rank":3,"coordinates_per_tile":76,
        "autoencoder_converged":info["optimizer"]["converged"] if args.family=="autoencoder" else None,
        "output_lift":"dense" if args.check else "pair-packed positive-frame means after full first frame",
        "shear_basis":"moving rank-reduced transverse harmonics from eight native donor flows",
        "eqp_mode":args.mode,"transverse_samples":args.m if args.mode==MODES[0] else 96,
        "transverse_rank":args.m if args.mode!=MODES[2] else None}
    write(out/"protocol.json",protocol)
    protocol["settings"]=dict(vars(args))
    code,q,t,b,steps,h,stat,elapsed=calculate(args,fp,cfg,patch)
    summary={**protocol,"return_code":code,"wall_seconds":elapsed,"step_count":len(steps),
             "receipt":{k:getattr(stat,k) for k,_ in Report._fields_}}
    if code:
        write(out/"failure.json",summary)
        print("Failure",code,len(steps),sum(steps),elapsed,summary["receipt"]);return
    np.savez_compressed(out/"shear.npz",samples=args.samples)
    summary["shear_sha256"]=digest(out/"shear.npz")
    np.savez_compressed(out/"stage_evidence.npz",time_steps=steps,conservation_residual=b,history=h)
    summary.update({"states_float32_sha256":hashlib.sha256(np.ascontiguousarray(q)).hexdigest(),
        "stage_evidence_sha256":digest(out/"stage_evidence.npz"),
        "time_step_min":stat.min_dt,"time_step_max":stat.max_dt,"step_retries":int(stat.retries),
        "quadrature_fraction":stat.hllc/stat.total,"transverse_reduced_fraction":stat.low/stat.visits,
        "cfl_full_fraction":stat.cfl_full*2/max(1,stat.low),
        "maximum_conservation_residual":float(abs(b).max()),"saved_frames":len(t),
        "min_density":float(q[...,0].min()),"min_heavy_fraction":float((q[...,4]/q[...,0]).min()),
        "max_heavy_fraction":float((q[...,4]/q[...,0]).max())})
    summary["min_pressure"]=float(min((cfg.gamma-1.)*np.min(frame[...,3]-.5*(frame[...,1]**2+frame[...,2]**2)/frame[...,0]) for frame in q))
    print(args.tag,"time",elapsed,"seconds","steps",len(steps),"max conservation",summary["maximum_conservation_residual"],
          "quadrature",summary["quadrature_fraction"],"cfl",summary["cfl_full_fraction"],"receipt",summary["receipt"])
    if args.archive:
        np.savez_compressed(out/"trajectory.npz",times=t,states=q)
        summary["trajectory_sha256"]=digest(out/"trajectory.npz")
    write(out/"summary.json",summary)
    if args.frames==105: score(q,cfg,t,summary,out)
if __name__=="__main__": main()
