"""Run the predeclared single-thread campaign without reading historical states."""
from plan import *
import platform
import traceback
from types import SimpleNamespace
from functools import lru_cache
from dataclasses import replace,asdict
import importlib.util
from statistics import median
from unittest.mock import patch as override
from rank_check import patch
from threadpoolctl import threadpool_info
import time

RESULTS=P/'measurements'
REFERENCE=RESULTS/'fine'
def digest(x):return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()
def progress(key,status):
    print(datetime.datetime.now().isoformat(timespec='seconds'),key,status,flush=True)
def store_steps(path,steps,budget,history=None):
    values=dict(time_steps=steps,conservation_residual=budget)
    if history is not None:values['history']=history
    np.savez_compressed(path/'stage_evidence.npz',**values)
    return sha(path/'stage_evidence.npz')
@lru_cache(None)
def driver(directory):
    src=ROOT/directory
    saved={k:sys.modules.pop(k,None) for k in ('fit','learn','train')}
    sys.path.insert(0,str(src))
    try:
        spec=importlib.util.spec_from_file_location('heldout_'+directory.replace('/','_'),src/'run_sampled.py')
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert Path(mod.fit.__file__).resolve()==(src/'fit.py').resolve()
        return mod
    finally:
        sys.path.pop(0)
        for k,v in saved.items():
            sys.modules.pop(k,None)
            if v is not None:sys.modules[k]=v
@lru_cache(None)
def build(directory,source):
    mod=driver(directory)
    return mod.compile_native(ROOT/source)
def direct_score(folder,summary,values,ts,ref):
    def local(path):
        if path==REFERENCE:return ref
        if path==folder:return summary,ts,values
        raise ValueError(path)
    with override(score,'load_trajectory',local):
        return score.score(folder,REFERENCE)
def archive(folder,summary,q,ts):
    np.savez(folder/'trajectory.npz',times=ts,states=q)
    summary['trajectory_sha256']=sha(folder/'trajectory.npz')
def valid(a):
    return (a['min_density']>0 and a['min_pressure']>0
            and a['min_heavy_fraction']>=-1.e-6 and a['max_heavy_fraction']<=1.+1.e-6)
def state_stats(q,gamma):
    lo=[np.inf,np.inf,np.inf];hi=-np.inf
    for state in q:
        rho=state[...,0]
        pressure=(gamma-1)*(state[...,3]-.5*(state[...,1]**2+state[...,2]**2)/rho)
        y=state[...,4]/rho
        lo=np.minimum(lo,[rho.min(),pressure.min(),y.min()])
        hi=np.maximum(hi,y.max())
    return dict(zip(('min_density','min_pressure','min_heavy_fraction','max_heavy_fraction'),map(float,(*lo,hi))))
def fresh(folder):
    if not folder.exists():
        folder.mkdir(parents=True)
    elif any(folder.iterdir()):
        raise FileExistsError(folder)
def dg(key,cfg,spec,ref=None):
    folder=RESULTS/key
    if (folder/'summary.json').exists():
        return diagnostics.load_trajectory(folder) if ref is None else None
    fresh(folder)
    logs=[]
    for i in range(spec['repeats']):
        summary,q,ts,budget,steps=fine_fp32.solve(cfg,REFERENCE)
        record=dict(seconds=summary['wall_seconds'],state=summary['states_float32_sha256'],
                    budget=digest(budget),steps=digest(steps))
        assert q.shape==(105,cfg.ny,cfg.nx,5) and np.isclose(steps.sum(),cfg.final_time)
        assert ts[-1]==5.2 and valid(summary) and summary['blas_threads']==1
        assert summary['computed_ny']==cfg.ny//2 and summary['translated_periods']==2
        assert all(record[k]==logs[0][k] for k in ('state','budget','steps')) if i else True
        logs.append(record)
        dump(folder/f'timing-{i+1}.json',record)
        if i+1<spec['repeats']:del q
    runtime=[r['seconds'] for r in logs]
    summary.update(family='fine-dg' if ref is None else 'coarse',timing_samples_seconds=runtime,
                   wall_seconds=median(runtime),integrator='SSPRK2',flux_variant='fp32-hllc',
                   stage_evidence_sha256=store_steps(folder,steps,budget),saved_frames=len(ts),eligible=True,
                   frozen_sha256=sha(P/'frozen.json'))
    archive(folder,summary,q,ts)
    if ref is not None:dump(folder/'score.json',direct_score(folder,summary,q,ts,ref))
    dump(folder/'summary.json',summary)
    progress(key,'complete')
    if ref is None:return summary,ts,q
def execute(entry,fp,cfg,check):
    m=driver(entry['driver'])
    args=SimpleNamespace(**entry['settings'],family=entry['family'],tag=entry['id'],check=check)
    model=patch(entry['family'],entry['rank'])
    code,q,ts,budget,steps,h,stats,wall=m.calculate(args,fp,cfg,model)
    rec={k:float(getattr(stats,k)) for k,_ in m.Report._fields_}
    if code:raise FloatingPointError(f"native status {code} after {len(steps)} steps")
    assert q.dtype==np.float32 and q.shape==(105,192,768,5) and np.isclose(steps.sum(),cfg.final_time)
    assert np.array_equal(ts,np.linspace(0.,5.2,105))
    assert np.all(steps>0)
    result=dict(seconds=wall,states_float32_sha256=digest(q),steps_sha256=digest(steps),history_sha256=digest(h),
                budget_sha256=digest(budget),step_count=len(steps),maximum_conservation_residual=float(np.max(abs(budget))),
                check=check,receipt=rec)
    if hasattr(args,'samples'):result['shear_sha256']=digest(args.samples)
    return result,q,ts,budget,steps,h
def reduced_case(entry,cfg,spec,ref):
    key=entry['id'];folder=RESULTS/key
    if (folder/'summary.json').exists() or (folder/'failure.json').exists():return
    fresh(folder)
    directory=entry['driver'];scratch,fp,compile_args=build(directory,entry['source'])
    hashes=['states_float32_sha256','steps_sha256','history_sha256','budget_sha256','step_count','shear_sha256']
    logs=[];issues=[]
    for j in range(spec['repeats']+1):
        check=j==spec['repeats']
        receipt,q,ts,budget,steps,h=execute(entry,fp,cfg,check)
        if logs and any(receipt.get(k)!=logs[0].get(k) for k in hashes):
            issues.append('replay divergence at '+str(j+1))
        if receipt['receipt'].get('retries',0)>0:issues.append('rejected steps')
        if receipt['receipt']['cfl_maxerr']>0:issues.append('positive wave excess')
        if check:
            diag=receipt
            dump(folder/'diagnostic.json',diag)
        else:
            logs.append(receipt)
            dump(folder/f'timing-{j+1}.json',receipt)
        if j==0:
            stats=state_stats(q,cfg.gamma)
            if not valid(stats):issues.append('field extrema')
            if not np.isfinite(q).all():issues.append('nonfinite state')
            s=store_steps(folder,steps,budget,h)
        if j==spec['repeats']-1:
            # Preserve the timed physical field for scoring, even if diagnostic fails.
            production=q
        del q
    rec=logs[0]['receipt']
    active=rec.get('active_stage_maps',rec.get('active',rec['visited_tiles']-rec['skipped_tiles']))
    if active<=0:issues.append('no active tile maps')
    runtime=[r['seconds'] for r in logs]
    summary=dict(family=entry['family'],config=asdict(cfg),settings=entry['settings'],compiled_kernel=entry['source'],
                command=compile_args,model_sha256=spec['models'][entry['family']]['model_sha256'],method=key,
                frozen_sha256=sha(P/'frozen.json'),patch_cells=4,global_tiles=9216,computed_tiles=4608,
                learned_rank=entry['rank'],analytic_rank=3,coordinates_per_tile=entry['rank']+8,
                timing_samples_seconds=runtime,wall_seconds=median(runtime),platform=platform.platform(),
                reference_summary_sha256=sha(REFERENCE/'summary.json'),blas_threads=1,translated_periods=2,
                computed_ny=96,integrator="SSPRK2",flux_variant="fp32-hllc",saved_frames=105,receipt=rec,
                stage_evidence_sha256=s,maximum_conservation_residual=logs[0]['maximum_conservation_residual'],
                eligible=not issues,exclusions=sorted(set(issues)),**stats,**{k:logs[0][k] for k in hashes if k in logs[0]})
    if entry['rank']==68 and (Path(entry['source']).name in ('t96.c','aligned24-52-94-25-05-19.c') or any('-qde5-' in n for n in entry['original'])):
        archive(folder,summary,production,ts)
    dump(folder/'score.json',direct_score(folder,summary,production,ts,ref))
    fold=fold_check.persistent_report(production,cfg,ts,REFERENCE)
    dump(folder/'persistent-fold.json',fold)
    dump(folder/'summary.json',summary)
    progress(key,'complete' if not issues else 'excluded')
def main():
    spec=verify()
    cfg=fom.Config(**spec['config'])
    assert all(a['num_threads']==1 for a in threadpool_info())
    if not (P/'environment.json').exists():
        dump(P/'environment.json',dict(platform=platform.platform(),python=sys.version,numpy=np.__version__,
             threads=threadpool_info(),argv=sys.argv,frozen_sha256=sha(P/'frozen.json')))
    if '--compile' in sys.argv:
        for s in spec['methods']:
            build(s['driver'],s['source'])
        progress('compiled',build.cache_info())
        return
    progress('start',sha(P/'frozen.json'))
    ref=dg('fine',cfg,spec)
    frozen_masks=fold_check.reference_masks(REFERENCE,ref[0],ref[1])
    def masks(path,meta,times):
        assert path==REFERENCE and np.array_equal(times,ref[1])
        return frozen_masks
    with override(fold_check,'reference_masks',masks):
        if not (REFERENCE/'persistent-fold.json').exists():
            dump(REFERENCE/'persistent-fold.json',fold_check.persistent_report(ref[2],cfg,ref[1],REFERENCE))
        for nx in spec['coarse_meshes']:dg(f'dg-{nx}x{nx//4}',replace(cfg,nx=nx,ny=nx//4),spec,ref)
        for entry in spec['methods']:
            try:
                reduced_case(entry,cfg,spec,ref)
            except FloatingPointError as e:
                dump(RESULTS/entry['id']/'failure.json',dict(entry=entry,error=str(e)))
                progress(entry['id'],'native failure')
    verify()
    progress('campaign','finished')
if __name__=='__main__':main()
