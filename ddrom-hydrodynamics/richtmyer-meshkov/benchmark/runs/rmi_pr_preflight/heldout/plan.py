"""Preregister the independent regime, frozen method inventory and analysis."""
from pathlib import Path
import hashlib,json,random,csv,datetime,sys,os
import numpy as np
import fom,run_fast,run_case,score,fold_check,fine_fp32,reduced,run_new,donors,diagnostics
P=Path(__file__).resolve().parent
ROOT=P.parents[2]
R=ROOT/'runs'
B=R/'rmi_dg_eqp3'
F=R/'rmi_dg_fine_20261225'
V=R/'rmi_ddonly_vort356'
H=R/'rmi_ddonly_full_gate'
GATE=Path.home()/'.codex/skills/bu-nm-rom-pr-preflight/scripts/check_pareto_gate.py'
MODELS={'pod':F/'models/t04-r068','autoencoder':F/'models/t04-r068-ae4-continued'}
SEED=2026122707
METRICS=['vorticity','velocity','density','concentration','mixing_layer_concentration','interface_amplitude']
MESHES=[96,128,192,256,384,512,576,640,704,736]
INTERVALS=dict(mach=[1.335,1.365],density_right=[2.45,2.55],amplitude=[.088,.092],shock_x=[.34,.36],interface_x=[1.09,1.11])
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def rel(p):return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
def dump(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x') as fp:json.dump(obj,fp,indent=2,allow_nan=False);fp.write('\n')
def literal(x):
    return '{'+','.join(float(i).hex()+'f' for i in np.asarray(x,np.float32).ravel())+'}'
def restricted(base,rank):
    # Preserve the original four null modes, remove additional POD directions,
    # and delete the corresponding AE inputs in Python. Original weights frozen.
    target=P/'generated'
    target.mkdir(exist_ok=True)
    a=np.load(MODELS['pod']/'model.npz')
    ae=np.load(MODELS['autoencoder']/'model.npz')
    np.testing.assert_allclose(a['basis'],ae['basis'],atol=1.e-13,rtol=0.)
    basis=a['basis'][3+rank:]
    scale=np.tile(a['scale'],16)
    assert len(basis)==68-rank
    texts=['static const float extra_test[]='+literal(basis/scale)+';',
           'static const float extra_lift[]='+literal(-basis*scale)+';']
    src=(B/'solver_bulk.c').read_text()
    src=src.replace('#include "flux_v1.h"','#include "../../../rmi_dg_eqp3/flux_v1.h"\n'+'\n'.join(texts))
    src=src.replace('                float coeff[4];',f'''                float extra[{68-rank}];
                for(int j=0;j<{68-rank};j++)extra[j]=dot80(extra_test+j*80,centered);
                float coeff[4];''')
    find='coeff[2]*map->lift[2][k]+coeff[3]*map->lift[3][k];'
    assert src.count(find)==1
    src=src.replace(find,find+f'\n                    for(int j=0;j<{68-rank};j++)v+=extra[j]*extra_lift[80*j+k];')
    header=target/f'decode{rank}.h'
    if not header.exists():header.write_text(src)
    assert header.read_text()==src
    import re
    code=re.sub(r'#include ".*solver_bulk.c"',f'#include "decode{rank}.h"',base.read_text())
    assert f'decode{rank}.h' in code
    if '#include "shear.h"' in code:code=code.replace('#include "shear.h"','#include "../../../rmi_ddonly_vort356/modal/shear.h"')
    dest=target/f'{base.stem}r{rank}.c'
    if not dest.exists():dest.write_text(code)
    assert dest.read_text()==code
    return dest
def proposal():
    rng=random.Random(SEED)
    cfg=read(B/'fine-fp32/summary.json')['config']
    cfg.update({k:rng.uniform(*bounds) for k,bounds in INTERVALS.items()})
    assert (cfg['nx'],cfg['ny'],cfg['final_time'],cfg['frames'],cfg['cfl'])==(768,192,5.2,105,.5)
    chart=V/'final/coverage.csv'
    coverage=list(csv.DictReader(chart.open()))
    witnesses={ROOT/row[k+'_witness'] for row in coverage for k in MODELS}
    # Add independently measured backup fast variants, preserving both families.
    prior=list(csv.DictReader((V/'final/measurements.csv').open()))
    candidates=witnesses|{ROOT/q['id'] for q in prior if q['method'] in MODELS and float(q['seconds'])<.025}
    # Include near-front controls for the three fastest meshes.
    for q in prior:
        if q['method'] in MODELS and any(t in q['id'] for t in ('contact12-c','/flux/online/w3-','/density_packed/online/g16246r2-','/full_gate/flux/online/xa-')):
            candidates.add(ROOT/q['id'])
    sources={GATE,chart,V/'final/measurements.csv',V/'final/verified.json',B/'fine-fp32/summary.json',B/'fine_fp32.c',
             B/'solver_bulk.c',B/'flux_v1.h',F/'donors/manifest.json',F/'models/final-training-audit.json'}
    sources.update(Path(m.__file__).resolve() for m in (fom,run_fast,run_case,score,fold_check,fine_fp32,reduced,run_new,donors,diagnostics,fold_check.audit))
    models={}
    for family,d in MODELS.items():
        sources.update([d/'model.npz',d/'model.json'])
        meta=read(d/'model.json'); assert meta['model_sha256']==sha(d/'model.npz')
        if family=='autoencoder':assert meta['optimizer']['converged']
        models[family]=dict(path=rel(d),model_sha256=meta['model_sha256'],training=rel(d/'model.json'))
    specs={}
    for case in sorted(candidates):
        a=read(case/'summary.json')
        d=case.parents[1]
        cn=a['settings']['kernel']
        for f in ['fit.py','run_sampled.py',cn]:
            assert sha(d/f)==a['compiled_sources'][f],(case,f)
        for f in ['fit.py','run_sampled.py','transverse.json',cn,'shear.h','lift.h','learn.py','train.py','model.npz','transport.json']:
            if (d/f).is_file():sources.add(d/f)
        sources.add(case/'summary.json')
        assert a['model_sha256']==models[a['family']]['model_sha256']
        args={k:v for k,v in a['settings'].items() if k not in ('family','tag','check')}
        key=rel(d)+' '+json.dumps(args,sort_keys=True)
        record=specs.setdefault(key,dict(driver=rel(d),source=rel(d/cn),settings=args,original=[],witnesses=[]))
        record['original'].append(rel(case))
        if case in witnesses:record['witnesses'].append(rel(case))
    configs=[]
    for i,q in enumerate(specs.values()):
        extended=(q['settings']['kernel']=='t96.c' or any('-qde5-' in w for w in q['original']))
        for rank in ([60,64,68] if extended else [68]):
            src=ROOT/q['source'] if rank==68 else restricted(ROOT/q['source'],rank)
            sources.add(src)
            for family in MODELS:
                configs.append(dict(q,id=f"c{i:02d}-r{rank}-{family}",family=family,rank=rank,source=rel(src),patch_cells=4,global_tiles=9216))
    sources.update((P/'generated').glob('*.h'))
    sources.update(P/f for f in ['campaign.py','plan.py','launch.sh','rank_check.py','compile_only.py','rank_check.json'])
    return dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=SEED,
                draw='Python random.Random uniform over each ordered interval, first draw only',intervals=INTERVALS,config=cfg,
                development_chart=rel(chart),development_config=read(B/'fine-fp32/summary.json')['config'],
                historical_witness_count=len(witnesses),archived_dd_points=len(prior)-10,
                coarse_meshes=MESHES,reference='independently timed fine DG median',repeats=3,
                metrics=METRICS,models=models,methods=configs,
                eligibility='all three timings and matched diagnostic state, evidence and CFL, positive density and pressure, tracer within 1e-6, no retries or failed integration, at least one active map. Compare median times strictly, retain all measured points. No re-selection after freeze.',
                source_sha256={rel(p):sha(p) for p in sorted(sources)})
def verify():
    m=P/'frozen.json'
    assert sha(m)==(P/'frozen.sha256').read_text().split()[0]
    spec=read(m)
    for source,expected in spec['source_sha256'].items():assert sha(ROOT/source)==expected,source
    return spec
if __name__=='__main__':
    plan=proposal()
    print(plan['config'],len(plan['methods']),len(plan['source_sha256']))
    if '--freeze' in sys.argv:
        dump(P/'frozen.json',plan)
        with (P/'frozen.sha256').open('x') as f:f.write(sha(P/'frozen.json')+'  frozen.json\n')
        verify();print('Frozen',sha(P/'frozen.json'),flush=True)
