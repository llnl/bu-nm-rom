"""Independent checks for the native multi-block, two-stage transfer solver."""
import json
import re
import numpy as np
import pytest

from ddom_ot import OTDDFOMModel
from ot_graph import Graph
from transfer_cases import BINS, deck, initial, read, run
from transfer_model import blocks, center, export, modes, project


def example(ae):
    rng = np.random.default_rng(891)
    x = np.concatenate([center(blocks(initial(1,i,40)[:4],4)) for i in (0, 120)])
    x += center(rng.normal(scale=.0001, size=(len(x),4,16)))
    basis = modes(x, 24 if ae else 12)
    graph = None
    if ae:
        layers = [(rng.normal(0,.02,(b,a)),rng.normal(0,.005,b)) for a,b in ((12,16),(16,12))]
        graph = Graph(np.ones(12), layers, dict(activation="silu"))
    return basis, graph


@pytest.mark.parametrize("ae", [False, True])
def test_patch_moments_and_test_equations(ae):
    v, graph = example(ae)
    a = initial(1, 60, 40)
    u, count = project(a, 4, v, 12, graph)
    assert count == 100
    delta = blocks(u[:4]-a[:4], 4)
    assert np.linalg.norm(delta)>1.e-5
    np.testing.assert_allclose(delta.mean(2), 0, atol=2.e-15)
    np.testing.assert_allclose(delta.reshape(count,-1) @ v[:,:12],0,atol=3.e-15)
    np.testing.assert_array_equal(u[4:], a[4:])
    enriched, count = project(a, 4, v, 12, graph, tolerance=0.)
    np.testing.assert_array_equal(enriched, a)
    assert count == 0


def test_mesh_constraints():
    for block, threads in [(7,2),(40,2),(8,0)]:
        with pytest.raises(ValueError):
            deck(1, 40, block, threads, 2, 1)


@pytest.mark.skipif(not (BINS/"sampled").is_file() or not (BINS.parent/"vortex/libot.so").is_file(),
                    reason="Build --sampled and the MHD bridge")
@pytest.mark.parametrize("ae",[False,True])
@pytest.mark.parametrize("sampling",[(8,8,0),(0,8,0),(2,8,3),(3,12,0)])
def test_staggered_sampler_against_flux_history(tmp_path,ae,sampling):
    # Cross nonaligned MeshBlock boundaries and compare to an independent
    # global-grid assembly. Here every fresh donor flux is computed first,
    # then selected rows are merged with the previous full PLM flux.
    from athena_ot import HALO
    rows,period,reset=sampling
    v,g=example(ae)
    if ae:
        g=Graph(g.scale,g.layers,dict(activation="tanh"))
    model=tmp_path/"sample.ot"
    export(model,4,v,12,g)
    out=run(3,0,40,40,3,frames=3,stride=2,model=model,root=tmp_path,sampling=sampling)
    stats=json.loads((out/"stats.json").read_text())
    dt=np.array(re.findall(r"^cycle=\d+ time=\S+ dt=(\S+)",(out/"run.log").read_text(),re.M)[:-1],float)
    m=OTDDFOMModel(120,120,1,1,lx=3,ly=3,vortex=True)
    q=initial(3,0,40)
    counts=np.zeros(2,dtype=int)
    for step,h in enumerate(dt):
        stage=q
        full=step==0 or (reset and step%reset==0)
        edge=((np.arange(120)-(step-1)*rows)%period<rows) | bool(full)
        xface=edge|np.roll(edge,-1)
        for y in range(0,120,40):
            nx=xface[np.arange(y-1,y+41)%120].sum()
            ny=edge[np.arange(y,y+41)%120].sum()
            counts+=3*np.array([nx*41+ny*42,ny*41])
        for order,beta in ((1,.5),(2,1.)):
            a=m._window(m.from_fom_state(stage),0,HALO,HALO+1)
            flux=m._block.evaluate(a,h,order)
            if order==1 and step:
                flux[:4,~xface]=last[:4,~xface]
                flux[4:,~edge]=last[4:,~edge]
            if order==2:
                last=flux.copy()
            rhs=m.to_fom_state(m._divergence(flux[None]))
            stage,_=project(q+h*beta*rhs,4,v,12,g)
        q=stage
    np.testing.assert_array_equal(counts,[stats["predictor_faces"],stats["predictor_edges"]])
    np.testing.assert_allclose(read(out,3,40,2),q,atol=2.e-12,rtol=0)
    if rows==period:
        assert stats["saved_faces"]==stats["saved_edges"]==0.
    else:
        assert 0<stats["saved_faces"]<=stats["saved_edges"]<.5


def test_invalid_sampling(tmp_path):
    for pattern in [(4,7,0),(-1,8,0),(9,8,0),(1,8,-1)]:
        with pytest.raises(ValueError,match="sampling"):
            run(3,0,40,40,2,model=tmp_path/"test.ot",root=tmp_path,sampling=pattern)


@pytest.mark.skipif(not (BINS/"history").is_file() or not (BINS.parent/"vortex/libot.so").is_file(),
                    reason="Build --history and the MHD bridge")
@pytest.mark.parametrize("ae",[False,True])
@pytest.mark.parametrize("reset",[0,3])
def test_temporal_sampling_nonuniform_steps(tmp_path,ae,reset):
    v,g=example(ae)
    model=tmp_path/"time.ot"
    export(model,4,v,12,g)
    out=run(3,0,40,40,3,frames=4,stride=3,model=model,root=tmp_path,
            sampling=(0,1,reset),history=True)
    dt=np.array(re.findall(r"^cycle=\d+ time=\S+ dt=(\S+)",
                (out/"run.log").read_text(),re.M)[:-1],float)
    assert dt.max()>2*dt.min()
    stats=json.loads((out/"stats.json").read_text())
    m=OTDDFOMModel(120,120,3,3,lx=3,ly=3,vortex=True)
    q=initial(3,0,40)
    skips=0
    for step,h in enumerate(dt):
        if step==0 or (reset and step%reset==0):
            a=q+.5*h*m.to_fom_state(m.rhs(m.from_fom_state(q),h,1))
            mid,_=project(a,4,v,12,g)
        else:
            mid=q+.5*(h/dt[step-1])*(q-old)
            skips+=1
        a=q+h*m.to_fom_state(m.rhs(m.from_fom_state(mid),h,2))
        old=q
        q,_=project(a,4,v,12,g)
    assert stats["reused_stages"]==skips*30**2
    assert stats["saved_faces"]==pytest.approx(.5*skips/len(dt))
    assert stats["saved_edges"]==stats["saved_faces"]
    np.testing.assert_allclose(read(out,3,40,3),q,atol=2.e-12,rtol=0)


@pytest.mark.skipif(not all(p.exists() for p in
                    (BINS/"native", BINS/"ddfem", BINS.parent/"vortex/libot.so")),
                    reason="Build the MHD bridge and both transfer executables")
@pytest.mark.parametrize("kind", ["native","pod","ae"])
def test_openmp_coupled_stages(kind,tmp_path):
    n,cells=3,40
    model=None
    if kind!="native":
        v,graph=example(kind=="ae")
        model=tmp_path/"test.ot"
        export(model,4,v,12,graph)
    out=run(n,0,cells,40,2,frames=2,stride=1,model=model,root=tmp_path)
    m=OTDDFOMModel(120,120,3,3,lx=3,ly=3,vortex=True)
    q=initial(n,0,cells)
    log=(out/"run.log").read_text()
    dt=np.array(re.findall(r"^cycle=\d+ time=\S+ dt=(\S+)",log,re.M)[:-1],float)
    assert abs(dt.sum()-.01)<1.e-14
    accepted=0
    for h in dt:
        stage=q
        for order,factor in ((1,.5),(2,1.)):
            rhs=m.to_fom_state(m.rhs(m.from_fom_state(stage),h,order))
            stage=q+h*factor*rhs
            if model:
                stage,count=project(stage,4,v,12,graph)
                accepted+=count
        q=stage
    if model:
        stats=json.loads((out/"stats.json").read_text())
        assert accepted>0
        assert stats["patch_stages"]-stats["enriched"]-stats["inadmissible"]==accepted
    native=read(out,n,cells,1)
    np.testing.assert_allclose(native,q,atol=1.e-12,rtol=0)
    np.testing.assert_allclose(m.div_b(m.from_fom_state(native)),0,atol=1.e-11)


@pytest.mark.skipif(not (BINS/"map.so").exists(),reason="Build transfer_map.cpp")
def test_common_grid_mapping():
    from ot_baselines import prolong
    from score_transfer import map_grid
    q=initial(3,0,40)
    np.testing.assert_allclose(map_grid(q,240),prolong(q,2),atol=2.e-12,rtol=0)
    a=map_grid(q,317)
    np.testing.assert_allclose(a.mean((1,2)),q.mean((1,2)),atol=1.e-13,rtol=0)
    bx,by=a[4:]
    np.testing.assert_allclose(np.roll(bx,-1,1)-bx+np.roll(by,-1,0)-by,0,atol=1.e-13)
    q[4,3,4]+=.1
    with pytest.raises(ValueError):
        map_grid(q,240)


def test_no_target_training_or_tuning():
    from transfer_data import TRAIN,VALIDATE,snapshot
    from run_transfer import plan
    assert set(n for n,i in TRAIN)=={1,3}
    assert set(TRAIN).isdisjoint(VALIDATE)
    assert all(n<6 for n,i in TRAIN+VALIDATE)
    with pytest.raises(ValueError):
        snapshot(6,0,5)
    rows=[dict(method=method,valid_fluctuation_error=err) for method in ("pod","ae")
          for err in (.2,.1)]
    assert [m for c,m in plan(rows) if c==128 and m]==rows[1::2]


def test_invalid_states_excluded_before_dominance():
    from score_transfer import classify,ATHENA,POD
    template=dict(family=ATHENA,final_density_min=.2,final_pressure_min=.1,max_div_b=1.e-12,
                  max_mean_drift=1.e-13,reduced_fraction=0.,wall=1.)
    rows=[dict(template,cells=512,cpu=100.,error=0.),
          dict(template,cells=64,cpu=2.,error=.1),
          dict(template,cells=64,cpu=1.,error=.05,family=POD,bad_states=1,reduced_fraction=.5),
          dict(template,cells=64,cpu=1.,error=.05,family=POD),
          dict(template,cells=64,cpu=3.,error=.11,family=POD,reduced_fraction=.5)]
    classify(rows)
    assert [r["frontier"] for r in rows]==[True,True,False,False,False]
    assert rows[-1]["family_frontier"] and rows[1]["speedup"]==50
    rows[1]["max_mean_drift"]=1.e-6
    classify(rows)
    assert not rows[1]["frontier"] and rows[1]["with_native_frontier"]
    assert rows[-1]["frontier"] and not rows[-1]["with_native_frontier"]
