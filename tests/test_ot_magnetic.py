"""Regression tests for six-field discrepancy training, inference and scoring."""
import json
import subprocess

import numpy as np
import pytest

from athena_ot import BUILD
from discrepancy_data import TRAIN, tiles
from export_online import export
from magnetic_data import CLOSURE, FRESH, TEST, VALID, features, snapshots
from magnetic_models import Model, correct, project, squared
from ot_hyper import Config
from ot_pod import SharedPOD
from report_magnetic import frontier, paired, separated, physics_points
from run_online import invoke

EXE = BUILD/"vortex/ot_online"


@pytest.mark.parametrize("p", [8, 16, 32])
def test_periodic_features_and_split(p):
    b = np.arange(6*512*512).reshape(6,512,512)
    x = features(b,p,104,.75)
    count = 512//p
    assert x.shape == (count**2,386)
    offset = -p//2+p//8+np.arange(8)*(p//4)
    for i in [0,1,count-1,count,count**2-1]:
        y,j = divmod(i,count)
        expected = b[:,(p*y+offset[:,None])%512,(p*j+offset[None,:])%512]
        np.testing.assert_array_equal(x[i,:384],expected.ravel())
        np.testing.assert_allclose(x[i,384:],[np.log(104/128),.75])
    assert set(CLOSURE+VALID).isdisjoint(TEST+FRESH)
    for i in TEST+FRESH:
        with pytest.raises(ValueError,match="Training and validation"):
            next(snapshots([i],[100]))


def divergence(v):
    return np.roll(v[0],-1,1)-v[0]+np.roll(v[1],-1,0)-v[1]


@pytest.mark.parametrize("iterations", [-1,4,16])
def test_periodic_curl(iterations):
    v = np.random.default_rng(44).normal(size=(2,32,32))
    c = project(v,iterations)
    np.testing.assert_allclose(c.mean((1,2)),0.,atol=1.e-14)
    np.testing.assert_allclose(divergence(c),0.,atol=2.e-15)
    if iterations < 0:
        np.testing.assert_allclose(project(c,-1),c,atol=1.e-14)
        np.testing.assert_allclose(np.vdot(v-c,c),0.,atol=1.e-12)
    else:
        assert np.linalg.norm(c-project(v,-1)) < np.linalg.norm(v-project(v,-1))


def test_limiting_keeps_incoming_means_and_curl():
    b = np.zeros((6,32,32))
    b[0],b[3],b[4],b[5] = 1.,2.,.1,-.2
    d = np.zeros_like(b)
    d[4:] = project(np.random.default_rng(12).normal(size=(2,32,32)),-1)
    d[0,0,0],d[1,1,2],d[3,0,3] = -2.,8.,-16.
    q = correct(b,d,1.,1.)
    np.testing.assert_allclose(q.mean((1,2)),b.mean((1,2)),atol=1.e-14)
    np.testing.assert_allclose(divergence(q[4:]),0.,atol=1.e-15)
    assert q[0].min()>.1
    gas = q[3]-.5*((q[1]**2+q[2]**2)/q[0]+squared(q[4:]))
    np.testing.assert_allclose(gas.min(),.1*(2.-.5*(.1**2+.2**2)),atol=1.e-13)
    assert np.linalg.norm(q[4:]-b[4:])>0.


def test_plot_recomputes_front_after_excluding_nonintrusive_models():
    local = [dict(cpu=1,error=.1,mode=m) for m in ("prior","local","grid_local","best_local","learned")]
    local.append(dict(cpu=1,error=.1,mode="custom",study="adaptive",budget=0))
    retained = [dict(cpu=2,error=.2,mode="adaptive",study="adaptive",budget=32),
                dict(cpu=1,error=.3,mode="control"),dict(cpu=5,error=0.,mode="native")]
    assert frontier(physics_points(local+retained))==retained


def test_frontier_handles_ties_and_fails_closed():
    points = [dict(cpu=c,error=e) for c,e in [(1,3),(2,3),(2,2),(3,2),(2,2),(4,1)]]
    assert frontier(points)==[points[i] for i in (0,2,4,5)]
    assert separated(frontier(points),gap=1.5)==[points[0],points[-1]]
    with pytest.raises(ValueError,match="Incomplete pair"):
        paired([dict(case=24)]*2,TEST)
    assert paired([dict(case=i,status="failed") for i in TEST],TEST) is None


@pytest.mark.skipif(not EXE.exists(), reason="Build with --vortex --online")
def test_cpp_magnetic_models_and_shared_trajectory(tmp_path):
    rng = np.random.default_rng(11)
    folder = tmp_path/"p16_r20"
    folder.mkdir()
    basis = np.linalg.qr(rng.normal(size=(1280,20)))[0]
    SharedPOD((16,16),(1/512,1/512),"curl",basis,np.ones(20)).save(folder/"pod.npz")
    (folder/"training.json").write_text(json.dumps(dict(train=list(TRAIN))))
    np.savez(folder/"spatial.npz",modes=rng.normal(size=(1024*20,3)))
    pkg = tmp_path/"test.ot"
    export(pkg,Config(16,20,"linear",3,4),tmp_path)

    folder = tmp_path/"networks/p32"
    folder.mkdir(parents=True)
    basis = np.linalg.qr(rng.normal(size=(6*32**2,16)))[0]
    np.savez(folder/"common.npz",basis=basis,mean=rng.normal(size=386),
             scale=rng.uniform(.5,2.,386),scales=np.ones(16))
    meta = dict(train=CLOSURE,valid=VALID,design=(12,1,"silu",10,1,"tanh"))
    layers = dict(meta=json.dumps(meta))
    for prefix,n,h in [("p",386,12),("g8_",8,10)]:
        for j,shape in enumerate([(h,n),(8,h)]):
            layers[f"{prefix}w{j}"] = rng.normal(scale=.08,size=shape)
            layers[f"{prefix}b{j}"] = rng.normal(scale=.03,size=shape[0])
    np.savez(folder/"d0_s500.npz",**layers)
    opt = (32,0,.3,.5)
    q,_ = invoke(pkg,24,100,64,opt,EXE)
    b = q.reshape(32,32,6,16,16).transpose(2,0,3,1,4).reshape(6,512,512)
    trace = tmp_path/"history"
    subprocess.run([EXE,"--history","24","32",".3",trace],check=True)
    plan = tmp_path/"plan"
    lines = []
    expected = []
    for j,(family,it) in enumerate([("pod",4),("ae",-1)]):
        model = Model(dict(patch=32,rank=8,design=0,step=500,family=family),tmp_path)
        file = tmp_path/(family+".mag")
        model.save(file)
        raw = model.raw(b,32,1.)
        raw[4:] = project(raw[4:],it)
        expected.append(tiles(correct(b,raw,.75,1.),16))
        lines.append(f"{j} {pkg} {file} 0 64 .5 {it} .75 1")
        actual,info = invoke(pkg,24,100,64,(*opt,file,it,.75,1.),EXE)
        assert info["status"]=="ok"
        np.testing.assert_allclose(actual,expected[-1],atol=1.e-11,rtol=1.e-11)
        with pytest.raises(RuntimeError,match="magnetic training"):
            invoke(pkg,33,1,64,(*opt,file,it,.75,1.),EXE)
    plan.write_text("\n".join(lines)+"\n")
    command = [EXE,"--mag-batch","24","32",".3",trace,plan,tmp_path]
    subprocess.run(command,check=True)
    for j,target in enumerate(expected):
        state = np.fromfile(tmp_path/f"{j}.bin",dtype="<f8").reshape(target.shape)
        np.testing.assert_allclose(state,target,atol=1.e-11,rtol=1.e-11)
    command[4] = ".42"
    bad = subprocess.run(command,capture_output=True,text=True)
    assert bad.returncode!=0 and "CFL mismatch" in bad.stderr
