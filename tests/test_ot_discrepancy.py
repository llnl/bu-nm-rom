"""Independent checks of the stencil, limiter, data split and C++ predictor prior."""
import json
import struct
import subprocess

import numpy as np
import pytest
from scipy.special import expit

from athena_ot import BUILD
from discrepancy_data import CLOSURE, TEST, TRAIN, VALID, fine, hydro_change, inputs, tiles
from export_online import export
from ot_hyper import Config
from ot_pod import SharedPOD
from run_online import invoke

EXE = BUILD/"vortex/ot_online"


def test_discrepancy_split_and_periodic_stencil():
    assert set(TRAIN) <= set(CLOSURE)
    assert set(CLOSURE).isdisjoint(VALID+TEST)
    assert set(TEST).isdisjoint(VALID)
    with pytest.raises(ValueError):
        fine(TEST[0])
    b = np.arange(6*512*512).reshape(6,512,512)
    x = inputs(b).reshape(1024,6,8,8)
    for t in (0,17,435,1023):
        j,i = divmod(t,32)
        pos = np.arange(-6,26,4)
        expected = b[:,(16*j+pos[:,None])%512,(16*i+pos[None,:])%512]
        np.testing.assert_array_equal(x[t],expected)


def test_local_limiter():
    b = np.zeros((6,512,512))
    b[0],b[3] = 1.,2.
    change = np.zeros((1024,4,16,16))
    change[7,0] = -2.
    change[8,1] = 8.
    change[0,3] = -10.
    d = hydro_change(b,change)
    np.testing.assert_allclose(d.mean((1,2)),0,atol=1.e-14)
    rho,mx,my,e = b[:4]+d
    assert rho.min()>.1 and np.min(e-.5*(mx*mx+my*my)/rho)>.2


@pytest.mark.skipif(not EXE.exists(),reason="Build with --vortex --online")
def test_closure_matches_numpy(tmp_path):
    rng = np.random.default_rng(717)
    folder = tmp_path/"p16_r20"
    folder.mkdir()
    basis = np.linalg.qr(rng.normal(size=(1280,20)))[0]
    SharedPOD((16,16),(1/512,1/512),"curl",basis,np.ones(20)).save(folder/"pod.npz")
    (folder/"training.json").write_text(json.dumps(dict(train=list(TRAIN))))
    np.savez(folder/"spatial.npz",modes=rng.normal(size=(1024*20,3)))
    pkg = tmp_path/"test.ot"
    export(pkg,Config(16,20,"linear",3,4),tmp_path)
    cl = tmp_path/"test.cl"
    mean,scale = rng.normal(size=384),rng.uniform(.5,2.,384)
    layers = [(rng.normal(scale=.1,size=(n,m)),rng.normal(scale=.01,size=n))
              for m,n in [(384,8),(8,8),(8,20)]]
    with cl.open("wb") as f:
        f.write(b"OTCL0001"+struct.pack("<5id",32,16,20,1,3,.75)+struct.pack("<i",33))
        mean.tofile(f)
        scale.tofile(f)
        for w,bias in layers:
            f.write(struct.pack("<i",len(bias)))
            w.tofile(f)
            bias.tofile(f)
    opt = (32,0,.30,.5)
    q, _ = invoke(pkg,24,1,64,opt,EXE)
    b = q.reshape(32,32,6,16,16).transpose(2,0,3,1,4).reshape(6,512,512)
    x = (inputs(b)-mean)/scale
    for j,(w,bias) in enumerate(layers):
        x = x@w.T+bias
        if j<2:
            x = x*expit(x)
    expected = b.copy()
    expected[:4] += hydro_change(b,.75*x@basis[:1024].T)
    actual,info = invoke(pkg,24,1,64,(*opt,cl),EXE)
    assert info["status"]=="ok" and info["local_fraction"]>0
    np.testing.assert_allclose(actual,tiles(expected,16),atol=1.e-12,rtol=1.e-12)
    for index,mesh in [(33,32),(24,36)]:
        result = subprocess.run([EXE,pkg,str(index),"1","64",tmp_path/"out",
                                 str(mesh),"0",".3",".5",cl],capture_output=True)
        assert result.returncode==1 and not (tmp_path/"out").exists()
