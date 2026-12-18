"""Independent unit and native checks for endpoint residual weighting."""
import numpy as np
import pytest

from adaptive_data import (CLOSURE, HOLDOUT, PATCHES, VALID, assemble,
                           extract, origins, stencil)
from adaptive_model import PatchModel, choose, coefficients
from magnetic_data import TEST, FRESH, features
from athena_ot import BUILD
from ot_graph import Graph
from report_adaptive import combine
from run_adaptive import launch

EXE=BUILD/"vortex/ot_online"


@pytest.mark.parametrize("p",PATCHES)
def test_periodic_patch_partition(p):
    q=np.arange(6*512*512,dtype=float).reshape(6,512,512)
    xy=origins(p)
    assert len(xy)==((512+p-1)//p)**2
    np.testing.assert_array_equal(assemble(extract(q,xy,np.arange(p)),p),q)
    if 512%p==0:
        np.testing.assert_array_equal(stencil(q,xy,p,72,1.),features(q,p,72,1.))
    else:
        a=stencil(q,xy,p,72,1.)
        offsets=np.arange(8)*(p//4)+p//8-p//2
        sample=q[:,(xy[-1,0]+offsets[:,None])%512,(xy[-1,1]+offsets[None,:])%512]
        np.testing.assert_array_equal(a[-1,:384],sample.ravel())


def test_adaptive_selection_weights_and_splits():
    assert set(HOLDOUT).isdisjoint(TEST+FRESH+CLOSURE+VALID)
    v=np.random.default_rng(7).normal(size=(5,32,96))
    r=1.25*v[2]-.25*v[1]
    w=coefficients(v,r,1.e-10,False)
    np.testing.assert_allclose(w,[0,-.25,1.25,0,0],atol=1.e-8)
    np.testing.assert_allclose(coefficients(v,r,1.e-10,True),[0,0,1,0,0],atol=1.e-8)
    np.testing.assert_array_equal(coefficients(v,r*0,.02,True),np.zeros(5))
    z=np.array([[1.,0.],[3.,0.],[0.,2.],[0.,3.]])
    pool=np.array([2,3,0,1])
    np.testing.assert_array_equal(pool[choose(pool,z,2,1)],[3,1])
    np.testing.assert_array_equal(pool[choose(pool,z,2,0)],[2,3])
    with pytest.raises(ValueError,match="duplicated"):
        combine([dict(case=24)]*2,TEST)


@pytest.mark.skipif(not EXE.exists(),reason="Build with --vortex --online")
def test_exported_residual_weighting(tmp_path,monkeypatch):
    import adaptive_model
    import discrepancy_data
    import run_adaptive
    monkeypatch.setattr(adaptive_model,"ROOT",tmp_path)
    monkeypatch.setattr(run_adaptive,"EXE",EXE)
    monkeypatch.setattr(discrepancy_data,"EXE",EXE)
    rng=np.random.default_rng(722)
    model=PatchModel.__new__(PatchModel)
    model.p,model.index,model.act=24,0,"silu"
    model.xy=origins(24)
    model.pool=rng.permutation(len(model.xy))[:32]
    model.mean,model.scale=np.zeros(386),np.ones(386)
    model.rs,model.scales=np.ones(96)*.005,np.ones(48)
    model.full=np.linalg.qr(rng.normal(size=(6*24**2,96)))[0]
    def net(widths):
        return [(rng.normal(scale=.04,size=(b,a)),rng.normal(scale=.02,size=b))
                for a,b in zip(widths,widths[1:])]
    model.net=net([386,32,48])
    model.weights=net([530,128,128,48])
    model.graphs={8:Graph(np.ones(8),net([8,16,8]),dict(activation="tanh"))}
    folder=tmp_path/"p24"
    folder.mkdir()
    bank=[rng.normal(size=(5,32,96)),rng.normal(scale=.06,size=(5,len(model.xy),48)),
          rng.normal(scale=.035,size=(5,len(model.xy),48))]
    model.export(44,bank)
    for q,a in zip(model.read_bank(44),bank):
        np.testing.assert_array_equal(q,a)
    # Independent lifted state from the existing native trajectory generator.
    from discrepancy_data import generate,pairs
    generate(tmp_path,24,44,.42)
    b=pairs(tmp_path,24,44,.42)[-1]
    controls=[]
    for family in ["pod","ae"]:
        model.select(8,family)
        file=folder/f"{family}.mag"
        model.save(file)
        controls.append(dict(model=file,bank=folder/"m44_d0.bank",gh=.8,gb=1.,budget=12,
                        policy=1,ridge=.2,clip=1,blend=.5,gain=.75,local=.75,f=family))
    for cfg,q in launch(24,44,controls,"-",tmp_path):
        model.select(8,cfg["f"])
        z=model.response(b,44,bank,cfg)
        target=model.field(b,z,.8,1.)
        np.testing.assert_allclose(q,target,atol=1.e-11,rtol=1.e-11)
        assert cfg["dz2"]>0 and cfg["rho"]>0 and cfg["pressure"]>0
    with pytest.raises(RuntimeError,match="training set"):
        list(launch(CLOSURE[0],44,controls,"-",tmp_path))
