"""Independent test of the nested dimension restrictions against explicit latent products."""
from plan import P, MODELS, B
from types import SimpleNamespace
import numpy as np
import ctypes as ct
import subprocess,tempfile,json
import run_fast
from reduced import PatchModel

def patch(family,rank):
    model=PatchModel.from_checkpoint(MODELS[family]/'model.npz',family)
    if family=='autoencoder' and rank<68:
        model.W_in[rank+3:]=0
    return model

def test(rank):
    results={}
    rng=np.random.default_rng(4541717)
    with tempfile.TemporaryDirectory() as path:
        c=P/'generated'/f'decode{rank}.h' if rank<68 else B/'solver_bulk.c'
        lib=path+'/check.so'
        source=f'#include "{c}"\n'+"""
int action(const float *q,float *p,const TileMap *map){
    FastReceipt receipt={0};
    int code=decode(p,q,NULL,NULL,NULL,NULL,NULL,4,4,0,1.4f,map,0,&receipt);
    return code||receipt.skipped_tiles||receipt.gas_limits||receipt.tracer_limits;
}
"""
        subprocess.run(['cc','-O3','-ffp-contract=fast','-std=c11','-fPIC','-dynamiclib','-x','c','-','-o',lib,'-lm'],input=source,text=True,check=True)
        op=ct.CDLL(lib).action
        op.argtypes=[ct.c_void_p,ct.c_void_p,ct.POINTER(run_fast.TileMap)]
        op.restype=ct.c_int
        for family in MODELS:
            config=SimpleNamespace(quiet=0.,linear=0.,tracer_slack=1.e-6,compensate=False)
            model=patch(family,rank)
            tile=run_fast.make_map(model,config)
            values=np.ascontiguousarray(np.array([1.55,.5,0.,3.5,.52])[None,None,:]+rng.normal(0,.012,(48,16,5)),dtype=np.float32)
            out=np.empty_like(values)
            for a,b in zip(values,out):assert not op(a.ctypes.data,b.ctypes.data,ct.byref(tile))
            k=3+rank
            if family=='pod':
                direct=PatchModel(4,model.basis[:k],model.scale)
            else:
                direct=PatchModel(4,model.basis[:k],model.scale,model.complement,model.W_in[:k],model.b_in,model.W_out)
            ref=direct.reconstruct(*direct.project(values.astype(float)))
            err=float(np.max(abs(ref-out)))
            assert err<1.e-6,(family,rank,err)
            results[family]=dict(maximum_error=err,native_latent=direct.coordinates,learned=rank,analytic=3,means=5,patches=len(values),seed=4541717)
    return results
if __name__=='__main__':
    records={k:test(k) for k in [60,64,68]}
    print(json.dumps(records,indent=2))
