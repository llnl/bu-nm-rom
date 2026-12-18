"""Compare the parallel problem generator with the single-block HDF5 implementation."""
import argparse
from pathlib import Path
import re
import numpy as np

from vortex_native import NativeCase
from transfer_cases import folder, read


def check_models():
    """Replay both stages on an independent small layout with every frozen model."""
    import json
    import struct
    from ddom_ot import OTDDFOMModel
    from ot_graph import Graph
    from run_transfer import MODELS, frozen
    from transfer_cases import ROOT, initial, run
    from transfer_model import project
    from run_ot_pareto import write_csv
    rows=[]
    cells=96
    m=OTDDFOMModel(3*cells,3*cells,3,3,lx=3,ly=3,vortex=True)
    for record in frozen():
        model=MODELS/(record["name"]+".ot")
        with model.open("rb") as f:
            if f.read(8)!=b"OTVL2001":
                raise ValueError("Bad model")
            p,r,k,depth,act,tol=struct.unpack("<5id",f.read(28))
            basis=np.fromfile(f,"<f8",count=k*4*p*p).reshape(k,-1).T
            graph=None
            if depth:
                scale=np.fromfile(f,"<f8",count=r)
                a,layers=r,[]
                for i in range(depth):
                    b,=struct.unpack("<i",f.read(4))
                    layers.append((np.fromfile(f,"<f8",count=b*a).reshape(b,a),
                                   np.fromfile(f,"<f8",count=b)))
                    a=b
                graph=Graph(scale,layers,dict(activation={1:"silu",2:"sigmoid",3:"tanh"}[act]))
            if f.read(1):
                raise ValueError("Unexpected model data")
        out=run(3,12,cells,cells,3,frames=2,stride=1,model=model,root=ROOT/"check")
        q=initial(3,12,cells)
        dt=np.array(re.findall(r"^cycle=\d+ time=\S+ dt=(\S+)",
                    (out/"run.log").read_text(),re.M)[:-1],float)
        accepted=0
        for h in dt:
            stage=q
            for order,weight in ((1,.5),(2,1.)):
                rhs=m.to_fom_state(m.rhs(m.from_fom_state(stage),h,order))
                stage,count=project(q+h*weight*rhs,p,basis,r,graph,tol)
                accepted+=count
            q=stage
        stat=json.loads((out/"stats.json").read_text())
        if not accepted or accepted!=stat["patch_stages"]-stat["enriched"]-stat["inadmissible"]:
            raise ValueError("Inconsistent patch decisions")
        err=abs(read(out,3,cells,1)-q).max()
        if not err<1.e-11:
            raise ValueError("Stage implementation disagreement")
        rows.append(dict(model=record["name"],reduced_stages=accepted,max_abs_error=err))
    Path("results/transfer/tables").mkdir(parents=True,exist_ok=True)
    write_csv(Path("results/transfer/tables/transfer_verification.csv"),rows)


def verify(root):
    source = NativeCase(root,6,0)
    path = folder(6,0,40)/"verification"
    schedule = np.concatenate(source.intervals()[:100])
    dt = np.array(re.findall(r"^cycle=\d+ time=\S+ dt=(\S+)",
                             (path/"run.log").read_text(),re.M)[:-1],float)
    np.testing.assert_allclose(schedule,dt,rtol=1.e-9,atol=1.e-12)
    print(len(dt),"cycles, maximum timestep difference",np.max(abs(dt-schedule)))
    for j in (0,1,10,50,100):
        q = source.model.to_fom_state(source.frame(j))
        x = read(path,6,40,j) if j else np.fromfile(path.parent/"initial.bin").reshape(q.shape)
        relative = np.linalg.norm(q-x)/np.linalg.norm(q)
        print(f"t={j/100:.2f}  relative={relative:.5g}  max={abs(q-x).max():.5g}")
        if not relative<1.e-10:
            raise AssertionError("Single-block and multi-block trajectories differ")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("results/vortex"))
    parser.add_argument("--models",action="store_true",help="Check frozen trial spaces")
    args=parser.parse_args()
    if args.models:
        check_models()
    else:
        verify(args.root)
