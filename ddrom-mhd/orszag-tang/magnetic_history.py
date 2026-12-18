"""Time and cache only uncorrected coarse half-grid trajectories. No fine snapshots."""
import argparse
from pathlib import Path
import subprocess
from magnetic_data import TEST, FRESH, MESHES, ROOT
from run_online import EXE


def path(i,m,cfl):
    return ROOT/"history"/f"c{cfl:g}_m{m}_i{i}.bin"


def save(exe,i,m,cfl,repeats):
    target=path(i,m,cfl)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        return
    import struct
    import json
    costs=[]
    tmp=target.with_suffix(".tmp")
    for _ in range(repeats):
        subprocess.run([exe,"--history",str(i),str(m),str(cfl),tmp],check=True)
        with tmp.open("rb") as f:
            magic,case,mesh,cycles,recovered,step,cpu,wall=struct.unpack("<8s4i3d",f.read(48))
        if (magic,case,mesh,step)!=(b"OTTR0001",i,m,cfl):
            raise ValueError("Invalid trajectory")
        costs.append((cpu,wall))
    with tmp.open("r+b") as f:
        f.seek(32)
        f.write(struct.pack("<dd",*sorted(costs)[len(costs)//2]))
    target.with_suffix(".json").write_text(json.dumps(costs)+"\n")
    tmp.replace(target)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exe",type=Path,default=EXE)
    ap.add_argument("--cfl",type=float,default=.42)
    ap.add_argument("--meshes",nargs="+",type=int,default=MESHES)
    ap.add_argument("--cases",nargs="+",type=int,default=TEST)
    args=ap.parse_args()
    for m in args.meshes:
        for index in args.cases:
            save(args.exe,index,m,args.cfl,3 if m<=104 else 1)
