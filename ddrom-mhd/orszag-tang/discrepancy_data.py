"""Independent coarse forecasts aligned with the existing 512² HDF5 files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from vortex_native import NativeCase
from run_online import EXE

ROOT = Path("results/discrepancy")
TRAIN, VALID, TEST = (0, 120), (11, 60), (24, 79)
CLOSURE = TRAIN + (33, 65, 88)
MESHES = (72, 76, 152, 288)
BUDGET = (68, 148, 282)
STRIDE = 5


def path(root, i, mesh, cfl):
    return root/"pairs"/f"m{mesh}_c{cfl:g}_i{i:03d}.bin"


def generate(root, i, mesh, cfl):
    dst = path(root, i, mesh, cfl)
    dst.parent.mkdir(parents=True, exist_ok=True)
    size = (100//STRIDE)*6*512*512*8
    if dst.exists() and dst.stat().st_size == size:
        return
    with tempfile.TemporaryDirectory(dir=dst.parent) as folder:
        tmp = Path(folder)/"b"
        subprocess.run([EXE, "--pairs", str(i), str(mesh), str(cfl), str(STRIDE), tmp], check=True)
        if tmp.stat().st_size != size:
            raise ValueError("Truncated predictor trajectory")
        tmp.replace(dst)


def pairs(root, i, mesh, cfl=.30):
    return np.memmap(path(root,i,mesh,cfl), dtype="<f8", mode="r",
                     shape=(100//STRIDE, 6, 512, 512))


def fine(i, p=512):
    if i not in CLOSURE+VALID:
        raise ValueError("Only training and validation data are available offline")
    return NativeCase(Path("results/vortex512"), 1, i, 512, p, 101)


def tiles(q, p):
    return q.reshape(6,512//p,p,512//p,p).transpose(1,3,0,2,4).reshape(-1,6,p,p)


FEATURES = 6*8*8


def inputs(b):
    """At each patch sample an 8² periodic stencil with stride four, starting at (-6,-6)."""
    pos = np.arange(-6, 506, 4)
    a = np.take(np.take(b,pos,axis=1,mode="wrap"),pos,axis=2,mode="wrap")
    x = np.pad(a,((0,0),(0,4),(0,4)),mode="wrap")
    stencils = np.lib.stride_tricks.sliding_window_view(x,(8,8),axis=(1,2))
    return stencils[:,::4,::4].transpose(1,2,0,3,4).reshape(1024,FEATURES)


def hydro_change(b, raw):
    """Limit at fixed magnetic field and remove the mean change in conserved hydro fields."""
    bx = .5*(b[4]+np.roll(b[4],-1,1))
    by = .5*(b[5]+np.roll(b[5],-1,0))
    mag = .5*(bx*bx+by*by)
    base = b[3]-mag-.5*(b[1]**2+b[2]**2)/b[0]
    change = raw.reshape(32,32,4,16,16).transpose(2,0,3,1,4).reshape(4,512,512).copy()
    def valid(delta):
        rho, mx, my, e = b[:4]+delta
        return (rho>.1*b[0]) & ((e-mag-.1*base)*rho>.5*(mx*mx+my*my))
    # A cellwise bound first, then a common contraction if recentering violated it.
    for k in range(21):
        bad = ~valid(change)
        if not bad.any():
            break
        change[:,bad] *= .5 if k < 19 else 0.
    change -= change.mean((1,2),keepdims=True)
    for k in range(21):
        if valid(change).all():
            return change
        change *= .5
    raise FloatingPointError("Unusable reference")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--meshes", nargs="+", type=int, default=MESHES+BUDGET)
    ap.add_argument("--binary", type=Path, help="Generate missing 512² training cases first")
    ap.add_argument("--cfl", type=float, default=.30)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        if args.binary:
            jobs = [pool.submit(fine(i).generate, args.binary) for i in CLOSURE+VALID
                    if not fine(i).folder.exists()]
            for job in jobs:
                job.result()
        jobs = [pool.submit(generate, args.root, i, m, args.cfl)
                for m in args.meshes for i in CLOSURE+VALID]
        for job in jobs:
            job.result()
