"""Produce analytic MHD initial fields and run the multi-block solver."""
from pathlib import Path
import argparse
import subprocess
import os
import time
import json
import re
from types import SimpleNamespace

import numpy as np

from build import BUILD
from vortex import catalog, initialize, layouts
from vortex_native import input_file

ROOT = Path("results/transfer")
BINS = BUILD / "transfer"


def initial(n, case, cells):
    m = SimpleNamespace(nx=n*cells, ny=n*cells, lx=n, ly=n, gamma=5/3,
                        from_fom_state=lambda q: q)
    tiles = catalog()[case] if n == 1 else layouts(n)[0][case]
    return initialize(m, tiles)


def folder(n, case, cells, root=ROOT):
    return root / f"n{n}_{case:03d}_c{cells}"


def prepare(n, case, cells, root=ROOT):
    path = folder(n, case, cells, root)
    path.mkdir(exist_ok=True, parents=True)
    ic = path / "initial.bin"
    if not ic.exists():
        q = initial(n, case, cells)
        q.tofile(ic.with_suffix(".tmp"))
        ic.with_suffix(".tmp").replace(ic)
    return path


def deck(n, cells, block, threads, frames, stride):
    if (block < 4 or threads < 1 or frames < 2 or stride < 1 or
            n*cells % block or (n*cells//block)**2 < threads):
        raise ValueError("Need an integral block layout with at least one block per thread")
    spec = input_file(n, cells, frames=frames).split("initial_conditions_file")[0]
    return spec.replace("<mesh>", f"<mesh>\nnum_threads = {threads}") + f"""stride = {stride}
<meshblock>
nx1 = {block}
nx2 = {block}
nx3 = 1
"""


def run(n, case, cells, block, threads, frames=101, stride=100, model=None,
        root=ROOT, tag=None, sampling=None, history=False):
    path = prepare(n, case, cells, root)
    name = "native" if model is None else "ddfem"
    if history and (sampling is None or sampling[0]!=0):
        raise ValueError("Increment reuse needs a purely temporal sampling rule")
    if sampling is not None:
        rows, period, reset = sampling
        if (model is None or period<1 or n*cells%period or not 0<=rows<=period
                or reset<0):
            raise ValueError("Invalid periodic sampling configuration")
        name = "history" if history else "sampled"
        tag = tag or f"{model.stem}_{name}_{rows}_{period}_{reset}"
    work = path / (tag or ("native" if model is None else model.stem))
    work.mkdir(exist_ok=True)
    spec = deck(n, cells, block, threads, frames, stride)
    spec = spec.replace("<problem>", "<problem>\nic = ../initial.bin")
    if model is not None:
        spec = spec.replace("<problem>", f"<problem>\nmodel = {model.resolve()}")
    if sampling is not None:
        spec += (f"<problem>\nsample_rows = {rows}\nsample_period = {period}\n"
                 f"sample_reset = {reset}\n")
    (work/"in").write_text(spec)
    start = time.perf_counter()
    with (work/"run.log").open("w") as log:
        subprocess.run([BINS/name, "-i", "in"], cwd=work, stdout=log, check=True,
                       env=dict(os.environ, OMP_NUM_THREADS=str(threads),
                                OMP_DYNAMIC="FALSE", OMP_MAX_ACTIVE_LEVELS="1",
                                VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
    elapsed = time.perf_counter()-start
    log = (work/"run.log").read_text()
    if "Terminating on time limit" not in log:
        raise RuntimeError("Did not reach requested final time")
    stats = dict(n=n, case=case, cells=cells, block=block, threads=threads,
                 cycles=int(re.findall(r"cycle=(\d+)", log)[-1]),
                 steps_seconds=float(re.search(r"omp wtime used = (\S+)", log)[1]),
                 wall_seconds=elapsed, frames=frames, stride=stride)
    if model is not None:
        match = re.search(r"patch_stages=(\d+) enriched=(\d+) inadmissible=(\d+)", log)
        stats.update(zip(("patch_stages", "enriched", "inadmissible"), map(int, match.groups())))
        stats["bad_states"] = int(re.search(r"bad_states=(\d+)", log)[1])
        stats["limited"] = int(re.search(r"limited=(\d+)", log)[1])
        for key in ("min_density", "min_pressure"):
            stats[key] = float(re.search(key+r"=(\S+)", log)[1])
        p = int(np.fromfile(model, "<i4", count=1, offset=8)[0])
        if history:
            stats["reused_stages"] = int(re.search(r"reused_stages=(\d+)",log)[1])
        if stats["patch_stages"]+stats.get("reused_stages",0) != 2*stats["cycles"]*(n*cells//p)**2:
            raise RuntimeError("Missing stage projections")
    if sampling is not None:
        stats.update(sample_rows=rows,sample_period=period,sample_reset=reset)
        for key in ("predictor_faces","full_faces","predictor_edges","full_edges"):
            stats[key]=int(re.search(key+r"=(\d+)", log)[1])
        blocks=(n*cells//block)**2 * stats["cycles"]
        if (stats["full_faces"]!=blocks*2*(block+1)*(block+2)
                or stats["full_edges"]!=blocks*(block+1)**2):
            raise RuntimeError("Missing predictor evaluation")
        for what in ("faces","edges"):
            stats[f"saved_{what}"]=.5*(1-stats["predictor_"+what]/stats["full_"+what])
    (work/"stats.json").write_text(json.dumps(stats, indent=2))
    print(work, stats, flush=True)
    return work


def read(path, n, cells, frame=100):
    return np.fromfile(path/f"q{frame}.bin", dtype=np.float64).reshape(6,n*cells,n*cells)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("n", type=int, choices=(1, 3, 6))
    p.add_argument("case", type=int)
    p.add_argument("cells", type=int)
    p.add_argument("--block", type=int, default=128)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--frames", type=int, default=101)
    p.add_argument("--stride", type=int, default=100)
    p.add_argument("--model", type=Path)
    p.add_argument("--tag", help="Separate output directory for verification runs")
    p.add_argument("--sampling", type=int, nargs=3, metavar=("ROWS","PERIOD","RESET"))
    p.add_argument("--history",action="store_true")
    p.add_argument("--prepare", action="store_true")
    args = vars(p.parse_args())
    if args.pop("prepare"):
        prepare(args["n"], args["case"], args["cells"])
    else:
        run(**args)
