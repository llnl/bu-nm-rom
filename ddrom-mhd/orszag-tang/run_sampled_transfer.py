"""Re-run the frozen 6x6 study with sparse predictor HLLD and corner quadrature."""
import argparse
import json
from pathlib import Path
import numpy as np

from run_transfer import TARGET, NTHREADS, MODELS, plan, frozen, digest
from transfer_cases import BINS, folder, run

OUT = Path("results/transfer_sampling")
# Sample one global corner row in 24. The two bracketing rows of x faces
# and all incident y faces are solved from the current predictor input.
PATTERNS = {"stripe": (1,24,0), "dense": (4,16,0), "full": (1,1,0), "history": (0,1,0)}
BRACKETS = (52,68,84,100,136)


def weights():
    records=frozen()
    published=json.loads(Path(__file__).with_name("frozen_models.json").read_text())
    if {r["name"]:r["sha256"] for r in records}!=published:
        raise ValueError("Model differs from the original transfer study")
    return records


def schedule(records,history=False):
    for c,m in plan(records):
        yield c,m,"native" if m is None else "stripe"
    for c in BRACKETS:
        yield c,None,"native"
    for kind in ("pod","ae"):
        best=min((r for r in records if r["method"]==kind),
                 key=lambda r:r["valid_fluctuation_error"])
        # Slightly finer meshes ask whether the saved work can buy accuracy.
        for c in BRACKETS:
            yield c,best,"stripe"
        for c in (48,64,96,128):
            yield c,best,"dense"
        # Use the same executable with every predictor face and edge enabled.
        yield 64,best,"full"
        if history:
            for c in (48,52,64,68,96,100,128,136):
                yield c,best,"history"


def tag(m,scheme,rep):
    return ("native" if m is None else f"{m['name']}_{scheme}")+f"_rep{rep}"


def workdir(c,m,scheme,rep=0):
    return folder(*TARGET,c,root=OUT)/tag(m,scheme,rep)


def signature(c,m,scheme,rep=0):
    if (m is None)!=(scheme=="native"):
        raise ValueError("Invalid sampling control")
    return dict(cells=c,case=TARGET[1],domain=TARGET[0],block=c,threads=NTHREADS,
                model=digest(MODELS/(m["name"]+".ot")) if m else "",
                binary=digest(BINS/("history" if scheme=="history" else "sampled" if m else "native")),rep=rep,
                scheme=scheme,sampling=list(PATTERNS[scheme]) if m else [])


def launch(c,m,scheme,rep=0,refresh=False):
    work=workdir(c,m,scheme,rep)
    stamp=work/"signature.json"
    sig=signature(c,m,scheme,rep)
    if m and sig["model"]!=m["sha256"]:
        raise ValueError("Frozen model changed")
    if not refresh and stamp.exists() and json.loads(stamp.read_text())==sig:
        if (work/"q100.bin").stat().st_size==6*(6*c)**2*8 and (work/"stats.json").is_file():
            return
    stamp.unlink(missing_ok=True)
    model=MODELS/(m["name"]+".ot") if m else None
    run(*TARGET,c,c,NTHREADS,model=model,root=OUT,tag=work.name,sampling=PATTERNS.get(scheme),
        history=scheme=="history")
    if signature(c,m,scheme,rep)!=sig:
        raise ValueError("Model or binary changed during integration")
    stamp.write_text(json.dumps(sig,indent=2))


def trials(records,rep,history=False):
    # Use paired repeats for the validation finalists and their controls.
    for c,m,scheme in schedule(records,history):
        if rep==0 or scheme in ("native","history") or (scheme=="stripe" and m["patch"]==4
                                         and m["rank"]==24):
            yield c,m,scheme


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rep",type=int,default=0,choices=(0,1,2))
    parser.add_argument("--refresh",action="store_true")
    parser.add_argument("--cells",type=int,nargs="+")
    parser.add_argument("--bracket-controls",action="store_true")
    parser.add_argument("--history-only",action="store_true")
    args=parser.parse_args()
    jobs=[s for s in trials(weights(),args.rep,args.history_only) if not args.cells or s[0] in args.cells]
    if args.bracket_controls:
        jobs=[s for s in jobs if s[0] in BRACKETS and s[1] is None]
    if args.history_only:
        jobs=[s for s in jobs if s[2]=="history"]
    for index in np.random.default_rng(4259+args.rep).permutation(len(jobs)):
        launch(*jobs[index],rep=args.rep,refresh=args.refresh)
