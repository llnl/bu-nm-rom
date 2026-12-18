"""Post-hoc 3072² scoring. Only this step opens the target reference at t=1."""
import ctypes
import json
from pathlib import Path
import re
import time

import numpy as np

from vortex import magnetic_squared
from ot_labels import POD, AUTOENCODER
from report_magnetic import frontier
from run_ot_pareto import write_csv
from run_transfer import (TARGET, NTHREADS, plan, frozen, signature, where)
from transfer_cases import BINS, read

ATHENA = "Athena++"
FAMILIES = (ATHENA,POD,AUTOENCODER)
REPORT = Path("results/transfer/tables")


def map_grid(q, n):
    if q.ndim != 3 or q.shape[0] != 6 or q.shape[1] != q.shape[2] or not q.flags.c_contiguous:
        raise ValueError("Expected six contiguous square fields")
    src = np.require(q,dtype=np.float64,requirements=["C"])
    out = np.empty((6,n,n))
    remap = ctypes.CDLL(str(BINS/"map.so")).transfer_map
    data = np.ctypeslib.ndpointer(dtype=np.float64,ndim=3,flags="C_CONTIGUOUS")
    remap.argtypes = [data,ctypes.c_int,data,ctypes.c_int]
    remap.restype = ctypes.c_int
    if remap(src,src.shape[-1],out,n):
        raise ValueError("Invalid reporting grid or divergent CT fields")
    return out


def diagnostics(q, ic, cells):
    rho,mx,my,e,bx,by=q
    p=(2*e-magnetic_squared(bx,by)-(mx*mx+my*my)/rho)/3
    div=(np.roll(bx,-1,1)-bx+np.roll(by,-1,0)-by)*cells
    return dict(final_density_min=float(np.min(rho)),final_pressure_min=float(np.min(p)),
                max_div_b=float(abs(div).max()),
                max_mean_drift=float(abs(q.mean((1,2))-ic.mean((1,2))).max()))


def errors(q,ref):
    def norms(a):
        return np.array([np.vdot(v,v) for v in a])
    err, norm = norms(q-ref), norms(ref)
    return dict(error=float(np.sqrt(err.sum()/norm.sum())),
                hydro_error=float(np.sqrt(err[:4].sum()/norm[:4].sum())),
                magnetic_error=float(np.sqrt(err[4:].sum()/norm[4:].sum())))


def measure(c,m,ref):
    work = where(c,m)
    if c!=512 and json.loads((work/"signature.json").read_text()) != signature(c,m):
        raise ValueError("Benchmark uses stale weights or solver")
    return measure_output(work,c,m,ref)


def measure_output(work,c,m,ref):
    stats = json.loads((work/"stats.json").read_text())
    if (stats["n"],stats["case"],stats["cells"],stats["threads"],stats["frames"],
        stats["stride"])!=(*TARGET,c,NTHREADS,101,100):
        raise ValueError("Mismatched run configuration")
    log=(work/"run.log").read_text()
    cpu=float(re.search(r"cpu time used\s*= (\S+)",log)[1])
    q=ref if c==512 else read(work,TARGET[0],c)
    ic=np.memmap(work.parent/"initial.bin",mode="r",dtype=np.float64,shape=q.shape)
    diagnostics_row=diagnostics(q,ic,c)
    if c==512:
        mapping, wall_map = 0.,0.
        score=dict(error=0.,hydro_error=0.,magnetic_error=0.)
    else:
        start=time.perf_counter()
        ticks=time.process_time()
        mapped=map_grid(q,ref.shape[-1])
        mapping=time.process_time()-ticks
        wall_map=time.perf_counter()-start
        score=errors(mapped,ref)
    family=ATHENA if m is None else POD if m["method"]=="pod" else AUTOENCODER
    reduced=0. if not m else 1-(stats["enriched"]+stats["inadmissible"])/stats["patch_stages"]
    return dict(family=family, cells=c, patch=m["patch"] if m else 0, rank=m["rank"] if m else 0,
                **score, cpu=cpu+mapping, solver_cpu=cpu, map_cpu=mapping,
                wall=stats["steps_seconds"]+wall_map, map_wall=wall_map,
                reduced_fraction=reduced, **diagnostics_row,
                **{k:v for k,v in stats.items() if k not in ("cells","frames","stride")},
                sha256=m["sha256"] if m else "")


def eligible(row):
    return (np.isfinite(row["error"]) and row["final_density_min"]>0 and
            row["final_pressure_min"]>0 and row["max_div_b"]<1.e-8 and
            row.get("bad_states",0)==0 and row.get("min_pressure",1)>0 and
            row.get("min_density",1)>0 and row["max_mean_drift"]<1.e-10 and
            (row["family"]==ATHENA or row["reduced_fraction"]>0))


def classify(rows):
    fine, = [r for r in rows if r["cells"]==512 and r["family"]==ATHENA]
    valid=[r for r in rows if eligible(r)]
    combined=frontier(valid)
    # Preserve the original acceptance rule. Also compare to every native
    # control, including those with small changes in mean total energy.
    controls=frontier([r for r in rows if r["family"]==ATHENA or eligible(r)])
    for family in FAMILIES:
        subset=[r for r in valid if r["family"]==family]
        local=frontier(subset)
        for row in rows:
            if row["family"]!=family:
                continue
            row.update(speedup=fine["cpu"]/row["cpu"],wall_speedup=fine["wall"]/row["wall"],
                       eligible=eligible(row),frontier=row in combined,family_frontier=row in local,
                       with_native_frontier=row in controls)
    return rows


def score():
    ref=read(where(512,None),6,512)
    rows=[measure(512,None,ref)]
    for c,m in plan(frozen()):
        row=measure(c,m,ref)
        rows.append(row)
        print(c,row["family"],row["patch"],row["rank"],row["error"],eligible(row),flush=True)
    classify(rows)
    save(rows)
    return rows


def save(rows):
    REPORT.mkdir(parents=True,exist_ok=True)
    write_csv(REPORT/"transfer_all.csv",rows)
    write_csv(REPORT/"transfer_frontier.csv",sorted([r for r in rows if r["frontier"]],
                                                   key=lambda r:r["cpu"]))
    write_csv(REPORT/"transfer_with_native.csv",sorted(
        [r for r in rows if r["with_native_frontier"]],key=lambda r:r["cpu"]))


if __name__=="__main__":
    score()
