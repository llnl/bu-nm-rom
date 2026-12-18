"""Paired Pareto analysis, with and without residual-free controls and historical rows."""
from collections import Counter
import csv
import json
import numpy as np

from adaptive_data import ROOT, PATCHES, ANCHORS
from run_adaptive import GROUPS, MAG, FIELDS, FAMILIES, plan, gridplan
from report_magnetic import frontier, separated, rms
from run_ot_pareto import write_csv


def model_key(row):
    return tuple(row[k] for k in ("mesh",*FIELDS))


def combine(rows,tests):
    if sorted(r["case"] for r in rows)!=sorted(tests):
        raise ValueError("Missing or duplicated case")
    if any(q["status"]!="ok" for q in rows):
        raise ValueError("Failed endpoint")
    point={k:v for k,v in rows[0].items() if k in (*FIELDS,"f","family","patch","rank","mode",
                                                       "mesh","anchor","design","cfl")}
    assert all(all(q[k]==v for k,v in point.items()) for q in rows)
    for q in rows:
        assert q["pressure"]>0 and q["rho"]>0 and q["div"]<1.e-7
        assert abs(q["cpu"]-q["advance"]-q["extra"])<1.e-10
        for k in ("error","magnetic","cpu"):
            point[f"{k}_{q['case']:03d}"]=q[k]
    point.update(study="adaptive",error=rms([q["error"] for q in rows]),
                 magnetic=rms([q["magnetic"] for q in rows]),cpu=sum(q["cpu"] for q in rows))
    return point


def load(group):
    tests,meshes,_=GROUPS[group]
    data=[]
    unique={}
    for m in meshes:
        folders=[(ROOT/group/f"m{m}.json",plan(m,group))]
        if group in ("main","fresh"):
            grid="grid" if group=="main" else "grid_fresh"
            folders.extend((ROOT/grid/f"p{p}_m{m}.json",gridplan(m,p)) for p in PATCHES)
        costs={}
        for file,configs in folders:
            raw=json.loads(file.read_text())
            data.extend(raw)
            assert len(raw)==len(tests)*len(configs)
            for q in raw:
                assert q["status"]=="ok"
                assert costs.setdefault(q["case"],(q["advance"],q["cycles"]))==(q["advance"],q["cycles"])
            for c in configs:
                rows=[q for q in raw if model_key(q)==model_key(c) and c["mode"]==q["mode"]]
                point=combine(rows,tests)
                # A grid and a locked run can be identical. Keep the locked timing.
                kept=unique.setdefault(model_key(point),point)
                for k in ("error","magnetic"):
                    assert abs(kept[k]-point[k])<1.e-12
    print(group,len(data),"raw",len(unique),"pairs",flush=True)
    write_csv(ROOT/group/"measurements.csv",data)
    return list(unique.values())


def report(group):
    rows=load(group)
    tests,meshes,_=GROUPS[group]
    folder=ROOT/group
    old=[]
    if group=="main":
        old=json.loads((MAG/"main/study.json").read_text())["summary"]
        for p in old:
            for key in ("dd_only","family_front","tuned_only","without_local_only","pareto","gain_pp",
                        "overhead","dominates_predictors","magnetic_gain_pp"):
                p.pop(key,None)
        baseline=next(q["cpu"] for q in old if q["mesh"]==512)
        for p in rows:
            p["speedup"]=baseline/p["cpu"]
    controls=[q for q in rows if not q["budget"]]
    candidates=[q for q in rows if q["budget"] and q["policy"]]
    historical=[q for q in old if q["mode"] in ("local","prior")]
    local=controls+historical
    all_rows=sorted(rows+old,key=lambda r:r["cpu"])
    for q in rows:
        paired=next(p for p in controls if all(q[k]==p[k] for k in ("f","mesh","patch","rank")))
        q.update(gain_pp=100*(paired["error"]-q["error"]),
                 magnetic_gain_pp=100*(paired["magnetic"]-q["magnetic"]),
                 overhead=100*(q["cpu"]/paired["cpu"]-1))
        worlds=[p for p in local if p["mesh"]==q["mesh"]]
        q["vs_best_local_pp"]=100*(min(p["error"] for p in worlds)-q["error"])
        q["dominates_local_count"]=sum(q["cpu"]<p["cpu"] and q["error"]<p["error"] for p in local)
    for name,subset in [("pareto",all_rows),("intrusive",candidates),
                        ("vs_local",candidates+local),("primary",[q for q in rows if q["mode"]=="adaptive"])]:
        members={id(v) for v in frontier(subset)}
        for p in all_rows:
            p[name]=id(p) in members
        print(name,len(members),Counter((q["family"],q["mode"]) for q in all_rows if q[name]))
    for family in FAMILIES.values():
        ids={id(v) for v in frontier([q for q in candidates if q["family"]==family])}
        for p in rows:
            if p["family"]==family:
                p["family_front"]=id(p) in ids
    write_csv(folder/"pareto.csv",all_rows)
    for key,file in [("pareto","frontier"),("intrusive","adaptive_frontier"),("family_front","family_frontiers")]:
        front=[p for p in all_rows if p.get(key)]
        write_csv(folder/(file+".csv"),front)
        if key=="pareto":
            write_csv(folder/"separated.csv",separated(front))
    paired=[]
    for m in meshes:
        for f in FAMILIES:
            subset={p["mode"]:p for p in rows if p["mesh"]==m and p["f"]==f}
            a=subset["adaptive"]
            best=subset.get("best_local",subset["learned"])
            out=dict(mesh=m,family=a["family"],patch=a["patch"],rank=a["rank"],budget=a["budget"],
                     adaptive=a["error"],learned=subset["learned"]["error"],best_validated_local=best["error"],
                     uniform=subset["uniform"]["error"],neural=subset["neural"]["error"],
                     global_only=subset.get("global",a)["error"],cpu=a["cpu"],learned_cpu=subset["learned"]["cpu"],
                     gain_pp=a["gain_pp"],magnetic_gain_pp=a["magnetic_gain_pp"],vs_best_local_pp=a["vs_best_local_pp"],
                     overhead=a["overhead"],pareto=a["pareto"])
            for i in tests:
                k=f"error_{i:03d}"
                out[k]=a[k]
                out["learned_"+k]=subset["learned"][k]
            paired.append(out)
    write_csv(folder/"comparisons.csv",paired)
    (folder/"study.json").write_text(json.dumps(all_rows,allow_nan=False,indent=2)+"\n")
    if group in ("main","fresh"):
        grid=[q for q in candidates if q["mesh"] in ANCHORS and q["mode"] in ("adaptive","grid")]
        summary=[]
        for p in PATCHES:
            for family in FAMILIES.values():
                for r in (8,20,32,48):
                    group_rows=[v for v in grid if (v["patch"],v["family"],v["rank"])==(p,family,r)]
                    assert len(group_rows)==len(set(ANCHORS)&set(meshes))
                    summary.append(dict(patch=p,rank=r,family=family,
                            rms=rms([q["error"] for q in group_rows]),
                            learned=rms([q["error"]+q["gain_pp"]*.01 for q in group_rows]),
                            mean_gain_pp=np.mean([q["gain_pp"] for q in group_rows]),
                            wins=sum(q["gain_pp"]>0 for q in group_rows)))
        write_csv(folder/"patches.csv",summary)
    return rows


def logs():
    for name in ("convergence","weights","screen"):
        rows=[]
        for p in PATCHES:
            with (ROOT/f"p{p}/{name}.csv").open() as f:
                rows.extend(dict(q,patch=p) for q in csv.DictReader(f))
        write_csv(ROOT/f"{name}.csv",rows)
        print(name,len(rows))


if __name__=="__main__":
    logs()
    for group in GROUPS:
        report(group)
