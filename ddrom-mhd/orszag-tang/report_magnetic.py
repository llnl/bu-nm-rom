"""Pareto membership and paired comparisons for the held-out C++ magnetic study."""
from collections import Counter
import csv
import json
import math
import numpy as np

from magnetic_data import ROOT, PAIRED, TEST, ANCHORS, MESHES
from run_magnetic import GROUPS, FAMILIES, plan, grid_plan
from run_ot_pareto import write_csv

DD_MODES=("tuned","four","cheap","matched","hydro","grid")


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def frontier(points):
    """Exact Pareto filter. A tied objective requires strict improvement on the other."""
    return [p for p in points if not any(
        q["cpu"]<=p["cpu"] and q["error"]<=p["error"] and
        (q["cpu"]<p["cpu"] or q["error"]<p["error"]) for q in points)]


def physics_points(rows):
    """Remove residual-free learned corrections before recomputing dominance."""
    return [q for q in rows if q.get("mode") not in ("prior","local","learned","best_local","grid_local")
            and (q.get("study")!="adaptive" or q["budget"]>0)]


def separated(points,gap=.0005):
    """Thin a frontier by 0.05 percentage points relative to the last retained row."""
    keep=[]
    for row in sorted(points,key=lambda r:r["cpu"]):
        if not keep or keep[-1]["error"]-row["error"]>=gap:
            keep.append(row)
    return keep


def paired(rows,tests):
    if len(rows)!=len(tests) or {r["case"] for r in rows}!=set(tests):
        raise ValueError("Incomplete pair")
    if any(r["status"]!="ok" for r in rows):
        return None
    r=rows[0]
    for q in rows:
        if not (q["admissible"] and q["max_div_b"]<1.e-7 and q["path_rho"]>0 and q["path_p"]>0):
            raise ValueError("Unphysical solution")
        assert math.isclose(q["cpu"],q["macro"]+q["other"],abs_tol=1.e-10)
    data={k:r[k] for k in ("name","family","mesh","mode","anchor","local","patch","rank","stride","steps","memory","it","gh","gb","updates","cfl")}
    if r["mode"]=="control":
        for k in ("patch","rank","it","gh","gb","memory","steps","local"):
            data[k]=None
    data.update(cpu=sum(q["cpu"] for q in rows),error=rms([q["relative_error"] for q in rows]),
                magnetic=rms([q["err_B"] for q in rows]),study="magnetic")
    for q in rows:
        data[f"error_{q['case']:03d}"]=q["relative_error"]
        data[f"magnetic_{q['case']:03d}"]=q["err_B"]
    return data


def previous(cfl):
    ref=PAIRED/f"matched_{cfl:g}/study.json"
    data=json.loads(ref.read_text())
    result=[]
    for r in data["summary"]:
        if r["family"]=="Predictor":
            continue  # Same predictor remeasured in this study
        result.append(dict(name="Earlier "+r["name"],family=r["family"],mode=r.get("mode","native"),
                           mesh=r.get("mesh",int(r["name"].split()[-1])),
                           cpu=r["cpu"],error=r["error"],study="previous"))
    return result


def patch_summary(points,refs):
    """Equal-weight mesh averages for the nine paired patch/rank settings."""
    rows=[]
    for family in FAMILIES.values():
        group=[r for r in points if r["family"]==family and r["mode"] in ("grid","matched","tuned")]
        for p in (8,16,32):
            for rank in (8,20,48):
                subset=[r for r in group if (r["patch"],r["rank"])==(p,rank)]
                assert sorted(r["mesh"] for r in subset)==sorted(refs)
                rows.append(dict(family=family,patch=p,rank=rank,meshes=len(subset),
                                 mean_gain_pp=np.mean([r["gain_pp"] for r in subset]),
                                 mean_B_gain_pp=np.mean([r["magnetic_gain_pp"] for r in subset]),
                                 median_added_ms=1000*np.median([r["cpu"]-refs[r["mesh"]]["cpu"] for r in subset]),
                                 dd_frontier=sum(r["dd_only"] for r in subset),
                                 full_frontier=sum(r["pareto"] for r in subset)))
    return rows


def report(group):
    tests,meshes,cfl=GROUPS[group]
    folder=ROOT/group
    raw=[]; points=[]
    selections=json.loads((ROOT/"selection/coupling.json").read_text())
    for m in meshes:
        rows=json.loads((folder/f"m{m}.json").read_text())
        configs=plan(m,selections)
        if group=="main":
            rows.extend(json.loads((ROOT/f"grid/m{m}.json").read_text()))
            configs.extend(grid_plan(m,selections))
        raw.extend(rows)
        assert len(rows)==2*len(configs)
        for i in tests:
            a=[r for r in rows if r["case"]==i and r["status"]=="ok"]
            assert len({(q["macro"],q["cycles"]) for q in a})==1
        for c in configs:
            pair=[r for r in rows if r["name"]==c["name"]]
            assert all(all(q[k]==v for k,v in c.items()) for q in pair)
            point=paired(pair,tests)
            if point:
                points.append(point)
    refs={p["mesh"]:p for p in points if p["mode"]=="control"}
    for p in points:
        ctrl=refs[p["mesh"]]
        p.update(gain_pp=100*(ctrl["error"]-p["error"]),magnetic_gain_pp=100*(ctrl["magnetic"]-p["magnetic"]),
                 overhead=100*(p["cpu"]/ctrl["cpu"]-1))
        beaten=[m for m,q in refs.items() if q["cpu"]>p["cpu"] and q["error"]>p["error"]]
        p.update(dominates_predictors=" ".join(map(str,sorted(beaten))))
    old=previous(cfl) if tests==TEST else []
    all_points=points+old
    assert len({p["name"] for p in all_points})==len(all_points)
    if tests==TEST:
        native_cpu=next(p["cpu"] for p in old if p["mode"]=="native" and p["mesh"]==512)
        for p in all_points:
            p["speedup"]=native_cpu/p["cpu"]
    # Distinguish the full experiment from comparisons restricted to
    # methods that actually evaluate the intrusive fine-grid residual.
    active=[p for p in all_points if p["mode"] not in ("prior","local")]
    families=[p for p in points if p["mode"] in DD_MODES]
    for key,subset in [("pareto",all_points),("without_local_only",active),
                       ("dd_only",families),("tuned_only",[p for p in points if p["mode"]=="tuned"])]:
        names={p["name"] for p in frontier(subset)}
        for p in all_points:
            p[key]=p["name"] in names
    for p in points:
        p["family_front"]=p in frontier([q for q in families if q["family"]==p["family"]])
    for p in old:
        p["family_front"]=False
    ordered=sorted(all_points,key=lambda p:p["cpu"])
    full=[p for p in ordered if p["pareto"]]
    write_csv(folder/"measurements.csv",raw)
    write_csv(folder/"pareto.csv",ordered)
    write_csv(folder/"frontier.csv",full)
    write_csv(folder/"separated.csv",separated(full))
    write_csv(folder/"dd_frontier.csv",[q for q in ordered if q["dd_only"]])
    write_csv(folder/"dd_separated.csv",separated([q for q in ordered if q["dd_only"]]))
    write_csv(folder/"family_frontiers.csv",[q for q in ordered if q["family_front"]])
    if group=="main":
        write_csv(folder/"patches.csv",patch_summary(points,refs))
    (folder/"study.json").write_text(json.dumps(dict(tests=tests,cfl=cfl,summary=ordered),indent=2,allow_nan=False)+"\n")
    t=[p for p in points if p["mode"]=="tuned"]
    print(group,len(raw),"forecasts",sum(r["status"]!="ok" for r in raw),"failed",len(points),"pairs")
    for key in ("pareto","without_local_only","dd_only","family_front"):
        print(key,Counter((p["family"],p["mode"]) for p in all_points if p[key]))
    for f in FAMILIES.values():
        a=[p for p in t if p["family"]==f]
        print(f,len(a),"ranges",[(k,round(min(p[k] for p in a),5),round(max(p[k] for p in a),5)) for k in
                                 ("error","gain_pp","magnetic_gain_pp","overhead")])
    return ordered


def independent():
    data=list(csv.DictReader((ROOT/"standalone.csv").open()))
    out=[]
    for k in sorted({(int(q["control"]),int(q["mesh"]),q["family"]) for q in data}):
        a=[q for q in data if (int(q["control"]),int(q["mesh"]),q["family"])==k]
        assert sorted(int(q["case"]) for q in a)==list(TEST)
        out.append(dict(control=k[0],mesh=k[1],family=k[2],cpu=sum(float(q["cpu"]) for q in a),
                        error=rms([float(q["error"]) for q in a]),magnetic=rms([float(q["magnetic"]) for q in a])))
    for p in out:
        ref=next(q for q in out if q["control"]==p["control"] and q["family"]=="Predictor")
        p["speedup_vs_control"]=ref["cpu"]/p["cpu"]
    write_csv(ROOT/"standalone_summary.csv",out)


if __name__=="__main__":
    for group in GROUPS:
        report(group)
    if (ROOT/"standalone.csv").exists():
        independent()
