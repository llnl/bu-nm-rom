"""Score completed 6x6 runs only. Models and sampling rates are fixed before scoring."""
import argparse
import json
from collections import defaultdict
import numpy as np

from ot_labels import POD, AUTOENCODER
from run_ot_pareto import write_csv
from run_sampled_transfer import OUT, signature, trials, weights, workdir
from run_transfer import where
from score_transfer import ATHENA, classify, eligible, measure, measure_output
from transfer_cases import read

REPORT = OUT / "tables"


def audit(c,m,pattern,rep):
    w=workdir(c,m,pattern,rep)
    sig=json.loads((w/"signature.json").read_text())
    if sig!=signature(c,m,pattern,rep):
        raise ValueError(f"Unmatched solver or model in {w}")
    stat=json.loads((w/"stats.json").read_text())
    if pattern!="native":
        if [stat[k] for k in ("sample_rows","sample_period","sample_reset")]!=sig["sampling"]:
            raise ValueError("Mismatched sampling configuration")
        if not 0<=stat["saved_faces"]<=stat["saved_edges"]<.5:
            raise ValueError("Invalid operator counts")
        if (stat["saved_faces"]==0)!=(pattern=="full"):
            raise ValueError("Unexpected full operator evaluation")
    return w


def summarize(samples):
    """Aggregate only identical forecasts and report raw timing variability."""
    group=defaultdict(list)
    for row in samples:
        group[row["cells"],row["family"],row["patch"],row["rank"],row["pattern"]].append(row)
    rows=[]
    for batch in group.values():
        first=dict(batch[0])
        first.pop("rep")
        if sorted(x["rep"] for x in batch)!=list(range(len(batch))):
            raise ValueError("Missing or duplicate replicate")
        for q in batch:
            for key in ("sha256","cycles","bad_states","limited","patch_stages","enriched",
                        "inadmissible","predictor_faces","predictor_edges","reused_stages"):
                if q.get(key)!=first.get(key):
                    raise ValueError(f"Nonrepeatable result for {key}")
            if not np.isclose(q["error"],first["error"],atol=1.e-12,rtol=0):
                raise ValueError("Nonrepeatable relative error")
        for k in ("cpu","wall"):
            a=np.array([r[k] for r in batch])
            first[k]=float(np.median(a))
            first[k+"_min"]=float(a.min())
            first[k+"_max"]=float(a.max())
        for key in ("map_cpu","solver_cpu","steps_seconds","map_wall","wall_seconds"):
            first.pop(key,None)
        first["runs"]=len(batch)
        rows.append(first)
    return rows


def comparisons(rows):
    # Full-sample runs are numerical checks. Keep them outside both frontiers.
    rows=classify([r for r in rows if r["pattern"]!="full"])
    controls={r["cells"]:r for r in rows if r["family"]==ATHENA and r["cells"]!=512}
    for r in rows:
        if r["family"]==ATHENA:
            continue
        same=controls[r["cells"]]
        r.update(delta_pp=100*(r["error"]-same["error"]),same_mesh_cpu_speedup=same["cpu"]/r["cpu"],
                 same_mesh_wall_speedup=same["wall"]/r["wall"])
        # Report simultaneous gains separately from Pareto membership.
        beaten=[c for c,q in controls.items() if eligible(r) and r["error"]<q["error"]
                and r["cpu"]<q["cpu"] and r["wall"]<q["wall"]]
        r["beats_native"]=" ".join(str(c) for c in sorted(beaten))
        clear=[c for c in beaten if r["runs"]>=3 and controls[c]["runs"]>=3 and
               r["cpu_max"]<controls[c]["cpu_min"] and r["wall_max"]<controls[c]["wall_min"]]
        r["separated_wins"]=" ".join(str(c) for c in sorted(clear))
    return rows


def check_full(samples):
    for r in samples:
        if r["pattern"]!="full":
            continue
        m={"name":("pod" if r["family"]==POD else "ae")+f"_p{r['patch']}_r{r['rank']}"}
        c=r["cells"]
        old=where(c,m)
        if (old/"q100.bin").is_file():
            actual=read(workdir(c,m,"full"),6,c)
            expected=read(old,6,c)
            r["original_relative_difference"]=float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))


def score(repeats=3,history=False):
    records=weights()
    runs=[(c,m,p,i) for i in range(repeats) for c,m,p in trials(records,i,history)]
    checked=[audit(*job) for job in runs]
    ref=read(where(512,None),6,512)
    samples=[dict(measure(512,None,ref),pattern="reference",rep=0)]
    for (c,m,pattern,i),w in zip(runs,checked):
        r=measure_output(w,c,m,ref)
        if m:
            r["fresh_reduced_fraction"]=r["reduced_fraction"]*r["patch_stages"]/(
                r["patch_stages"]+r.get("reused_stages",0))
        samples.append(dict(r,pattern=pattern,rep=i))
    check_full(samples)
    summary=summarize(samples)
    rows=comparisons(summary)
    REPORT.mkdir(parents=True,exist_ok=True)
    write_csv(REPORT/"sampled_runs.csv",samples)
    write_csv(REPORT/"sampled_all.csv",rows)
    for key,suffix in [("frontier","strict"),("with_native_frontier","frontier")]:
        write_csv(REPORT/f"sampled_{suffix}.csv",sorted((r for r in rows if r[key]),
                                                      key=lambda r:r["cpu"]))
    for name in (POD,AUTOENCODER):
        rr=[r for r in rows if r["family"]==name]
        print(name,len(rr),"runs with",sum(eligible(r) for r in rr),"eligible",
              sum(r["with_native_frontier"] for r in rr),"on the combined frontier")
        for r in rr:
            if r["beats_native"]:
                print(r["pattern"],r["cells"],r["patch"],r["rank"],r["error"],
                      r["cpu"],"beats",r["beats_native"],"separated",r["separated_wins"])
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats",type=int,choices=[1,3],default=3)
    parser.add_argument("--history",action="store_true")
    args=parser.parse_args()
    score(args.repeats,args.history)
