"""Independent C++ timings, with no predictor history or truth input to the solver."""
import json
import numpy as np

from run_adaptive import GROUPS, FAMILIES, ROOT, plan, score
from run_ot_pareto import write_csv
from report_magnetic import rms

CHECKS={"main":{44:["adaptive"],72:["learned","adaptive","uniform"],
                96:["best_local"],152:["best_local","learned","adaptive"]},
        "fresh":{70:["adaptive"],72:["learned"],94:["adaptive"],96:["learned"]}}


def check():
    raw=[]
    results=[]
    for group,table in CHECKS.items():
        tests,_,source=GROUPS[group]
        for m,modes in table.items():
            cached=json.loads((ROOT/group/f"m{m}.json").read_text())
            for f in FAMILIES:
                for mode in modes:
                    cfg=next(q for q in plan(m,group) if q["mode"]==mode and q["f"]==f)
                    pairs=[]
                    for i in tests:
                        expected=next(q for q in cached if q["case"]==i and q["mode"]==mode and q["f"]==f)
                        values=[]
                        for _ in range(3 if m<=96 else 1):
                            row,=score(i,m,[cfg],source,standalone=True)
                            for k in ("cycles","selection","status"):
                                assert row[k]==expected[k]
                            for k in ("error","magnetic","rho","pressure"):
                                np.testing.assert_allclose(row[k],expected[k],rtol=0,atol=1.e-12)
                            values.append(row["cpu"])
                        raw.append(dict(row,group=group,median=float(np.median(values)),samples=values))
                        pairs.append(raw[-1])
                    results.append(dict(group=group,mesh=m,family=cfg["family"],mode=mode,
                        patch=cfg["patch"],rank=cfg["rank"],budget=cfg["budget"],
                        cpu=sum(q["median"] for q in pairs),error=rms([q["error"] for q in pairs]),
                        magnetic=rms([q["magnetic"] for q in pairs])))
                    print(results[-1],flush=True)
                    write_csv(ROOT/"standalone.csv",raw)
                    write_csv(ROOT/"standalone_summary.csv",results)


if __name__=="__main__":
    check()
