"""Audit terminal states, the training split, cost accounting and ablations."""
import argparse
import json
from pathlib import Path

import numpy as np

from discrepancy_data import CLOSURE, ROOT, TEST, TRAIN, VALID
from ot_labels import POD,AUTOENCODER
from run_discrepancy import NATIVE, name
from run_ot_pareto import summarize, write_csv


def audit(root, cfl):
    out = root/f"matched_{cfl:g}"
    study = json.loads((out/"study.json").read_text())
    rows = [q for q in study["measurements"] if "mesh" in q]
    summary = {a["name"]:a for a in study["summary"]}
    results, checks = [], []
    original = json.loads((NATIVE/("matched.json" if cfl==.3 else "hybrid.json")).read_text())
    direct = {(r["mesh"],r["case"],r["name"]):r
              for file in (root/f"c{cfl:g}").glob("*.json") for r in [json.loads(file.read_text())]}
    assert set(CLOSURE).isdisjoint(VALID+TEST) and set(VALID).isdisjoint(TEST)
    for m in sorted({r["mesh"] for r in rows}):
        meta = json.loads((root/"packages"/f"m{m}.closure.json").read_text())
        assert tuple(meta["train"])==CLOSURE and tuple(meta["valid"])==VALID
        for net in ("linear","silu2"):
            fit = json.loads((root/"packages"/f"m{m}_{net}.json").read_text())["training"]
            assert tuple(fit["train"])==TRAIN and fit["target"]["mesh"]==m
        ctrl = summary[name("Predictor","control",m)]
        for i in TEST:
            batch = [r for r in rows if r["mesh"]==m and r["case"]==i]
            assert len(batch)==9 and len({r["name"] for r in batch})==9
            base = next(q for q in batch if q["mode"]=="control")
            for old in original:
                if old["case"]==i and old["name"]==base["name"]:
                    np.testing.assert_allclose(old["relative_error"],base["relative_error"],atol=1e-13,rtol=0)
                    assert old["macro_steps"]==base["macro_steps"]
            for q in batch:
                assert q["time"]==1. and q["status"]=="ok" and q["admissible"]
                assert min(q["path_min_pressure"],q["path_min_density"])>0
                assert q["max_div_b"]<1.e-7
                assert q["macro_steps"]==base["macro_steps"] and q["macro"]==base["macro"]
                np.testing.assert_allclose(np.array(q["macro"])+q["other"],q["samples"],rtol=0,atol=1e-12)
                np.testing.assert_allclose(np.median(q["samples"]),q["cpu"])
                key = m,i,q["name"]
                if key in direct:
                    np.testing.assert_allclose(direct[key]["relative_error"],q["relative_error"],rtol=0,atol=1.e-12)
                if q["mode"]=="prior":
                    for k in ("energy_drift","density_drift","error_Bx","error_By"):
                        np.testing.assert_allclose(q[k],base[k],atol=1e-12,rtol=0)
                checks.append(dict(case=i,name=q["name"],cpu=q["cpu"],reference_cpu=base["cpu"],
                                   error=q["relative_error"],reference_error=base["relative_error"],
                                   gain_pp=100*(base["relative_error"]-q["relative_error"]),
                                   standalone_equal=q.get("verified",False)))
        for f in (POD,AUTOENCODER):
            coupled,prior,fast,full = (summary[name(f,s,m)] for s in ("coupled","prior","fast","augmented"))
            results.append(dict(mesh=m,family=f,control=ctrl["error"],coupled=coupled["error"],
                                local_only=prior["error"],four_updates=fast["error"],twenty_updates=full["error"],
                                four_gain_pp=fast["delta_pp"],coupled_gain_pp=coupled["delta_pp"],
                                versus_local_pp=100*(prior["error"]-fast["error"]),
                                relative_gain=1-fast["error"]/ctrl["error"],overhead_percent=fast["overhead"],
                                cpu=fast["cpu"],speedup=fast["speedup"]))
    write_csv(out/"ablation.csv",results)
    write_csv(out/"checks.csv",checks)
    independent = root/f"independent_{cfl:g}"
    if independent.exists():
        launches = [json.loads(f.read_text()) for f in sorted(independent.glob("*.json"))]
        for q in launches:
            ref = next(r for r in rows if r["name"]==q["name"] and r["case"]==q["case"])
            np.testing.assert_allclose(q["relative_error"],ref["relative_error"],atol=1e-12,rtol=0)
            assert ref["macro_steps"]==q["macro_steps"] and q["status"]=="ok"
        comparison = summarize(launches,TEST)
        assert 2*len(comparison)==len(launches)
        write_csv(independent/"summary.csv",comparison)
    print(cfl,len(checks),"forecasts,",sum(r["standalone_equal"] for r in checks),"standalone matches")
    print("Minimum density and pressure, maximum divergence",
          min(q["path_min_density"] for q in rows),min(q["path_min_pressure"] for q in rows),
          max(q["max_div_b"] for q in rows))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=ROOT)
    ap.add_argument("--cfl",type=float,default=.30)
    audit(**vars(ap.parse_args()))
