"""Accuracy-only control with the same stage limiter but no reduced patch updates."""
import json
import struct

from run_ot_pareto import write_csv
from run_transfer import NTHREADS, MODELS, TARGET, SEARCH, frozen, where
from score_transfer import REPORT, diagnostics, errors, map_grid
from transfer_cases import ROOT, initial, read, run


def check():
    models = frozen()
    pod = next(m for m in models if m["name"]=="pod_p4_r24")
    # Zero tolerance requests the identity space. Check the actual counters too.
    raw = (MODELS/(pod["name"]+".ot")).read_bytes()
    path = ROOT/"identity.ot"
    path.write_bytes(raw[:28]+struct.pack("<d",0.)+raw[36:])
    rows=[]
    for c in (*SEARCH,128):
        folder=run(*TARGET,c,c,NTHREADS,model=path)
        stats=json.loads((folder/"stats.json").read_text())
        if stats["bad_states"] or stats["patch_stages"]!=stats["enriched"]+stats["inadmissible"]:
            raise RuntimeError("Expected an admissible, entirely full-order rollout")
        rows.append((c,folder,stats))
    target=read(where(512,None),6,512)
    report=[]
    for c,folder,s in rows:
        q=read(folder,6,c)
        report.append(dict(cells=c,patch=4,limited=s["limited"],cycles=s["cycles"],
                           **diagnostics(q,initial(*TARGET,c),c),**errors(map_grid(q,3072),target)))
    REPORT.mkdir(parents=True,exist_ok=True)
    write_csv(REPORT/"transfer_limiter.csv",report)


if __name__=="__main__":
    check()
