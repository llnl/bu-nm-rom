"""Run and score the standalone t=1 executables. Python never supplies a time step or state."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from native_t1 import case
from ot_labels import AUTOENCODER, POD
from run_vortex_tiled import stats
from run_ot_pareto import summarize, write_csv

EXE = Path(".build/vortex/ot_online")


def invoke(package, index, frames, steps, extra=(), executable=EXE):
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)/"state.bin"
        cmd = [str(executable), str(package), str(index), str(frames), str(steps),
               str(out), *map(str, extra)]
        result = subprocess.run(cmd, capture_output=True, text=True,
                                env=dict(os.environ, VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
        if result.returncode not in (0, 2) or not result.stdout.startswith("RESULT "):
            raise RuntimeError(result.stderr+result.stdout)
        fields = result.stdout.split()
        row = dict(cpu=float(fields[1]), wall=float(fields[2]), setup=float(fields[3]),
                   time=float(fields[4]), steps=int(fields[5]), retries=int(fields[6]),
                   limited=int(fields[7]), fraction=float(fields[8]), path_min_density=float(fields[9]),
                   path_min_pressure=float(fields[10]), patch=int(fields[11]), macro_steps=int(fields[12]),
                   contractions=int(fields[13]), recovered=int(fields[14]),
                   status="ok" if not result.returncode else "failed")
        if result.returncode:
            row["reason"]=" ".join(fields[15:])
            return None, row
        if len(fields)>16:
            row.update(local_limited=int(fields[16]), local_fraction=float(fields[17]))
        p = row["patch"]
        state = np.fromfile(out, dtype="<f8").reshape(-1, 6, p, p)
        np.testing.assert_allclose(row["time"], frames*.01, atol=1e-12, rtol=0)
        return state, row


def score(root, index, base, tag, family, package, steps, extra, repeats, predictor=None):
    samples, walls = [], []
    for _ in range(repeats):
        q, row = invoke(root/"packages"/(package+".ot"), index, 100, steps, extra)
        row.update(name=tag, family=family, case=index, package=package, options=list(extra),
                   steps_per_output=steps)
        if q is None:
            row["cpu_until_failure"] = row.pop("cpu")
            return row, None
        samples.append(row["cpu"])
        walls.append(row["wall"])
    row.update(cpu=float(np.median(samples)), wall=float(np.median(walls)), samples=samples)
    ref = case(root, index)
    m = ref.model
    state = q.reshape(512//row["patch"], 512//row["patch"], 6, row["patch"], row["patch"])
    state = state.transpose(2, 0, 3, 1, 4).reshape(m.shape)
    truth = ref.frame(100)
    fields = stats(m, state, truth)
    drift = (state-ref.frame(0)).mean((0, 2, 3))
    row.update(fields, density_drift=float(drift[0]), energy_drift=float(drift[3]),
               speedup=base/row["cpu"])
    if not fields["admissible"] or row["max_div_b"] > 1e-7:
        row.update(status="failed", reason="Invalid final physical state")
    if predictor is not None:
        row["change_from_control"] = float(np.linalg.norm(state-predictor)/np.linalg.norm(truth))
    return row, state


def run(root, plan, stage, meshes, repeats, extend=False):
    native = json.loads((root/"native.json").read_text())
    base = {r["case"]:r["cpu"] for r in native if r["name"] == "Athena++ 512"}
    rows = []
    if extend:
        if stage not in ("matched", "hybrid"):
            raise ValueError("Only predictor mesh sweeps support --extend")
        rows = json.loads((root/f"{stage}.json").read_text())
        if {r["case"] for r in rows} != set(base) or any(r["options"][0] in meshes for r in rows):
            raise ValueError("Use the same cases and specify only new meshes")
    def record(row):
        rows.append(row)
        print(row["case"], row["name"], row["status"], row.get("relative_error"),
              row.get("cpu"), row.get("time"), flush=True)
        write_csv(root/f"{stage}.csv", rows)
        (root/f"{stage}.json").write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n")
    for i, cost in base.items():
        if stage in ("direct", "relaxed"):
            for package, cfg in json.loads(plan.read_text()).items():
                family = POD if cfg["network"] == "linear" else AUTOENCODER
                for mode, extra in [("guard", ()), ("contract", ("retract",))]:
                    if stage == "relaxed":
                        extra = ("retract-low" if extra else "guard-low",)
                        mode += "-low"
                    name = f'{family} p{cfg["patch"]} d{cfg["dimension"]} {mode}'
                    row, _ = score(root, i, cost, name, family, package, cfg["steps"], extra, repeats)
                    record(row)
        else:
            for mesh in meshes:
                control = None
                for label, net, stride in [("Predictor", "linear", 0),
                                           (POD,"linear",5),(AUTOENCODER,"silu2",5)]:
                    package = f"p16_r20_d32_{net}"
                    name = f"{label} + {mesh}" if stride else f"Predictor {mesh}"
                    cfl = .30 if stage == "matched" else .42
                    row, q = score(root, i, cost, name, label, package, 64,
                                   (mesh,stride,cfl,.5), repeats, control)
                    if not stride:
                        control = q
                    record(row)
    if stage == "matched":
        write_csv(root/"matched_pareto.csv", summarize(native+rows, list(base)))
    return rows


def report(root):
    rows = []
    for stage in ("native", "direct", "hybrid"):
        rows.extend(json.loads((root/f"{stage}.json").read_text()))
    if (root/"relaxed.json").exists():
        rows.extend(json.loads((root/"relaxed.json").read_text()))
    tests = sorted({r["case"] for r in rows})
    summary = summarize(rows, tests)
    write_csv(root/"measurements.csv", rows)
    write_csv(root/"pareto.csv", summary)
    if (root/"matched.json").exists():
        same_cfl = [r for r in rows if not r.get("macro_steps")]
        same_cfl.extend(json.loads((root/"matched.json").read_text()))
        write_csv(root/"matched_pareto.csv", summarize(same_cfl, tests))
    (root/"study.json").write_text(json.dumps(dict(tests=tests, measurements=rows,
        summary=summary), indent=2, allow_nan=False)+"\n")
    print((root/"pareto.csv").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["direct", "relaxed", "hybrid", "matched", "report"])
    ap.add_argument("--root", type=Path, default=Path("results/t1"))
    ap.add_argument("--plan", type=Path, default=Path("online.json"))
    ap.add_argument("--meshes", type=int, nargs="+", default=[76, 152, 288])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--extend", action="store_true", help="Add new meshes to an existing sweep")
    args = ap.parse_args()
    if args.stage == "report":
        report(args.root)
    else:
        if args.repeats < 1:
            ap.error("Expected at least one repeat")
        run(**vars(args))
