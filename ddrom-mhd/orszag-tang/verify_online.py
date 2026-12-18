"""Check the standalone C++ solver against saved Python trajectories and full Athena++."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from ddom_ot import OTDDFOMModel
from export_online import export
from vortex import catalog, initialize
from ot_hyper import Config, HyperROM, load_trial
from run_vortex_tiled import stats
from run_ot_hyper import case_at
from run_online import EXE, invoke
from run_ot_pareto import write_csv


def symmetry(n, index, executable):
    m = OTDDFOMModel(n, n, vortex=True)
    q = initialize(m, catalog()[index])
    dt = .05/n
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)/"state"
        subprocess.run([executable, "--check-symmetry", str(index), str(n), str(dt), out],
                       check=True)
        actual = np.fromfile(out, dtype="<f8").reshape(m.shape)
    truth = m.step(q, dt)
    np.testing.assert_allclose(actual, truth, rtol=1.e-12, atol=1.e-12)
    return float(np.linalg.norm(actual-truth)/np.linalg.norm(truth))


def check(root, executable=EXE):
    rows = []
    for folder, models in [("short", "models"), ("medium", "extended")]:
        source = root/"hyper"/folder
        directory = root/"hyper"/models
        study = json.loads((source/"study.json").read_text())
        for row in study["measurements"]:
            if row["family"] == "Athena++" or row["status"] != "ok":
                continue
            name, i = row["name"], row["case"]
            with np.load(source/f"{name}_{i:03d}.npz", allow_pickle=False) as f:
                cfg = Config(**json.loads(f["config"].item()))
                coords = f["z"][-1]
            case = case_at(root, i, cfg.patch)
            m = case.model
            py = HyperROM(m, case.frame(0), cfg, *load_trial(directory, cfg, i))
            expected = py.decode(coords)
            with tempfile.TemporaryDirectory() as temp:
                package = Path(temp)/"model.ot"
                export(package, cfg, directory)
                state, info = invoke(package, i, study["frames"], cfg.steps, executable=executable)
            if info["status"] != "ok" or info["steps"] != row["steps"]:
                raise ValueError(f"Different step sequence for {name} case {i}")
            error = np.linalg.norm(state-expected)/np.linalg.norm(expected)
            fields = stats(m, state, case.frame(study["frames"]))
            if not error < 1.e-7 or not fields["admissible"]:
                raise ValueError(f"Mismatch for {name} case {i} at {folder}, relative norm {error}")
            rows.append(dict(name=name, case=i, horizon=row["time"], cpp_vs_python=error,
                             max_abs_error=float(abs(state-expected).max()), **fields))
            write_csv(root/"t1/verification.csv", rows)
        subset = [r for r in rows if r["horizon"] == study["frames"]*.01]
        print(folder, len(subset), max(r["cpp_vs_python"] for r in subset), flush=True)
    errors = [{"n": n, "case": i, "relative_error": symmetry(n, i, executable)}
              for i in [24, 79] for n in [32, 76, 152, 288]]
    write_csv(root/"t1/symmetry.csv", errors)
    print("Symmetry maximum", max(r["relative_error"] for r in errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--executable", type=Path, default=EXE)
    check(**vars(parser.parse_args()))
