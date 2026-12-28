"""Fit phase-band displacement and mixed width on independent RMI donors."""

from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
RUNS = HERE.parents[2]
FAN = RUNS / "rmi_pr_preflight/decoder_followup/reduced"
DONORS = RUNS / "rmi_dg_fine_20261225/donors"
sys.path.insert(0, str(FAN))
from train_fan import wave

COUNTS = (3, 4, 6, 12)
KNOTS = np.arange(27, dtype=float) / 10


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    manifest = DONORS / "manifest.json"
    parents = json.loads(manifest.read_text())["parents"]
    positions, widths = [], []
    profiles = {k: [] for k in COUNTS}
    verified = {}
    for parent in parents:
        if parent["split"] != "train":
            continue
        cfg = parent["config"]
        archive = DONORS / parent["path"]
        verified[parent["id"]] = digest(archive)
        assert verified[parent["id"]] == parent["trajectory_sha256"]
        with np.load(archive, allow_pickle=False) as inputs:
            q = inputs["states"][:, :96]
            times = inputs["times"]
        y = q[..., 4] / q[..., 0]
        del q
        origin = (1-y).sum(axis=2, dtype=float)/192
        origin -= origin.mean(axis=1)[:, None]
        mixed = (y >= .05) & (y <= .95)
        local_width = mixed.sum(axis=2)
        theta = (2*np.pi*(np.arange(96)+.5)/96 + cfg["phase"] + np.pi) % (2*np.pi) - np.pi
        S, _, _, _, _, U, _, _, _ = wave(cfg)
        lag = (cfg["interface_x"]-cfg["shock_x"])/S
        x = U*(times-lag)
        select = x >= 0.
        positions.extend(x[select])
        widths.extend(local_width[select].mean(axis=1))
        for n in COUNTS:
            b = np.minimum((np.abs(theta)/np.pi*n).astype(int), n-1)
            trace = np.column_stack([origin[:, b == j].mean(axis=1) for j in range(n)])
            trace -= trace.mean(axis=1)[:, None]
            profiles[n].extend(trace[select]/cfg["amplitude"])
    x = np.asarray(positions)
    weights = np.exp(-.5*((KNOTS[:, None]-x[None, :])/.12)**2)
    weights /= weights.sum(axis=1)[:, None]
    result = dict(parents=verified, manifest_sha256=digest(manifest), source_sha256=digest(Path(__file__)),
                  wave_source_sha256=digest(FAN/"train_fan.py"), samples=len(x), max_train_coord=float(x.max()),
                  knots=KNOTS.tolist(), donor_mixed_total_width=(weights@widths).tolist(),
                  phase_profiles={str(n):(weights@profiles[n]).tolist() for n in COUNTS})
    target = HERE/"trained.json"
    with target.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
