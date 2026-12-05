"""Render the eight-vortex history solver with a matching final-output benchmark."""

import json
import numpy as np
from adaptive_movie import render
from adaptive_train import train_smooth
from local import Local
from scale_adaptive import layout
from vortex import ROOT, integrate


def main():
    # Prefer a fresh benchmark if present. Otherwise use the published measurements.
    path = ROOT / "local_results.json"
    if not path.exists():
        path = ROOT / "results" / path.name
    row = next(
        r
        for r in json.loads(path.read_text())
        if r["grid"] == 256 and r["vortices"] == 8
    )
    q = layout(256, True)
    model = Local(*train_smooth(), 256, cutoff=0.0025, tol=0.03)
    full = np.array([s[0] for s in integrate(q, row["steps"])])
    rom = model.solve(q, row["steps"], all_frames=True, history=True)[:, 0]
    frames = [
        dict(density=np.linalg.norm(y - x) / np.linalg.norm(x - 1))
        for x, y in zip(full, rom)
    ]
    np.testing.assert_allclose(
        frames[-1]["density"],
        row["final_errors"]["local_history"]["density"],
        atol=1e-7,
    )
    render(full, rom, model.ranks.reshape(len(full), 32, 32), row, frames)


if __name__ == "__main__":
    main()
