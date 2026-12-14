"""Refine the first parallel-strut contact bracket with independent continuations."""

import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
from finite import OUT, Specimen, advance


def refine(name, trial, source=None, model_factory=Specimen):
    source = OUT / "timing_replay" / name if source is None else source
    old = json.loads((source / "history.json").read_text())
    first = next(
        (
            k
            for k, row in enumerate(old["states"])
            if row["parallel_stencils_in_quarter"]
        ),
        None,
    )
    if first is None or first < 1:
        raise ValueError("The trajectory must bracket first contact")
    i = first - 1
    low, high = old["states"][i]["strain"], old["states"][first]["strain"]
    assert old["states"][i]["parallel_stencils_in_quarter"] == 0
    # Recover both the predictor and the actual plane multipliers from this
    # method's own last open state. Never initialize DD-FEM with a full-FEM field.
    old["states"] = old["states"][: i + 1]
    phases = old["phase_totals_s"]
    if "enriched_after" in phases and high <= phases["enriched_after"]:
        old["coordinates"] = phases["initial_coordinates"]
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        dest = Path(temp)
        for k in range(max(0, i - 1), i + 1):
            shutil.copyfile(source / f"u{k:03d}.npy", dest / f"u{k:03d}.npy")
        shutil.copyfile(source / f"dual{i:03d}.npy", dest / "dual.npy")
        (dest / "history.json").write_text(json.dumps(old))
        strains = np.linspace(
            low, high, 1 + int(np.ceil((high - low) / 0.00125 - 1e-10))
        )
        for _ in advance(
            old["pitches"],
            dest,
            trial,
            strains,
            resume=True,
            model_factory=model_factory,
        ):
            data = json.loads((dest / "history.json").read_text())
            if data["states"][-1]["parallel_stencils_in_quarter"]:
                break
        rows = data["states"][i:]
        assert rows[-1]["parallel_stencils_in_quarter"] > 0
        return dict(bracket=[rows[-2]["strain"], rows[-1]["strain"]], states=rows)
