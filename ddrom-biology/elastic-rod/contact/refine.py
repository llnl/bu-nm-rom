"""Repeat the full-order cycle on twice as many angle elements per patch."""

import json
from pathlib import Path

import numpy as np

import contact
import rod
import setup_rod
from cycle import PEAK, trajectory


def main():
    data = np.load("cycle.npz")
    stats = json.loads(Path("cycle.json").read_text())
    old_n, old_ds = rod.N, rod.DS
    try:
        rod.N = old_n * 2
        setup_rod.DS = contact.DS = rod.DS = old_ds / 2
        fine = setup_rod.model(False)
        x, _, info = trajectory(fine)
    finally:
        rod.N = old_n
        setup_rod.DS = contact.DS = rod.DS = old_ds
    ref = x[PEAK, ::2]
    coarse = data["full"][PEAK]
    coarse_force = stats["full"]["steps"][PEAK]["reaction"]
    refined_force = info["steps"][PEAK]["reaction"]
    result = dict(
        elements=len(x[0]) - 1,
        displacement_change=float(
            np.linalg.norm(coarse - ref) / np.linalg.norm(ref - data["rest"])
        ),
        reaction_change=abs(coarse_force / refined_force - 1),
        reaction=refined_force,
        active=[j + 1 for j, row in enumerate(info["steps"]) if row["reaction"] > 1e-8],
    )
    print(result)
    Path("refinement.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
