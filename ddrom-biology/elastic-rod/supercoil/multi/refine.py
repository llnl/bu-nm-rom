"""Re-equilibrate selected states with twice the contact-site density on each arm."""

import json
from pathlib import Path
import numpy as np
import multi
from verify import zones, distance
from run import TURNS


def main():
    results = []
    multi.STRIDE = 8
    multi.STIFF /= 4
    for key in ["full", "sampled"]:
        m, _ = multi.start(key == "sampled")
        z = np.load(key + ".npz")
        for a in (1.5, 1.6, 2.0):
            k = np.where(TURNS == a)[0][0]
            q, x, p, f, t, res, it = multi.solve(m, z["q"][k], a)
            ref = np.zeros_like(x)
            ref[:, 0] = np.arange(len(x)) * multi.DS
            row = dict(
                model=key,
                turn=a,
                zones=zones(p, f),
                gap=distance(x) - multi.D,
                relative_displacement_change=np.linalg.norm(x - z["x"][k])
                / np.linalg.norm(z["x"][k] - ref),
                relative_load_change=abs(f.sum() / z["reaction"][k] - 1),
            )
            print(row, flush=True)
            assert row["gap"] > 0 and len(row["zones"]) == (2 if a < 2 else 1)
            results.append(row)
    Path("refinement.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
