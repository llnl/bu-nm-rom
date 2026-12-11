"""Alternate full, fixed, 12-mode control and adaptive solves."""

import json
from pathlib import Path
import numpy as np
import adaptive
import run


def main():
    times = {k: [] for k in ("full", "sampled", "control", "prior", "adaptive")}
    for repeat in range(5):
        for key in list(times)[:: (-1) ** repeat]:
            if key in ("full", "sampled"):
                run.run(key)
            else:
                adaptive.run(12 if key == "control" else 6, fast=key != "prior")
            with np.load(key + ".npz") as z:
                times[key].append(float(z["seconds"]))
                print("timed", key, z["seconds"], z["fallbacks"], flush=True)
    Path("rank_times.json").write_text(json.dumps(times, indent=2) + "\n")


if __name__ == "__main__":
    main()
