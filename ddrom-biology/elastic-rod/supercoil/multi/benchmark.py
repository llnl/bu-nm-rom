"""Five alternating runs. Compile and initialize outside the online timer."""

import json
from pathlib import Path
import numpy as np
from run import run

KEYS = ("fused_full", "full", "fused_sampled", "sampled")


def benchmark():
    results = {k: [] for k in KEYS}
    for i in range(5):
        for key in KEYS[:: (-1) ** i]:
            run(key)
            with np.load(key + ".npz") as z:
                results[key].append(float(z["seconds"]))
                print("fallbacks", key, int(z["fallbacks"]), flush=True)
    Path("timing.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    benchmark()
