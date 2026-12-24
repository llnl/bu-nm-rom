"""Reproduce the four fixed Kelvin–Helmholtz configurations on one machine."""

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

from score import timing_environment


HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
CONFIGURATIONS = {
    "fine_fem": ["--n", "128", "--dt", "0.0002"],
    "coarse_fem": ["--n", "72", "--dt", "0.0004"],
    "pod": ["--basis", str(FIXTURES / "basis.npz"), "--rank", "40",
            "--dt", str(.05 / 96), "--stride", "3"],
    "autoencoder": ["--model", str(FIXTURES / "model.npz"),
                    "--dt", str(.05 / 96), "--stride", "3"],
}


def run_trial(root, width, horizon):
    trial = {}
    outputs = ["--velocity-only"] if width == 8 else []
    for family, options in CONFIGURATIONS.items():
        folder = root / family
        subprocess.run([
            sys.executable, str(HERE / "solve.py"), "--family", family, "--output", str(folder),
            "--width", str(width), "--T", str(horizon), *outputs, *options,
        ], check=True)
        trial[family] = {
            "summary": json.loads((folder / "summary.json").read_text(encoding="utf-8")),
            "protocol": json.loads((folder / "protocol.json").read_text(encoding="utf-8")),
        }
    return trial


def run(output, width, horizon, repeats):
    output.mkdir(parents=True)
    first = output / "trial-01"
    trials = [run_trial(first, width, horizon)]
    for _ in range(1, repeats):
        with TemporaryDirectory(prefix="repeat-", dir=output) as scratch:
            trials.append(run_trial(Path(scratch), width, horizon))
    environments = [timing_environment(record["protocol"])
                    for trial in trials for record in trial.values()]
    if any(environment != environments[0] for environment in environments):
        raise ValueError("Timing environments differ across runs")
    score_command = [sys.executable, str(HERE / "score.py"), "--reference", str(first / "fine_fem"),
                     "--output", str(output / "scores.json")]
    for family in CONFIGURATIONS:
        if family != "fine_fem":
            score_command.extend(["--candidate", str(first / family)])
    subprocess.run(score_command, check=True)

    timings = {}
    for family in CONFIGURATIONS:
        values = [trial[family]["summary"]["online_seconds"] for trial in trials]
        timings[family] = {"online_seconds": values, "median_online_seconds": median(values),
                           "minimum_online_seconds": min(values), "maximum_online_seconds": max(values)}
    reference = timings["fine_fem"]["median_online_seconds"]
    for timing in timings.values():
        timing["speedup_vs_fine_fem"] = reference / timing["median_online_seconds"]
    results = {"domain_rows_columns": [1, width], "T": horizon, "repeats": repeats,
               "timing_environment": environments[0], "timings": timings, "trials": trials}
    (output / "timings.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", required=True, type=int, choices=(4, 8))
    parser.add_argument("--T", type=float, default=6.)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not 0.05 <= args.T < float("inf") or abs(args.T / .05 - round(args.T / .05)) > 1e-9:
        parser.error("--T must be a positive multiple of .05")
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    run(args.output, args.width, args.T, args.repeats)


if __name__ == "__main__":
    main()
