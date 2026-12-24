"""Repeat a fine FEM, coarse FEM, POD, or autoencoder configuration from the results ledger."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

from score import timing_environment
from solve import timing_schedule


HERE = Path(__file__).resolve().parent
CONFIGURATIONS = HERE / "results/repeat_configurations.json"


def command(python, output, width, solve_for, save_dt, velocity_only, case):
    args = [python, str(HERE / "solve.py"), "--output", str(output), "--width", str(width),
            "--family", case["family"], "--T", str(solve_for), "--dt", str(case["dt"]),
            "--stride", str(case["stride"]), "--save-dt", str(save_dt)]
    if velocity_only:
        args.append("--velocity-only")
    if case["family"] == "pod":
        args.extend(["--basis", str(HERE / case["artifact"]), "--rank", str(case["learned_coordinates"])])
    elif case["family"] == "autoencoder":
        args.extend(["--model", str(HERE / case["artifact"])])
    else:
        args.extend(["--n", str(case["n"])])
    return args


def run(args, case, save_dt, velocity_only):
    args.output.mkdir(parents=True)
    records = []
    for number in range(1, args.repeats + 1):
        temporary = TemporaryDirectory(dir=args.output) if number > 1 else nullcontext(args.output)
        with temporary as directory:
            output = Path(directory) / f"trial-{number:02d}"
            subprocess.run(command(sys.executable, output, args.width, args.T, save_dt, velocity_only, case),
                           check=True)
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            protocol = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
            records.append({"summary": summary, "protocol": protocol})
    environments = [timing_environment(record["protocol"]) for record in records]
    if any(value != environments[0] for value in environments):
        raise ValueError("The timing environment changed between repeats")
    seconds = [record["summary"]["online_seconds"] for record in records]
    report = {"case": args.case, "domain_rows_columns": [1, args.width], "T": args.T,
              "online_seconds": seconds, "median_online_seconds": median(seconds),
              "minimum_online_seconds": min(seconds), "maximum_online_seconds": max(seconds),
              "trials": records}
    (args.output / "timings.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--width", required=True, type=int, choices=(4, 8))
    parser.add_argument("--T", type=float, default=6.)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or args.output.exists():
        parser.error("Supply positive repeats and choose a fresh output directory")
    configuration = json.loads(CONFIGURATIONS.read_text(encoding="utf-8"))
    domain = configuration["domains"][f"1x{args.width}"]
    cases = {"fine_fem": domain["reference"], **domain["cases"]}
    if args.case not in cases:
        parser.error(f"Unknown case {args.case!r}; choose from {', '.join(cases)}")
    case = cases[args.case]
    try:
        timing_schedule(argparse.Namespace(T=args.T, dt=case["dt"], stride=case["stride"],
                                           save_dt=configuration["save_dt"]))
    except ValueError as error:
        parser.error(str(error))
    run(args, case, configuration["save_dt"], domain["velocity_only"])


if __name__ == "__main__":
    main()
