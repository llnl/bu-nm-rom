"""Replay and score the fourth 4 × 1 RMI campaign from a clean example checkout."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "benchmark"
PLAN = BUNDLE / "campaign4.json"
SEAL = "28f256773fcd4af74cdc1922b4e7f323624f1275c32ff1f80835a9a5708b85da"


def digest(path):
    with path.open("rb") as fp:
        return file_digest(fp, "sha256").hexdigest()


def prepare(temp):
    """Materialize only locked runtime files. Preserve all native relative include paths."""
    if digest(PLAN) != SEAL:
        raise ValueError("Changed fourth-case manifest")
    plan = json.loads(PLAN.read_text())
    if digest(HERE / "benchmark.py") != plan["benchmark_entry_sha256"]:
        raise ValueError("Changed benchmark entry point")
    for name, expected in plan["packaged_sha256"].items():
        src = (BUNDLE / name).resolve()
        if not src.is_relative_to(BUNDLE) or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid package path {name}")
        if digest(src) != expected:
            raise ValueError(f"Modified input {name}")
        data = src.read_bytes()
        if name in plan["restore_trailing"]:
            lines = data.splitlines(keepends=True)
            for index, spaces in plan["restore_trailing"][name].items():
                if spaces.strip() or not lines[int(index)].endswith(b"\n"):
                    raise ValueError(f"Invalid whitespace restoration in {name}")
                lines[int(index)] = lines[int(index)][:-1] + spaces.encode("ascii") + b"\n"
            data = b"".join(lines)
        out = temp / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        if digest(out) != plan["sources"][name]:
            raise ValueError(f"Restored source hash mismatch in {name}")
    cases = {m["id"] for m in plan["methods"]}
    coarse = {f"dg-{n}x{n // 4}" for n in plan["coarse_meshes"]}
    expected = cases | coarse | {"fine"}
    if len(cases) != 104 or len(coarse) != 10 or len(plan["metrics"]) != 6:
        raise ValueError("Incomplete case inventory")
    if len(plan["timing_rounds"]) != 3 or any(
        set(batch) != expected or len(batch) != len(expected) for batch in plan["timing_rounds"]
    ):
        raise ValueError("Changed timing schedule")
    for key, orders in plan["endpoint_pair_orders"].items():
        if key not in cases or len(orders) != 30 or any(sorted(pair) != sorted([key, "dg-96x24"]) for pair in orders):
            raise ValueError(f"Invalid endpoint schedule for {key}")
    for method in plan["methods"]:
        for mode in ("production", "diagnostic"):
            impl = method[mode]
            if not {impl["driver"], impl["source"]}.issubset(method["input_files"]):
                raise ValueError(f"Incomplete file list for {method['id']}")
        for file in method["input_files"]:
            if file not in plan["sources"]:
                raise ValueError(f"Missing input {file}")
    for model in plan["models"].values():
        if digest(temp / model["path"] / "model.npz") != model["model_sha256"]:
            raise ValueError("Invalid tile checkpoint")
    for name in plan["sources"]:
        path = temp / name
        if path.suffix not in (".c", ".h"):
            continue
        for header in re.findall(r'^\s*#\s*include\s*"([^"]+)"', path.read_text(), re.M):
            rel = (path.parent / header).resolve().relative_to(temp)
            if rel.as_posix() not in plan["sources"]:
                raise ValueError(f"Unlisted header {rel}")
    print(f"Verified {len(plan['sources'])} inputs for 104 reduced cases, ten coarse grids and fine DG.",
          flush=True)
    return plan


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("verify", "sweep", "time", "score", "pairs"))
    cli.add_argument("--output", type=Path)
    cli.add_argument("--case", help="One predeclared endpoint method for 30 fresh paired measurements")
    args = cli.parse_args()
    with TemporaryDirectory(prefix="rmi-fourth-") as work:
        temp = Path(work).resolve()
        spec = prepare(temp)
        if args.mode == "verify":
            print("Available endpoint IDs", *spec["endpoint_pair_orders"], sep="\n")
            return
        if args.output is None:
            cli.error("Supply --output for a campaign directory")
        if args.mode == "pairs" and args.case not in spec["endpoint_pair_orders"]:
            cli.error("Select a frozen endpoint with --case")
        if args.mode != "pairs" and args.case:
            cli.error("--case applies only to pairs")
        base = args.output.resolve()
        if args.mode in ("sweep", "time"):
            base.mkdir(parents=True, exist_ok=False)
            (base / "lock.json").write_bytes(PLAN.read_bytes())
            (base / "lock.sha256").write_text(SEAL + "  lock.json\n")
        if digest(base / "lock.json") != SEAL:
            raise ValueError("Output belongs to a different campaign")

        # Use the established benchmark's path ordering and numerical thread limits.
        public = runpy.run_path(str(HERE / "benchmark.py"))
        env = dict(os.environ)
        env.pop("RMI_ENDPOINT", None)
        env.update(dict.fromkeys(public["THREAD_LIMITS"], "1"))
        env.update(PYTHONPATH=os.pathsep.join(str(temp / m) for m in public["MODULES"]),
                   PYTHONNOUSERSITE="1", RMI_FOURTH_SHA256=SEAL)

        def run(script, *extra):
            command = [sys.executable, "-B", str(temp / "fourth" / script), str(base), *extra]
            subprocess.run(command, cwd=temp, env=env, check=True)

        if args.mode in ("sweep", "time"):
            run("run_holdout.py")
        if args.mode in ("sweep", "score"):
            run("score_holdout.py")
            result = json.loads((base / "report/verified.json").read_text())
            if not result["fully_covered_by_median"]:
                raise SystemExit("No family strictly dominates every competitive coarse point by median.")
        if args.mode == "pairs":
            if not (base / "report/verified.json").is_file():
                raise ValueError("Score the primary campaign before requesting paired timings")
            env["RMI_ENDPOINT"] = args.case
            run("run_holdout.py", "--phase", "endpoint")
            run("score_holdout.py", "--endpoint-only", "--report", str(base / f"{args.case}-pairs.json"))


if __name__ == "__main__":
    main()
