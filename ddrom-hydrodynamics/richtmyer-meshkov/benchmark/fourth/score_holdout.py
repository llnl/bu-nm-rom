"""Audit hold-out replays, score six errors, and verify the full coarse Pareto gate."""

import argparse
import csv
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import mkdtemp
from unittest.mock import patch as override

import numpy as np
from threadpoolctl import threadpool_limits

from holdout_plan import METRICS, ROOT, dump, locked, read, sha
from run_holdout import HASH_FIELDS, THREADS, archive_fields, legacy, matched_config, one_call


FAMILIES = ("pod", "autoencoder")


def measure(base, i, key):
    path = base / "rounds" / f"{i:03}" / key / "measurement.json"
    result = read(path)
    if result["lock_sha256"] != sha(base / "lock.json"):
        raise ValueError(f"Measurement belongs to a different lock: {path}")
    return result


def repeated(base, spec, key):
    records = [measure(base, i, key) for i, _ in enumerate(spec["timing_rounds"], 1)]
    if any(record[k] != records[0][k] for record in records[1:] for k in HASH_FIELDS):
        raise ValueError(f"Timed outputs diverged among repeats in {key}")
    if len({record["pid"] for record in records}) != len(records):
        raise ValueError(f"Measurements did not use fresh Python processes in {key}")
    for i, (batch, record) in enumerate(zip(spec["timing_rounds"], records, strict=True), 1):
        if record["launch_order"] != 1 + batch.index(key) or record["round_or_pair"] != i:
            raise ValueError(f"Recorded order differs from the frozen schedule in {key} round {i}")
    return records


def verify_evidence(base, key, result):
    path = base / "rounds" / "001" / key / "stage_evidence.npz"
    first = measure(base, 1, key)
    if sha(path) != first["stage_evidence_sha256"]:
        raise ValueError(f"Saved online evidence changed in {key}")
    with np.load(path, allow_pickle=False) as input_:
        arrays = ("time_steps", "conservation_residual", "history")
        for name, field in zip(arrays, ("steps_sha256", "budget_sha256", "history_sha256"), strict=True):
            expected = result[field]
            if expected is not None and legacy.digest(input_[name]) != expected:
                raise ValueError(f"Mismatch in saved stage evidence {key}/{name}")


def make_reference(base, spec):
    source = base / "rounds" / "001" / "fine"
    out = base / "scoring" / "reference"
    first = measure(base, 1, "fine")
    records = repeated(base, spec, "fine")
    timings = [record["seconds"] for record in records]
    verify_evidence(base, "fine", first)
    if sha(source / "trajectory.npz") != first["trajectory_sha256"]:
        raise ValueError("Held-out fine trajectory file changed")
    out.mkdir(parents=True, exist_ok=True)
    field = out / "trajectory.npz"
    if field.is_symlink():
        if field.resolve() != (source / "trajectory.npz").resolve():
            raise ValueError("Fine reference link differs from the timed storage")
    else:
        field.symlink_to(os.path.relpath(source / "trajectory.npz", out))
    summary = dict(config=spec["config"], family="fine-dg", trajectory_sha256=first["trajectory_sha256"],
                   wall_seconds=median(timings), timing_samples_seconds=timings, state_sha256=first["state_sha256"])
    summary_path = out / "summary.json"
    if summary_path.exists():
        if read(summary_path) != summary:
            raise ValueError("Fine reference receipt differs from timed measurements")
    else:
        dump(summary_path, summary)
    fold_path = out / "persistent-fold.json"
    if not fold_path.exists():
        with np.load(field, allow_pickle=False) as archive:
            states, times = archive["states"], archive["times"]
        cfg, _ = matched_config(spec, "fine")
        dump(fold_path, legacy.fold_check.persistent_report(states, cfg, times, out))
    elif read(fold_path)["reference_trajectory_sha256"] != first["trajectory_sha256"]:
        raise ValueError("Fine reference fold evidence belongs to a different trajectory")
    return out


def score_case(base, spec, key, out):
    cfg, entry = matched_config(spec, key)
    reference = base / "scoring" / "reference"
    records = repeated(base, spec, key)
    times_seconds = [row["seconds"] for row in records]
    first = records[0]
    diagnostic_match = True
    diagnostic = None
    issues = []
    if entry is not None:
        try:
            diagnostic, states, times, *_ = one_call(spec, key, reference, check=True)
            diagnostic_match = all(diagnostic[k] == first[k] for k in HASH_FIELDS)
        except FloatingPointError as error:
            diagnostic_match = False
            issues.append(str(error))
        if diagnostic_match:
            compact = diagnostic
        else:
            issues.append("Diagnostic replay differs from timed output")
            compact, states, times, *_ = one_call(spec, key, reference)
    else:
        compact, states, times, *_ = one_call(spec, key, reference)
    if any(compact[k] != first[k] for k in HASH_FIELDS):
        raise ValueError(f"Scored trajectory differs from timed production results in {key}")
    verify_evidence(base, key, first)
    if not all(legacy.valid(record["physics"]) for record in (*records, compact)):
        issues.append("Saved fields fail admissibility")
    if entry is not None:
        audits = [*records, *([diagnostic] if diagnostic else [])]
        if any(a["receipt"]["cfl_maxerr"] > 0 or a["receipt"].get("retries", 0) > 0 for a in audits):
            issues.append("Positive diagnostic wave-speed deficit or rejected time steps")
        s = first["receipt"]
        if s.get("active_stage_maps", s.get("active", s["visited_tiles"] - s["skipped_tiles"])) <= 0:
            issues.append("Frozen learned map has no active stage updates")

    family = entry["family"] if entry else "coarse"
    summary = dict(family=family, config=compact["config"], wall_seconds=median(times_seconds),
                   timing_samples_seconds=times_seconds)
    ref_summary = read(reference / "summary.json")
    with np.load(reference / "trajectory.npz", allow_pickle=False) as arrays:
        ref = ref_summary, arrays["times"], arrays["states"]

    def load_score(path):
        if path == reference:
            return ref
        if path == out:
            return summary, times, states
        raise ValueError(f"Unreviewed score path {path}")

    with override.object(legacy.score, "load_trajectory", load_score):
        scored = legacy.score.score(out, reference)
    if set(scored["error_percent"]) != set(METRICS):
        raise ValueError(f"Incomplete field scores in {key}")
    del ref
    reference_fold = read(reference / "persistent-fold.json")
    mask = np.zeros((len(times), ref_summary["config"]["ny"]), dtype=bool)
    for frame, rows in enumerate(reference_fold["persistent_row_indices_by_time"]):
        mask[frame, rows] = True
    with override.object(legacy.fold_check, "reference_masks", return_value=(
        mask, reference_fold["terminal_persistent_branches"]
    )):
        fold = legacy.fold_check.persistent_report(states, cfg, times, reference)
    result = dict(id=key, method=family, seconds=summary["wall_seconds"], min_seconds=min(times_seconds),
                  max_seconds=max(times_seconds), t1=times_seconds[0], t2=times_seconds[1], t3=times_seconds[2],
                  speedup=scored["speedup"], state_sha256=first["state_sha256"], eligible=not issues,
                  exclusions=" | ".join(issues), persistent_mask_match=fold["persistent_masks_identical"],
                  terminal_cells_match=fold["terminal_branch_cells_identical"],
                  fold_iou=fold["space_time_y_intersection_over_union"], **scored["error_percent"])
    if entry is not None and entry["archive"]:
        archive_fields(out, result, states, times, spec["byte_budget"], base)
    dump(out / "score.json", scored)
    dump(out / "fold.json", fold)
    if diagnostic:
        dump(out / "diagnostic.json", diagnostic)
    dump(out / "result.json", result)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def endpoint(base, spec):
    reports = {}
    lock_digest = sha(base / "lock.json")
    for case, all_orders in spec["endpoint_pair_orders"].items():
        records = []
        pids = set()
        baselines = {name: measure(base, 1, name) for name in (case, "dg-96x24")}
        for i, order in enumerate(all_orders, 1):
            batch = {}
            for position, name in enumerate(order, 1):
                path = base / "endpoint" / case / f"{i:03}" / name / "measurement.json"
                row = read(path)
                if (row["launch_order"] != position or row["round_or_pair"] != i
                        or row["lock_sha256"] != lock_digest or row["pid"] in pids
                        or any(row[k] != baselines[name][k] for k in HASH_FIELDS)):
                    raise ValueError(f"Endpoint record invalid: {path}")
                pids.add(row["pid"])
                batch[name] = row["seconds"]
            records.append({"pair": i, "first": order[0], **batch, "delta": batch["dg-96x24"]-batch[case]})
        delta = sorted(record["delta"] for record in records)
        n = len(delta)
        # Equal-tail exact sign interval for the paired median with the locked 30-pair schedule.
        lo, hi = delta[9], delta[20]
        coverage = 1 - 2 * sum(math.comb(n, j) for j in range(10)) / 2**n
        case_median = median(row[case] for row in records)
        coarse_median = median(row["dg-96x24"] for row in records)
        reports[case] = dict(pairs=records, candidate_median=case_median, coarse_median=coarse_median,
                             delta_median=median(delta), delta_interval=[lo, hi], confidence_coverage=coverage,
                             median_by_first={name: median(r["delta"] for r in records if r["first"] == name)
                                              for name in (case, "dg-96x24")},
                             faster_pairs=sum(value > 0 for value in delta),
                             confirmed=case_median<coarse_median and lo>0)
    return reports


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    cli.add_argument("--worker-folder", type=Path)
    cli.add_argument("--method")
    cli.add_argument("--report", type=Path)
    cli.add_argument("--endpoint-only", action="store_true")
    args = cli.parse_args()
    base = args.campaign.resolve()
    spec = locked(base, verify_all=args.worker_folder is None)
    with threadpool_limits(1):
        if args.worker_folder:
            score_case(base, spec, args.method, args.worker_folder)
            return
        if args.endpoint_only:
            dump(args.report if args.report else base / "endpoint-verified.json", endpoint(base, spec))
            return
        dest = args.report if args.report else base / "report"
        reference = make_reference(base, spec)
        ids = [f"dg-{nx}x{nx//4}" for nx in spec["coarse_meshes"]] + [m["id"] for m in spec["methods"]]
        root = base / "scoring" / "cases"
        root.mkdir(parents=True, exist_ok=True)
        failures = {}
        for key in ids:
            target = root / key
            if (target / "result.json").is_file():
                continue
            if (target / "failure.json").is_file():
                failures[key] = read(target / "failure.json")
                continue
            tmp = Path(mkdtemp(prefix=f".{key}-", dir=root))
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), str(base),
                   "--method", key, "--worker-folder", str(tmp)]
            with (tmp / "worker.log").open("x") as stream:
                result = subprocess.run(cmd, env=os.environ | THREADS, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                failures[key] = {"exit_status": result.returncode}
                dump(tmp / "failure.json", failures[key])
            tmp.rename(target)
        rows = [read(root/key/"result.json") for key in ids if key not in failures]
        eligible = [row for row in rows if row["eligible"]]
        if sum(row["method"] == "coarse" for row in eligible) != len(spec["coarse_meshes"]):
            raise RuntimeError("At least one necessary coarse DG control failed")
        if any(not any(row["method"] == family for row in eligible) for family in FAMILIES):
            raise RuntimeError("A DD-FEM family has no eligible measurements")
        from strict_gate import report
        report(base, spec, dest, rows, eligible, failures, reference, write_csv)


if __name__ == "__main__":
    main()
