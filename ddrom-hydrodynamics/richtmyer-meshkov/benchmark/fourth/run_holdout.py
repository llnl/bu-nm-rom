"""Run the sealed RMI schedule with one fresh Python subprocess per observation."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib.util
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
from tempfile import mkdtemp
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from holdout_plan import HERE, OLD, ROOT, dump, file_key, locked, read, sha


sys.path.insert(0, str(OLD))
import campaign as legacy
from rank_check import patch


HASH_FIELDS = ("state_sha256", "steps_sha256", "budget_sha256", "history_sha256", "shear_sha256")
THREADS = dict.fromkeys(("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"), "1")
TIMES = np.linspace(0., 5.2, 105)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value)).hexdigest()


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {"peak_rss_bytes": r.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
            "minor_faults": r.ru_minflt, "major_faults": r.ru_majflt,
            "user_seconds": r.ru_utime, "system_seconds": r.ru_stime}


def load_driver(path, python_dirs):
    # A fresh worker imports one method. Local fit/learn modules resolve from its driver folder.
    sys.path[:0] = [str(path.parent), *(str(ROOT / location) for location in python_dirs)]
    for name in ("fit", "learn", "train", "run_sampled"):
        sys.modules.pop(name, None)
    module_spec = importlib.util.spec_from_file_location("rmi_holdout_case_driver", path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    if Path(module.__file__).resolve() != path.resolve():
        raise RuntimeError(f"Driver resolved to a different file: {path}")
    return module


def attribute(module, name):
    for part in name.split("."):
        module = getattr(module, part)
    return module


def matched_config(spec, key):
    cfg = legacy.fom.Config(**spec["config"])
    if key == "fine":
        return cfg, None
    for nx in spec["coarse_meshes"]:
        if key == f"dg-{nx}x{nx//4}":
            return replace(cfg, nx=nx, ny=nx//4), None
    entry = next((m for m in spec["methods"] if m["id"] == key), None)
    if entry is None:
        raise ValueError(f"Unknown method {key}")
    return cfg, entry


def one_call(spec, key, reference, check=False):
    cfg, entry = matched_config(spec, key)
    if any(pool["num_threads"] != 1 for pool in threadpool_info()):
        raise RuntimeError("A numerical runtime did not report a single thread")
    before = usage()
    if entry is None:
        started = now()
        summary, output, times, budget, steps = legacy.fine_fp32.solve(cfg, reference)
        stopped = now()
        elapsed = summary["wall_seconds"]
        stats = {name: summary[name] for name in ("min_density", "min_pressure",
                                                 "min_heavy_fraction", "max_heavy_fraction")}
        setup = dict(driver=file_key(Path(legacy.fine_fp32.__file__)), source_sha256=summary["sources"])
        support = {}
        history = None
    else:
        for name in entry["input_files"]:
            if sha(ROOT / name) != spec["sources"][name]:
                raise ValueError(f"Frozen method file changed: {name}")
        model_data = spec["models"][entry["family"]]
        if sha(ROOT / model_data["path"] / "model.npz") != model_data["model_sha256"]:
            raise ValueError(f"Frozen {entry['family']} model changed")
        implementation = entry["diagnostic"] if check else entry["production"]
        driver = load_driver(ROOT / implementation["driver"], implementation["python_dirs"])
        args = SimpleNamespace(**entry["settings"], family=entry["family"], tag=key, check=check)
        model = patch(entry["family"], entry["rank"])
        compiler = attribute(driver, implementation["compiler"])
        advance = attribute(driver, implementation["advance"])
        report_type = attribute(driver, implementation["report_type"])
        scratch, native, command = compiler(ROOT / implementation["source"])
        started = now()
        code, output, times, budget, steps, history, report, elapsed = advance(args, native, cfg, model)
        stopped = now()
        if code:
            raise FloatingPointError(f"{key} returned native status {code} after {len(steps)} steps")
        stats = legacy.state_stats(output, cfg.gamma)
        support = {name: float(getattr(report, name)) for name, _ in report_type._fields_}
        if hasattr(args, "samples"):
            support["shear_sha256"] = digest(args.samples)
        setup = dict(driver=implementation["driver"], compiled_source=implementation["source"], compile_command=command,
                     model_sha256=model_data["model_sha256"], rank=entry["rank"])
        scratch.cleanup()
    after = usage()
    if (output.dtype != np.float32 or output.shape != (105, cfg.ny, cfg.nx, 5)
            or not output.flags.c_contiguous or not np.array_equal(times, TIMES)
            or np.any(steps <= 0.) or not np.isclose(steps.sum(), 5.2, atol=1e-10, rtol=0.)
            or not np.isfinite(elapsed) or elapsed <= 0.):
        raise ValueError(f"Output schedule or storage invalid for {key}")
    if not np.isfinite(output).all():
        raise FloatingPointError(f"Nonfinite saved state in {key}")
    if not np.array_equal(output[:, :cfg.ny//2], output[:, cfg.ny//2:]):
        raise ValueError(f"The two materialized periods differ in {key}")
    timings = dict(id=key, family=entry["family"] if entry else ("fine" if key == "fine" else "coarse"),
                   config=asdict(cfg), check=check, seconds=float(elapsed), complete_frames=len(times),
                   started_utc=started, stopped_utc=stopped, solver_setup=setup, step_count=len(steps),
                   footprint_bytes=output.nbytes, resource_before_driver=before, resource_after_driver=after,
                   state_sha256=digest(output), steps_sha256=digest(steps), budget_sha256=digest(budget),
                   history_sha256=digest(history) if history is not None else None,
                   shear_sha256=support.get("shear_sha256"), physics=stats, receipt=support)
    return timings, output, times, budget, steps, history


def archive_fields(folder, result, states, times, byte_budget, campaign_folder):
    # Check allocated data before an archive write. Reserve metadata and serialization overhead.
    used = sum(path.stat().st_size for path in campaign_folder.rglob("*") if path.is_file())
    if used + states.nbytes + (4 << 20) > byte_budget:
        raise OSError(f"Full trajectory archive would exceed the campaign byte budget in {folder}")
    np.savez(folder / "trajectory.npz", states=states, times=times)
    result["trajectory_sha256"] = sha(folder / "trajectory.npz")


def archive_evidence(folder, result, budget, steps, history):
    data = {"time_steps": steps, "conservation_residual": budget}
    if history is not None:
        data["history"] = history
    np.savez_compressed(folder / "stage_evidence.npz", **data)
    result["stage_evidence_sha256"] = sha(folder / "stage_evidence.npz")


def worker(args, spec):
    base = args.campaign
    dest = args.worker_folder
    cfg, entry = matched_config(spec, args.method)
    result, states, times, budget, steps, history = one_call(spec, args.method, base / "rounds/001/fine")
    result.update(lock_sha256=sha(base / "lock.json"), pid=os.getpid(), launch_order=args.position,
                  round_or_pair=args.iteration, os=platform.platform(), host_load=os.getloadavg())
    if args.archive:
        if entry is not None or args.method != "fine" or cfg.nx != 768:
            raise ValueError("Only the fine DG is archived during measurement")
        archive_fields(dest, result, states, times, spec["byte_budget"], base)
    if args.evidence:
        archive_evidence(dest, result, budget, steps, history)
    dump(dest / "measurement.json", result)


def launch_trial(campaign, target, key, position, iteration, archive=False, evidence=False):
    if target.exists():
        if not (target / "measurement.json").is_file() and not (target / "failure.json").is_file():
            raise FileExistsError(f"Incomplete trial path: {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    command = [sys.executable, "-B", str(Path(__file__).resolve()), str(campaign), "--worker-folder", str(scratch),
               "--method", key, "--position", str(position), "--iteration", str(iteration)]
    if archive:
        command.append("--archive")
    if evidence:
        command.append("--evidence")
    print(f"{now()} {target.relative_to(campaign)} starts at position {position}", flush=True)
    with (scratch / "worker.log").open("x") as stream:
        done = subprocess.run(command, env=os.environ | THREADS, stdout=stream, stderr=subprocess.STDOUT)
    if done.returncode != 0:
        dump(scratch / "failure.json", {"status": done.returncode, "id": key, "command": command})
        print(f"{target.relative_to(campaign)} failed with exit code {done.returncode}", flush=True)
    scratch.rename(target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("campaign", type=Path)
    cli.add_argument("--phase", choices=("rounds", "endpoint"), default="rounds")
    cli.add_argument("--worker-folder", type=Path)
    cli.add_argument("--method")
    cli.add_argument("--position", type=int)
    cli.add_argument("--iteration", type=int)
    cli.add_argument("--archive", action="store_true")
    cli.add_argument("--evidence", action="store_true")
    args = cli.parse_args()
    args.campaign = args.campaign.resolve()
    spec = locked(args.campaign, verify_all=args.worker_folder is None)
    with threadpool_limits(1):
        if args.worker_folder:
            worker(args, spec)
            return
        if args.phase == "rounds":
            for i, batch in enumerate(spec["timing_rounds"], 1):
                for position, key in enumerate(batch, 1):
                    target = args.campaign / "rounds" / f"{i:03}" / key
                    launch_trial(args.campaign, target, key, position, i,
                                 archive=(i == 1 and key == "fine"), evidence=(i == 1))
        else:
            for case, pairs in spec["endpoint_pair_orders"].items():
                for i, order in enumerate(pairs, 1):
                    for position, key in enumerate(order, 1):
                        trial = args.campaign / "endpoint" / case / f"{i:03}" / key
                        launch_trial(args.campaign, trial, key, position, i)
    locked(args.campaign)


if __name__ == "__main__":
    main()
