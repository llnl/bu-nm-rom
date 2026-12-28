"""Replay one frozen RMI vorticity-transfer candidate through 5.2 and retain every decoded frame."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "benchmark"
MANIFEST = BUNDLE / "vorticity.json"
BUNDLE_SHA = "552cdd6f01714093efad6b40341abe13568ce0083ffe67237468a440f08b57bc"
THREADS = ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR")


def checksum(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def local(path, root=BUNDLE):
    result = (root / path).resolve()
    if Path(path).is_absolute() or not result.is_relative_to(root):
        raise ValueError(f"Invalid package path {path}")
    return result


def verify(build):
    """Verify every portable input and reconstruct exact native files outside the checkout."""
    if checksum(MANIFEST) != BUNDLE_SHA:
        raise ValueError("Changed finalist manifest")
    spec = json.loads(MANIFEST.read_text())
    for name, record in spec["files"].items():
        src = local(name)
        if checksum(src) != record["sha256"]:
            raise ValueError(f"Changed package input {name}")
        if src.suffix not in {".c", ".h"}:
            if record["locked_sha256"] != record["sha256"]:
                raise ValueError(f"Original data mismatch for {name}")
            continue
        lines = src.read_bytes().splitlines(keepends=True)
        for n, spaces in record["restore_trailing"].items():
            if spaces.strip() or not lines[int(n)].endswith(b"\n"):
                raise ValueError(f"Invalid whitespace metadata for {name}")
            lines[int(n)] = lines[int(n)][:-1] + spaces.encode("ascii") + b"\n"
        dest = local(name, build)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"".join(lines))
        if checksum(dest) != record["locked_sha256"]:
            raise ValueError(f"Reconstructed native source differs from {name}")
    for name, method in spec["methods"].items():
        implementation = method["production"]
        if method["rank"] != 68:
            raise ValueError(f"Unsupported reduced rank for {name}")
        for path in method["input_files"]:
            if path not in spec["files"]:
                raise ValueError(f"Unverified dependency for {name}")
            if Path(path).suffix in {".c", ".h"}:
                src = local(path, build)
                for header in re.findall(r'^\s*#include\s*"([^"]+)"', src.read_text(), re.M):
                    included = (src.parent / header).resolve().relative_to(build)
                    if included.as_posix() not in method["input_files"]:
                        raise ValueError(f"Missing native dependency {included}")
        if any(implementation[k] not in method["input_files"] for k in ("source", "driver")):
            raise ValueError(f"Unlisted driver or kernel for {name}")
    for data in spec["models"].values():
        meta = json.loads(local(data["training"]).read_text())
        if not meta["model_sha256"] == data["model_sha256"] == checksum(local(data["path"]) / "model.npz"):
            raise ValueError("Inconsistent checkpoint hashes")
    shoulder = local("runs/rmi_pr_preflight/mixing_transfer/fan")
    learned = json.loads((shoulder / "shoulders.json").read_text())
    if (learned["model_sha256"] != checksum(shoulder / "shoulders.npz")
            or learned["source"] != checksum(shoulder / "train.py")
            or len(learned["training"]) != 8):
        raise ValueError("Unexpected donor table or trainer")
    shear = local("runs/rmi_ddonly_vort356/modal")
    basis = json.loads((shear / "training.json").read_text())
    if (basis["model_sha256"] != checksum(shear / "model.npz")
            or basis["parents"] != learned["training"]
            or any(checksum(shear / k) != v for k, v in basis["source"].items())):
        raise ValueError("Unexpected shear basis, donor identities or fit sources")
    return spec


def run(spec, build, key, output, diagnostic):
    method = spec["methods"][key]
    impl = method["production"]
    dirs = [local(name) for name in impl["python_dirs"]]
    dirs.extend(local(name).parent for name in spec["common"])
    sys.path[:0] = list(dict.fromkeys(map(str, dirs)))
    import numpy as np
    from threadpoolctl import threadpool_limits, threadpool_info
    import fom
    from reduced import PatchModel

    loader = importlib.util.spec_from_file_location("rmi_finalist", local(impl["driver"]))
    driver = importlib.util.module_from_spec(loader)
    loader.loader.exec_module(driver)
    cfg = fom.Config(**spec["config"])
    family = method["family"]
    data = spec["models"][family]
    model = PatchModel.from_checkpoint(local(data["path"]) / "model.npz", family)
    opts = SimpleNamespace(**method["settings"], family=family, tag=key, check=diagnostic)
    compiler = getattr(driver, impl["compiler"])
    scratch, native, _ = compiler(local(impl["source"], build))
    try:
        with threadpool_limits(1):
            if any(lib["num_threads"] != 1 for lib in threadpool_info()):
                raise RuntimeError("Expected one numerical thread")
            code, q, ts, budget, steps, history, receipt, wall = getattr(driver, impl["advance"])(
                opts, native, cfg, model
            )
    finally:
        scratch.cleanup()
    if not np.isfinite(wall) or wall <= 0:
        raise RuntimeError("Invalid wall time")
    if code:
        raise RuntimeError(f"Native solver returned status {code} after {len(steps)} steps")
    if (q.shape != (105, 192, 768, 5) or q.dtype != np.float32 or not q.flags.c_contiguous
            or not np.array_equal(ts, np.linspace(0, 5.2, 105))
            or not np.array_equal(q[:, :96], q[:, 96:]) or not np.all(steps > 0)
            or abs(float(steps.sum()) - 5.2) > 1e-10):
        raise RuntimeError("Incomplete trajectory, period replication or step ledger")
    extrema = np.full(4, np.inf)
    for state in q:
        rho, mx, my, energy, tracer = np.moveaxis(state, -1, 0)
        fraction = tracer / rho
        pressure = (cfg.gamma - 1) * (energy - 0.5 * (mx**2 + my**2) / rho)
        extrema = np.minimum(extrema, [rho.min(), pressure.min(), fraction.min(), -fraction.max()])
    if not np.isfinite(extrema).all() or not np.isfinite(q).all() or not np.isfinite(budget).all():
        raise RuntimeError("Nonfinite solution or conservation residual")
    stats = {k: float(getattr(receipt, k)) for k, _ in getattr(driver, impl["report_type"])._fields_}
    valid = bool(min(extrema[:2]) > 0 and extrema[2] >= -1e-6 and -extrema[3] <= 1 + 1e-6
                 and stats["retries"] == 0 and stats["cfl_maxerr"] <= 0)
    if diagnostic:
        valid &= stats["cfl_full"] > 0
        if key.startswith(("donormix-", "harmonic32-", "stream32-")):
            valid &= (stats["limited"] <= 1e-6 and stats["budget_difference"] <= 1e-6
                      and stats["split_cells"] <= 1e-5 and stats["trial_count"] <= 1e-5
                      and min(stats["rho_min"], stats["p_min"]) > 0
                      and stats["y_min"] >= -1e-6 and stats["y_max"] <= 1 + 1e-6)
    output.mkdir(parents=True, exist_ok=False)
    trajectory = output / "trajectory.npz"
    stages = output / "stage_evidence.npz"
    np.savez(trajectory, times=ts, states=q)
    records = dict(time_steps=steps, conservation_residual=budget, history=history)
    if hasattr(opts, "samples"):
        records["shear_samples"] = opts.samples
    np.savez_compressed(stages, **records)
    report = {
        "method": key, "family": family, "config": spec["config"], "settings": method["settings"],
        "driver": impl["driver"], "source_sha256": spec["files"][impl["source"]]["locked_sha256"],
        "diagnostic": diagnostic, "saved_frames": len(ts), "step_count": len(steps),
        "wall_seconds": wall, "core_seconds": native.core, "decode_seconds": native.restore,
        "threads": 1, "architecture": platform.machine(),
        "backend": "FP32 HLLC SSPRK2", "precision": str(q.dtype), "computed_ny": 96,
        "translated_periods": 2, "learned_rank": 68, "analytic_rank": 3, "coordinates_per_tile": 76,
        "patch_cells": 4, "model_sha256": data["model_sha256"], "manifest_sha256": BUNDLE_SHA,
        "campaign_sha256": spec["campaign_sha256"], "native_source": impl["source"],
        "states_float32_sha256": hashlib.sha256(q).hexdigest(), "trajectory_sha256": checksum(trajectory),
        "stage_evidence_sha256": checksum(stages),
        "step_sha256": hashlib.sha256(steps).hexdigest(), "budget_sha256": hashlib.sha256(budget).hexdigest(),
        "history_sha256": hashlib.sha256(history).hexdigest(), "receipt": stats,
        "shear_sha256": hashlib.sha256(opts.samples).hexdigest() if hasattr(opts, "samples") else None,
        "min_density": float(extrema[0]), "min_pressure": float(extrema[1]),
        "min_heavy_fraction": float(extrema[2]), "max_heavy_fraction": float(-extrema[3]),
        "maximum_conservation_residual": float(np.max(np.abs(budget))), "checks_passed": bool(valid),
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not valid:
        raise RuntimeError("Physical or CFL check failed. Evidence retained.")
    print(f"{key} completed {len(ts)} frames through {ts[-1]:g} in {wall:.6f} s")
    print("FP32 state SHA-256", report["states_float32_sha256"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method", nargs="?")
    cli.add_argument("--output", type=Path, help="Fresh directory for the full trajectory and diagnostics")
    cli.add_argument("--verify-only", action="store_true", help="Verify sources, includes and data, then list methods")
    cli.add_argument("--diagnostic", action="store_true", help="Run dense stage checks, excluded from production timing")
    args = cli.parse_args()
    sys.dont_write_bytecode = True
    for prefix in THREADS:
        os.environ[prefix + "_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    with TemporaryDirectory(prefix="rmi-vorticity-") as tmp:
        build = Path(tmp).resolve()
        spec = verify(build)
        if args.verify_only:
            print(f"Verified {len(spec['files'])} inputs and two tile checkpoints plus donor tracer and shear records")
            print("\n".join(spec["methods"]))
            return
        if args.method not in spec["methods"] or args.output is None:
            cli.error("Choose a method from --verify-only and give --output")
        if args.output.exists():
            cli.error("Use a fresh output directory")
        run(spec, build, args.method, args.output, args.diagnostic)


if __name__ == "__main__":
    main()
