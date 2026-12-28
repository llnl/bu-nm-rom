"""Run the matched half-height single-precision DG control."""

import argparse
import ctypes as ct
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

import fom
from donors import digest, write
from fold_check import persistent_report
from run_new import period_data, repeated_config


def solve(cfg, reference):
    periods = 2
    sub = repeated_config(cfg, periods, 1)
    initial = np.ascontiguousarray(period_data(fom.initial(cfg), sub.ny, periods), dtype=np.float32)
    inflow = np.ascontiguousarray(fom.inflow(sub), dtype=np.float32)
    times = np.linspace(0., cfg.final_time, cfg.frames)
    output = np.empty((cfg.frames,) + initial.shape, dtype=np.float32)
    budget = np.empty((cfg.frames, 5))
    steps = np.empty(24000)
    source = Path(__file__).with_name("fine_fp32.c")
    with TemporaryDirectory(prefix="rmi-fine-fp32-") as temporary:
        mac = sys.platform == "darwin"
        library = Path(temporary) / ("fine_fp32.dylib" if mac else "fine_fp32.so")
        link = "-dynamiclib" if mac else "-shared"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O3", "-fPIC", link,
                        str(source), "-o", str(library), "-lm"], check=True)
        native = ct.CDLL(str(library)).fine_fp32
        flags = ("C_CONTIGUOUS", "ALIGNED")
        f32 = np.ctypeslib.ndpointer(np.float32, flags=flags)
        f64 = np.ctypeslib.ndpointer(np.float64, flags=flags)
        native.argtypes = [ct.c_int, ct.c_int, *[ct.c_double]*4, f32, f32, ct.c_int,
                           f64, f32, f64, f64, ct.c_int]
        native.restype = ct.c_int
        with threadpool_limits(1):
            started = perf_counter()
            count = native(sub.nx, sub.ny, sub.dx, sub.dy, sub.gamma, sub.cfl, initial, inflow,
                           sub.frames, times, output, budget, steps, len(steps))
            before_expand = perf_counter()-started
            if count <= 0:
                raise FloatingPointError(f"FP32 full DG advance returned code {count}")
            states = np.tile(output, (1, periods, 1, 1))
            elapsed = perf_counter()-started
    budget *= periods
    steps = steps[:count]
    primitive = fom.primitive(states, cfg.gamma)
    summary = {
        "family": "fine-dg", "precision": "float32 state and flux, float64 time and conservation",
        "config": asdict(cfg), "computed_ny": sub.ny, "translated_periods": periods, "blas_threads": 1,
        "platform": platform.platform(), "wall_seconds": elapsed,
        "online_seconds_before_period_expansion": before_expand, "step_count": count,
        "time_step_min": float(steps.min()), "time_step_max": float(steps.max()),
        "min_density": float(primitive[..., 0].min()), "min_pressure": float(primitive[..., 3].min()),
        "min_heavy_fraction": float(primitive[..., 4].min()), "max_heavy_fraction": float(primitive[..., 4].max()),
        "maximum_conservation_residual": float(np.abs(budget).max()), "fine_accuracy_reference": str(reference),
        "states_float32_sha256": hashlib.sha256(np.ascontiguousarray(states)).hexdigest(),
        "sources": {p.name: digest(p) for p in (Path(__file__), source, source.with_name("flux_v1.h"), Path(fom.__file__))},
    }
    return summary, states, times, budget, steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    record = json.loads((args.reference / "summary.json").read_text())
    cfg = replace(fom.Config(**record["config"]), cfl=.5)
    args.output.mkdir(parents=True)
    summary, states, times, budget, steps = solve(cfg, args.reference)
    print(f"FP32 fine DG reached t={times[-1]:g} in {summary['wall_seconds']:.3f}s ({len(steps)} steps)", flush=True)
    np.savez_compressed(args.output / "stage_evidence.npz", time_steps=steps, conservation_residual=budget)
    write(args.output / "persistent-fold.json", persistent_report(states, cfg, times, args.reference))
    if args.archive:
        destination = args.output / "trajectory.npz"
        np.savez_compressed(destination, states=states, times=times)
        summary["trajectory_sha256"] = digest(destination)
    write(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
