"""Run a spatial and temporal refinement matrix with the frozen FP32 RMI DG kernel."""

import argparse
import ctypes as ct
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
KERNEL = ROOT / "runs/rmi_dg_eqp3/fine_fp32.c"
REFERENCE = KERNEL.with_name("fine-fp32")
FOM_SOURCE = ROOT / "experiments/rmi_dg_2d/fom.py"
sys.path.insert(0, str(FOM_SOURCE.parent))
from fom import Config, inflow, initial


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_record(path, record):
    with Path(path).open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def compile_native(build):
    library_path = build / "fine_fp32_refinement.so"
    link = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    command = ["cc", "-std=c11", "-O3", "-fPIC", link, str(KERNEL), "-o", str(library_path), "-lm"]
    subprocess.run(command, check=True)
    library = ct.CDLL(str(library_path))
    native = library.fine_fp32
    f32 = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C_CONTIGUOUS", "ALIGNED"))
    f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    native.argtypes = [ct.c_int, ct.c_int, *([ct.c_double] * 4), f32, f32, ct.c_int, f64, f32, f64, f64, ct.c_int]
    native.restype = ct.c_int
    return native, command


def trajectory(cfg, native, path, sources):
    half = replace(cfg, ny=cfg.ny // 2, mode=cfg.mode // 2, height=cfg.height / 2)
    control_initial = initial(cfg)
    np.testing.assert_allclose(control_initial[:half.ny], control_initial[half.ny:], atol=2e-12, rtol=0.)
    origin = np.ascontiguousarray(control_initial[:half.ny], dtype=np.float32)
    inlet = np.ascontiguousarray(inflow(half), dtype=np.float32)
    times = np.linspace(0., cfg.final_time, cfg.frames)
    states = np.empty((cfg.frames, *origin.shape), dtype=np.float32)
    budget = np.empty((cfg.frames, 5))
    steps = np.empty(120000)
    clock = perf_counter()
    count = native(half.nx, half.ny, half.dx, half.dy, half.gamma, half.cfl, origin, inlet,
                   half.frames, times, states, budget, steps, len(steps))
    elapsed = perf_counter() - clock
    if count <= 0:
        raise FloatingPointError(f"Frozen FP32 advance returned {count} on {cfg.nx}×{cfg.ny} at CFL {cfg.cfl}")
    steps = steps[:count]
    np.testing.assert_allclose(steps.sum(), cfg.final_time, atol=5e-12, rtol=0.)
    minima = {key: np.inf for key in ("density", "pressure", "heavy_fraction")}
    max_heavy = -np.inf
    for state in states:
        rho, mx, my, energy, tracer = (field.astype(np.float64) for field in np.moveaxis(state, -1, 0))
        pressure = (cfg.gamma - 1) * (energy - .5 * (mx * mx + my * my) / rho)
        fraction = tracer / rho
        for name, array in (("density", rho), ("pressure", pressure), ("heavy_fraction", fraction)):
            minima[name] = min(minima[name], float(array.min()))
        max_heavy = max(max_heavy, float(fraction.max()))
    if minima["density"] <= 0 or minima["pressure"] <= 0 or minima["heavy_fraction"] < -2e-6 or max_heavy > 1. + 2e-6:
        raise FloatingPointError(f"Inadmissible saved state in {path}")
    state_path = path / "period-states.npy"
    stage_path = path / "stage-evidence.npz"
    np.save(state_path, states, allow_pickle=False)
    np.savez_compressed(stage_path, times=times, steps=steps, conservation_residual=2 * budget)
    report = dict(config=asdict(cfg), native_seconds_excluding_period_copy=elapsed,
                  computed_ny=half.ny, translated_periods=2, thread_count=1, steps=count,
                  min_dt=float(steps.min()), median_dt=float(np.median(steps)), max_dt=float(steps.max()),
                  step_rms=float(np.sqrt(np.mean(steps * steps))), minimum=minima, max_heavy_fraction=max_heavy,
                  max_conservation_residual=float(np.abs(2 * budget).max()), saved_frames=len(times),
                  archived_timing_baseline_seconds=8.245348957832903, platform=platform.platform(),
                  state_shape=list(states.shape), period_states_sha256=digest(state_path),
                  stage_evidence_sha256=digest(stage_path), source_sha256=sources)
    json_record(path / "summary.json", report)
    print(f"{path.name}: t={times[-1]:g}, {count} steps, native {elapsed:.3f} s, "
          f"dt median={report['median_dt']:.6g}, dp={minima['pressure']:.6g}", flush=True)


def tag(nx, cfl):
    return f"n{nx}-c{int(1000*cfl):03d}"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--case", nargs=2, metavar=("NX", "CFL"), action="append")
    args = cli.parse_args()
    archived = json.loads((REFERENCE / "summary.json").read_text())
    if archived["wall_seconds"] != 8.245348957832903:
        raise ValueError("Archived timing baseline differs from the published study")
    for source in (KERNEL, KERNEL.with_name("flux_v1.h"), FOM_SOURCE):
        if digest(source) != archived["sources"][source.name]:
            raise ValueError(f"Frozen FOM source differs: {source}")
    source_paths = (KERNEL, KERNEL.with_name("flux_v1.h"), FOM_SOURCE, Path(__file__).resolve(),
                    REFERENCE / "summary.json")
    sources = {str(p.relative_to(ROOT)): digest(p) for p in source_paths}
    candidates = [(int(n), float(c)) for n, c in args.case] if args.case else [
        (384, .125), (768, .25), (768, .125), (1536, .50), (1536, .25),
    ]
    if len(candidates) != len({tag(n, c) for n, c in candidates}):
        raise ValueError("Duplicate configurations")
    if any(n < 32 or n % 32 or not 0 < c <= .5 for n, c in candidates):
        raise ValueError("Require a periodic SIMD-aligned grid and CFL in (0, 0.5]")
    args.output.mkdir(parents=True)
    template = Config(**archived["config"])
    with (threadpool_limits(1), TemporaryDirectory(prefix="rmi-fom-refine-") as scratch):
        native, command = compile_native(Path(scratch))
        json_record(args.output / "plan.json", dict(cases=candidates, compile=command, source_sha256=sources))
        for nx, cfl in candidates:
            folder = args.output / tag(nx, cfl)
            folder.mkdir()
            print(f"{folder.name}: starting frozen native DG", flush=True)
            trajectory(replace(template, nx=nx, ny=nx // 4, cfl=cfl), native, folder, sources)


if __name__ == "__main__":
    main()
