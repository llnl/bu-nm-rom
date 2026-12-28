"""Run conservative flux EQP with a frozen fine-grid RMI tile model."""
import argparse
from dataclasses import asdict, replace
import ctypes as ct
from functools import cache
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from scipy.linalg import null_space
from threadpoolctl import threadpool_limits

from donors import digest, write
import fom
from reduced import PatchModel
import score as assessment


SOURCE = Path(__file__).resolve().with_name("eqp_solver.c")
F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C", "ALIGNED"))
F32 = np.ctypeslib.ndpointer(dtype=np.float32, flags=("C", "ALIGNED"))


class Receipt(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in
                ("hllc", "total", "guarded", "gas_limits", "tracer_limits", "retries",
                 "min_dt", "max_dt", "steps", "peak_conservation")]


@cache
def native():
    temporary = TemporaryDirectory(prefix="rmi-eqp-integrator-")
    path = Path(temporary.name) / "solve.so"
    command = ["cc", "-O3", "-std=c11", "-fPIC", "-I", str(fom.SOURCE.parent),
               "-dynamiclib" if sys.platform == "darwin" else "-shared",
               str(SOURCE), "-o", str(path), "-lm"]
    subprocess.run(command, check=True)
    lib = ct.CDLL(str(path))
    integer, real = ct.c_int, ct.c_double
    lib.eqp_solve.argtypes = [
        integer, integer, integer, real, real, real, real, F64, F64, integer, F64,
        F64, F64, integer, F64, F64, F64, integer, F64, F64, integer, real,
        F32, F64, F64, integer, ct.POINTER(Receipt),
    ]
    lib.eqp_solve.restype = integer
    return temporary, lib.eqp_solve


def operators(model):
    cell_scales = np.tile(model.scale, model.tile**2)
    means = np.tile(np.eye(5), (1, model.tile**2)) / model.tile
    represented = np.vstack((means, model.basis))
    complement = np.ascontiguousarray(null_space(represented).T)
    np.testing.assert_allclose(complement @ represented.T, 0., atol=1e-12)
    np.testing.assert_allclose(complement.T @ complement + represented.T @ represented,
                               np.eye(len(cell_scales)), atol=1e-12)
    test, lift = complement / cell_scales, -complement * cell_scales
    if model.complement is None:
        return test, lift, np.empty((0, len(cell_scales))), np.empty((0, len(complement))), np.empty(0)
    ae_test = model.W_in.T @ model.basis / cell_scales
    ae_lift = -(model.W_out @ (model.complement @ complement.T))
    bias = model.b_in
    bias_data = np.r_[bias, .5*(bias+bias/(1.+bias*bias))]
    return test, lift, ae_test, ae_lift, bias_data


def stencil(config, tile, weight_path, support, guard_interfaces=False):
    if weight_path is None:
        return np.ones((config.ny, config.nx)), np.ones((config.ny, config.nx)), 1.
    with np.load(weight_path, allow_pickle=False) as pk:
        if support is None:
            wx, wy = pk["weights_x"], pk["weights_y"]
        elif support == 0:
            wx, wy = np.zeros((tile, tile-1)), np.zeros((tile-1, tile))
        else:
            ix = np.flatnonzero(pk["support_counts"] == support)
            if len(ix) != 1:
                raise ValueError(f"Unknown training stencil support {support}")
            wx, wy = pk["weights_x_by_support"][ix[0]], pk["weights_y_by_support"][ix[0]]
    if wx.shape != (tile, tile-1) or wy.shape != (tile-1, tile):
        raise ValueError("Quadrature stencil and checkpoint tile shapes disagree")
    if (not np.isfinite(wx).all() or not np.isfinite(wy).all() or np.any(wx < 0) or np.any(wy < 0)):
        raise ValueError("Empirical quadrature requires finite nonnegative weights")
    x = np.ones((tile, tile))
    y = np.ones((tile, tile))
    x[:, 1:], y[1:, :] = wx, wy
    if guard_interfaces:
        x[:, 0], y[0, :] = 0., 0.
    return (np.tile(x, (config.ny//tile, config.nx//tile)),
            np.tile(y, (config.ny//tile, config.nx//tile)),
            float((np.count_nonzero(wx)+np.count_nonzero(wy))/(2*tile*(tile-1))))


def solve(cfg, q0, model, wx, wy, mode, tolerance):
    if cfg.nx % model.tile or cfg.ny % model.tile:
        raise ValueError("Both dimensions must be divisible by the frozen tile shape")
    test, lift, ae_test, ae_lift, biases = map(np.ascontiguousarray, operators(model))
    times = np.linspace(0, cfg.final_time, cfg.frames)
    output = np.empty((cfg.frames, cfg.ny, cfg.nx, 5), dtype=np.float32)
    budgets = np.empty((cfg.frames, 5))
    steps = np.empty(int(np.ceil(cfg.final_time*cfg.nx*40)))
    stats = Receipt()
    kernel = native()[1]
    started = perf_counter()
    err = kernel(cfg.nx, cfg.ny, model.tile, cfg.dx, cfg.dy, cfg.gamma, cfg.cfl, q0, fom.inflow(cfg),
                 len(times), times, test, lift, len(test), ae_test, ae_lift, biases, len(ae_test),
                 wx, wy, mode, tolerance, output, budgets, steps, len(steps), ct.byref(stats))
    elapsed = perf_counter() - started
    if err:
        raise FloatingPointError(f"Native stage failure {err} after {int(stats.steps)} steps, {elapsed:.2f} s")
    if not np.isfinite(output).all():
        raise FloatingPointError("Nonfinite saved trajectory")
    return output, times, budgets, steps[:int(stats.steps)], stats, elapsed


def run(args):
    fine_path = args.reference / "summary.json"
    ref = json.loads(fine_path.read_text())
    cfg = fom.Config(**ref["config"])
    if args.cfl is not None:
        cfg = replace(cfg, cfl=args.cfl)
    if args.final_time is not None:
        cfg = replace(cfg, final_time=args.final_time, frames=args.frames)
    if args.mode != "native-exact" and args.weights is None:
        raise ValueError("Supply the frozen donor quadrature archive")
    mode = {"native-exact": 0, "fixed": 1, "guarded": 2}[args.mode]
    checkpoint = args.model/"model.npz"
    info = json.loads((args.model/"model.json").read_text())
    if digest(checkpoint) != info["model_sha256"]:
        raise ValueError("Frozen model hash differs from its training record")
    if args.family == "autoencoder" and not info["optimizer"]["converged"]:
        raise ValueError("Use a converged frozen decoder")
    with threadpool_limits(1):
        model = PatchModel.from_checkpoint(checkpoint, args.family)
    if args.guard_interfaces and args.mode != "guarded":
        raise ValueError("Use the interface option only with the protected quadrature")
    wx, wy, nominal = stencil(cfg, model.tile, args.weights, args.support, args.guard_interfaces)
    args.output.mkdir(parents=True)
    protocol = {
        "config": asdict(cfg), "family": args.family, "patch_cells": model.tile,
        "learned_rank": info["learned_rank"], "analytic_rank": info["analytic_rank"],
        "model_sha256": info["model_sha256"], "model_path": str(args.model),
        "donor_manifest_sha256": info["manifest_sha256"],
        "fom_configuration_sha256": digest(fine_path),
        "autoencoder_converged": info["optimizer"]["converged"] if args.family == "autoencoder" else None,
        "eqp_mode": args.mode, "nominal_sampled_interior_fraction": nominal,
        "support_parameter": args.support, "guard_tolerance": args.tolerance,
        "guard_interfaces": args.guard_interfaces,
        "eqp_weights": str(args.weights) if args.weights else None,
        "eqp_weights_sha256": digest(args.weights) if args.weights else None,
        "compiled_sources": {p.name: digest(p) for p in (SOURCE, fom.SOURCE, Path(__file__))},
        "blas_threads": 1, "platform": platform.platform(),
    }
    write(args.output/"protocol.json", protocol)
    print(f"Starting {args.family} with {args.mode} and support {args.support} on {cfg.nx}×{cfg.ny}", flush=True)
    try:
        q, times, budgets, steps, stat, elapsed = solve(
            cfg, fom.initial(cfg), model, wx, wy, mode, args.tolerance)
    except (ArithmeticError, ValueError, RuntimeError) as error:
        write(args.output/"failure.json", {"protocol": protocol, "message": str(error)})
        raise
    print(f"Reached {times[-1]:g} after {len(steps)} steps in {elapsed:.3f}s, HLLC {stat.hllc/stat.total:.1%}", flush=True)
    path = args.output/"trajectory.npz"
    if args.compact:
        indices = np.r_[np.arange(0, len(times)-1, 3), len(times)-1]
        selected = q[indices]
        np.savez_compressed(args.output/"tracer-preview.npz", times=times[indices],
                            fraction=selected[..., 4]/selected[..., 0], terminal_state=q[-1])
        data_digest = hashlib.sha256(np.ascontiguousarray(q)).hexdigest()
    else:
        np.savez_compressed(path, times=times, states=q)
    np.savez_compressed(args.output/"stage_evidence.npz", time_steps=steps, conservation_residual=budgets)
    summary = {
        **protocol, "wall_seconds": elapsed, "step_count": len(steps), "saved_frames": len(times),
        "time_step_min": stat.min_dt, "time_step_max": stat.max_dt, "step_retries": int(stat.retries),
        "positivity_limited_tile_events": int(stat.gas_limits), "tracer_limited_tile_events": int(stat.tracer_limits),
        "maximum_conservation_residual": stat.peak_conservation, "coordinates_per_tile": model.coordinates,
        "quadrature_fraction": stat.hllc/stat.total, "hllc_interior_calls": int(stat.hllc),
        "interior_face_visits": int(stat.total), "protected_face_calls": int(stat.guarded),
        "trajectory_sha256": digest(path) if not args.compact else None,
        "states_float32_sha256": data_digest if args.compact else None,
        "replay_has_full_trajectory": not args.compact,
        "stage_evidence_sha256": digest(args.output/"stage_evidence.npz"),
    }
    write(args.output/"summary.json", summary)
    if args.final_time is None:
        # CFL changes integration error while leaving the physical target and
        # the synchronized output grid unchanged.
        old_load = assessment.load_trajectory
        def comparable(directory):
            info, sample_times, states = (
                (summary, times, q) if directory == args.output else old_load(directory))
            config = {name: value for name, value in info["config"].items() if name != "cfl"}
            return {**info, "config": config}, sample_times, states
        with patch.object(assessment, "load_trajectory", comparable):
            verdict = assessment.score(args.output, args.reference)
        write(args.output/"score.json", verdict)
        print(verdict["error_percent"], flush=True)
        if args.compact:
            from fold_check import persistent_report
            write(args.output/"persistent-fold.json", persistent_report(q, cfg, times, args.reference))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--family", required=True, choices=("pod", "autoencoder"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--mode", choices=("native-exact", "fixed", "guarded"), default="native-exact")
    parser.add_argument("--support", type=int)
    parser.add_argument("--tolerance", type=float, default=.015)
    parser.add_argument("--cfl", type=float)
    parser.add_argument("--guard-interfaces", action="store_true")
    parser.add_argument("--compact", action="store_true",
                        help="Keep scores, compact tracer previews and stage evidence")
    parser.add_argument("--final-time", type=float)
    parser.add_argument("--frames", type=int, default=5)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
