"""Solve periodic Kelvin–Helmholtz flow with full FEM, POD DD-FEM, or autoencoder DD-FEM."""

from argparse import ArgumentParser
from hashlib import sha256 as bytes_hash
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"), "1")
if __name__ == "__main__":
    os.environ.update(THREADS)

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

import scipy
import skfem

from artifacts import constraint_metrics, load_artifact
from convection import RectangularConvection
from fem import NU, FastDiagnostics, RectangularFEM, RectangularModalFEM
from modal import RectangularFusedStepper
from native import sha256
from tiles import LocalTile, RectangularDDModel


HERE = Path(__file__).resolve().parent
WIDTHS = (1, 2, 4, 8)
WIDTH = 8
HEIGHT = 1
DELTA = .03
AMPLITUDE = .015
SUBHARMONIC_AMPLITUDE = .00375
SUBHARMONIC_PHASE = np.pi / 4
LONG_WAVE_AMPLITUDE = .001875
LONG_WAVE_PHASE = np.pi / 8
EXTRA_LONG_WAVE_AMPLITUDE = .0009375
EXTRA_LONG_WAVE_PHASE = np.pi / 16


def initial_functions(width=WIDTH, *, extra_long_wave_amplitude=EXTRA_LONG_WAVE_AMPLITUDE):
    """Return the archived double shear and perturbations periodic on this width."""
    settings = physical_settings(width)
    if not np.isfinite(extra_long_wave_amplitude):
        raise ValueError("The wavelength-eight perturbation amplitude must be finite")

    def u(_x, y):
        return np.tanh(np.cos(2 * np.pi * y) / (2 * np.pi * DELTA))

    def v(x, _y):
        result = AMPLITUDE * np.sin(2. * np.pi * x)
        if settings["subharmonic_amplitude"]:
            result = result + SUBHARMONIC_AMPLITUDE * np.sin(np.pi * x + SUBHARMONIC_PHASE)
        if settings["long_wave_amplitude"]:
            result = result + LONG_WAVE_AMPLITUDE * np.sin(.5 * np.pi * x + LONG_WAVE_PHASE)
        if settings["extra_long_wave_amplitude"]:
            result = result + extra_long_wave_amplitude * np.sin(.25 * np.pi * x + EXTRA_LONG_WAVE_PHASE)
        return result

    return u, v


def physical_settings(width=WIDTH):
    if width not in WIDTHS:
        raise ValueError(f"Choose a domain width in {WIDTHS}")
    return {"Lx": float(width), "Ly": float(HEIGHT), "nu": NU, "delta": DELTA, "amplitude": AMPLITUDE,
            "subharmonic_amplitude": SUBHARMONIC_AMPLITUDE if width >= 2 else 0.,
            "subharmonic_phase": SUBHARMONIC_PHASE,
            "long_wave_amplitude": LONG_WAVE_AMPLITUDE if width >= 4 else 0.,
            "long_wave_phase": LONG_WAVE_PHASE,
            "extra_long_wave_amplitude": EXTRA_LONG_WAVE_AMPLITUDE if width == 8 else 0.,
            "extra_long_wave_phase": EXTRA_LONG_WAVE_PHASE}


def solver_sources():
    names = ("solve.py", "artifacts.py", "convection.py", "fem.py", "modal.py", "native.py", "tiles.py",
             "degree5_convection.c", "direct_interleaved.c", "modal_update.c")
    return {name: sha256(HERE / name) for name in names}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def timing_schedule(args):
    values = np.array([args.dt, args.T, args.save_dt])
    if not np.isfinite(values).all() or np.any(values <= 0.) or args.stride < 1:
        raise ValueError("Require positive time settings and convection stride")
    counts = values[1:] / args.dt
    if np.any(counts < 1.) or not np.allclose(counts, counts.round(), atol=1e-9, rtol=0.):
        raise ValueError("T and save-dt must be positive integer multiples of dt")
    steps, save_stride = map(round, counts)
    if steps % save_stride:
        raise ValueError("T must be a multiple of save-dt")
    return steps, save_stride


def prepare_reduced(args):
    width = getattr(args, "width", WIDTH)
    geometry = physical_settings(width)
    modes, decoder, fit, manifest, artifact, artifact_hash = load_artifact(args)
    n, m = fit["n"], fit["m"]
    tile = LocalTile(m, n)
    model = RectangularDDModel(tile, modes, nx=width*n, ny=n)
    np.testing.assert_allclose(modes.T @ (tile.Mii @ modes), np.eye(model.r), rtol=0., atol=2e-10)
    fem = RectangularFEM(model.nx, model.ny, nu=NU, Lx=geometry["Lx"], Ly=geometry["Ly"])
    origin = fem.project(*initial_functions(width))
    if origin.shape != (2, 4 * model.nx * model.ny):
        raise ValueError("Unexpected initial velocity shape")

    if decoder is None:
        reconstruct = model.decode
        constraints = None
    else:
        def reconstruct(state):
            return decoder.decode(model, state)

        constraints = constraint_metrics(tile, model, decoder)

    load = RectangularConvection(model, origin, decoder)
    viscous = NU * model.project((fem.K @ origin.T).T)
    stepper = RectangularFusedStepper(model, args.dt, NU, viscous, load, args.stride)
    metadata = {
        "artifact": artifact, "artifact_sha256": artifact_hash, "fit_manifest_sha256": sha256(manifest),
        "dataset": fit["dataset"], "decoder_constraints": constraints, "origin_viscous": viscous,
        "load": load, "diagnostics": FastDiagnostics(fem),
    }
    return model, fem, origin, reconstruct, stepper, metadata


def reduced_frames(model, fem, origin, reconstruct, stepper, diagnose, steps, save_stride):
    placeholder = np.zeros(fem.R.shape[1])
    for step in range(steps + 1):
        if step:
            stepper.step(prepare_next=step < steps)
        if step % save_stride == 0:
            state, pressure = stepper.state()
            velocity = origin if step == 0 else origin + reconstruct(state)
            row = diagnose(velocity, placeholder)
            row.pop("pressure_mean")
            row["periodic_velocity_jump"] = row.pop("periodic_jump")
            row["trace_pressure_mean"] = float(pressure.mean())
            row["trace_divergence_linf"] = float(np.max(np.abs(model.divergence(state))))
            yield step, velocity, pressure, row


def full_frames(fem, origin, steps, save_stride):
    for step, velocity, pressure in fem.saved_states(origin, steps, save_stride):
        yield step, velocity, fem.R @ pressure, fem.diagnostics(velocity, pressure)


def save_frames(path, fem, rows, fields, pressures, reduced):
    u, v = map(np.stack, zip(*fields))
    if pressures is None:
        pressure = {}
    elif reduced:
        pressure = {"pressure_trace": np.stack(pressures)}
    else:
        pressure = {"p": np.stack(pressures), "pressure_xy": fem.Q.doflocs,
                    "pressure_element_dofs": fem.Q.element_dofs}
    np.savez(path, u=u, v=v, velocity_xy=fem.V.doflocs, mesh_xy=fem.mesh.p, triangles=fem.mesh.t,
             velocity_element_dofs=fem.V.element_dofs, nx=fem.nx, ny=fem.ny,
             extent=np.array([0., fem.Lx, 0., fem.Ly]), **pressure,
             **{key: np.array([row[key] for row in rows]) for key in rows[0]})


def run(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a fresh run directory: {output}")
    steps, save_stride = timing_schedule(args)
    reduced = args.family in ("pod", "autoencoder")
    setup_start = perf_counter()
    settings = {**physical_settings(args.width), "dt": args.dt, "T": args.T, "save_dt": args.save_dt,
                "temporal_stride": args.stride, "convection": "exact_degree_five",
                "velocity_only": args.velocity_only}
    if reduced:
        model, fem, origin, reconstruct, stepper, meta = prepare_reduced(args)
        frames = reduced_frames(model, fem, origin, reconstruct, stepper, meta["diagnostics"], steps, save_stride)
        expected = min(args.stride, steps) + (steps - 1) // args.stride
        settings.update(m=model.tile.m, learned_coordinates=model.r - 3, analytic_coordinates=3,
                        dataset=meta["dataset"], **meta["artifact"])
        details = {"tiles_yx": model.shape[:2], "online_velocity_coordinates": int(np.prod(model.shape)),
                   "pressure_trace_coordinates": int(np.prod(model.pshape)),
                   "basis_sha256": meta["artifact_sha256"], "fit_manifest_sha256": meta["fit_manifest_sha256"],
                   "nonlinear_decoder_constraints": meta["decoder_constraints"],
                   "convection_assembly": meta["load"].provenance, "linear_provenance": stepper.provenance}
    else:
        fem = RectangularModalFEM(args.width*args.n, args.n, args.dt, nu=NU,
                                 Lx=settings["Lx"], Ly=settings["Ly"])
        origin = fem.project(*initial_functions(args.width))
        frames = full_frames(fem, origin, steps, save_stride)
        expected = steps
        details = {"linear_modal_identities": fem.modes.identities,
                   "convection_assembly": fem.convection_load.provenance}
    setup_seconds = perf_counter() - setup_start
    settings.update(nx=fem.nx, ny=fem.ny)

    output.mkdir(parents=True)
    protocol = output / "protocol.json"
    write_json(protocol, {"family": args.family, "domain_rows_columns": [HEIGHT, args.width],
                          "settings": settings, "steps": steps, **details,
                          "method": "Periodic triangular Taylor–Hood with skew IMEX BDF2",
                          "initial_velocity_sha256": bytes_hash(np.ascontiguousarray(origin).tobytes()).hexdigest(),
                          "convection_evaluations_planned": expected,
                          "full_velocity_coordinates": origin.size, "full_pressure_coordinates": fem.R.shape[1],
                          "source_sha256": solver_sources(), "platform": platform.platform(),
                          "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                          "scikit_fem": skfem.__version__, "thread_pools": threadpool_info(),
                          "thread_environment": {key: os.environ.get(key) for key in THREADS}})
    print(f"{HEIGHT} × {args.width} domain, nx={fem.nx}, ny={fem.ny}, {steps:,} steps, stride {args.stride}", flush=True)
    rows, fields = [], []
    pressures = None if args.velocity_only else []
    start = perf_counter()
    try:
        for step, velocity, pressure, diagnostics in frames:
            row = {"times": step*args.dt, **diagnostics}
            energy_limit = 2. if reduced else 1.01
            if (not all(np.isfinite(value) for value in row.values()) or row["weak_divergence_linf"] > 1e-9
                    or row.get("periodic_velocity_jump", row.get("periodic_jump")) > 1e-12
                    or (rows and row["kinetic_energy"] > energy_limit * rows[0]["kinetic_energy"])):
                raise FloatingPointError(f"Nonfinite or physically inconsistent state at t={row['times']:.6g}")
            rows.append(row)
            fields.append((fem.P @ velocity[0], fem.P @ velocity[1]))
            if pressures is not None:
                pressures.append(pressure.copy())
            if (len(rows) - 1) % 10 == 0 or step == steps:
                print(f"t={row['times']:.3f}  enstrophy={row['enstrophy']:.5g}  "
                      f"elapsed={perf_counter() - start:.1f}s", flush=True)
        evaluations = stepper.evaluations if reduced else fem.convection_evaluations
        if len(rows) != steps // save_stride + 1 or evaluations != expected:
            raise RuntimeError("Incomplete rollout or unexpected convection evaluation count")
    except (FloatingPointError, RuntimeError, np.linalg.LinAlgError) as exc:
        failure = {"error": str(exc), "last_saved_time": rows[-1]["times"] if rows else None,
                   "online_seconds_to_stop": perf_counter() - start,
                   "convection_evaluation_count": stepper.evaluations if reduced else fem.convection_evaluations}
        if rows:
            partial = output / "partial_trajectory.npz"
            save_frames(partial, fem, rows, fields, pressures, reduced)
            failure["partial_trajectory_sha256"] = sha256(partial)
        write_json(output / "failure.json", failure)
        raise

    online_seconds = perf_counter() - start
    trajectory = output / "trajectory.npz"
    save_frames(trajectory, fem, rows, fields, pressures, reduced)
    write_json(output / "summary.json", {
        "status": "completed", "initial": rows[0], "final": rows[-1], "saved_frames": len(rows),
        "max_abs": {key: max(abs(row[key]) for row in rows) for key in rows[0]},
        "trajectory_sha256": sha256(trajectory), "protocol_sha256": sha256(protocol),
        "online_seconds": online_seconds, "setup_seconds": setup_seconds, "convection_evaluation_count": evaluations,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=("fine_fem", "coarse_fem", "pod", "autoencoder"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--T", type=float, default=6.)
    parser.add_argument("--save-dt", type=float, default=.05)
    parser.add_argument("--width", choices=WIDTHS, type=int, default=WIDTH, help="Horizontal domain length")
    parser.add_argument("--n", type=int, help="Number of cells per unit length for full FEM")
    parser.add_argument("--basis", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--velocity-only", action="store_true", help="Omit pressure fields and retain pressure diagnostics")
    args = parser.parse_args()
    options = (args.n is not None, args.basis is not None, args.model is not None, args.rank is not None)
    allowed = {"fine_fem": (True, False, False, False), "coarse_fem": (True, False, False, False),
               "pod": (False, True, False, True), "autoencoder": (False, False, True, False)}
    if options != allowed[args.family] or (args.n is not None and args.stride != 1):
        parser.error("Full FEM uses --n and stride 1, POD uses --basis and --rank, and autoencoder uses --model")
    with threadpool_limits(1):
        run(args)
