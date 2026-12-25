"""Fit constrained local POD and a rational residual autoencoder from RT donors."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import linalg, optimize
from threadpoolctl import threadpool_limits


LEARNED = 128
ANALYTIC = 3
SPLITS = ("train", "validation", "test")


def sha256(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def activation(x):
    return 0.5 * (x + x / (1.0 + x * x))


def derivative(x):
    square = x * x
    return 0.5 * (1.0 + (1.0 - square) / ((1.0 + square) ** 2))


def analytic_shape_functions(tile, m):
    """Build a local recirculation and two concentration bubble functions."""
    s = np.linspace(0.0, 1.0, 2 * m + 1)
    yy, xx = np.meshgrid(s, s, indexing="ij")
    shape_u = np.sin(np.pi * xx) ** 2 * np.sin(2.0 * np.pi * yy)
    shape_v = -np.sin(2.0 * np.pi * xx) * np.sin(np.pi * yy) ** 2
    p = np.linspace(0.0, 1.0, m + 1)
    yy, xx = np.meshgrid(p, p, indexing="ij")
    bubble = np.sin(np.pi * xx) ** 2 * np.sin(np.pi * yy) ** 2
    velocity_nodes = shape_u.size
    columns = np.zeros((2 * velocity_nodes + bubble.size, ANALYTIC))
    columns[:velocity_nodes, 0] = shape_u.ravel()
    columns[velocity_nodes : 2 * velocity_nodes, 0] = shape_v.ravel()
    columns[2 * velocity_nodes :, 1] = bubble.ravel()
    columns[2 * velocity_nodes :, 2] = (bubble * (yy - 0.5)).ravel()
    return columns[tile.i]


def leading_modes(samples, rank):
    if min(samples.shape) < rank:
        raise ValueError(f"Cannot extract {rank} directions from {samples.shape}")
    covariance = samples.T @ samples
    start = covariance.shape[0] - rank
    eigenvalues, modes = linalg.eigh(covariance, subset_by_index=(start, covariance.shape[0] - 1))
    order = np.arange(eigenvalues.size - 1, -1, -1)
    return modes[:, order], eigenvalues[order]


def fit_spaces(tile, isometry, train, m, rank, correction_rank):
    if train.shape[0] < rank + ANALYTIC:
        raise ValueError("Too few training crops for the requested POD rank")
    mass_coordinates = tile.Mii @ isometry
    analytic = mass_coordinates.T @ analytic_shape_functions(tile, m)
    analytic, triangular = linalg.qr(analytic, mode="economic")
    if np.min(np.abs(np.diag(triangular))) <= 1e-12:
        raise ValueError("The three projected analytic directions are dependent")

    x = train @ mass_coordinates
    residual = x - (x @ analytic) @ analytic.T
    pod, spectrum = leading_modes(residual, rank)
    pod -= analytic @ (analytic.T @ pod)
    pod, _ = linalg.qr(pod, mode="economic")
    basis_coordinates = np.column_stack((pod, analytic))
    basis = isometry @ basis_coordinates
    r = basis.shape[1]

    test = tile.test_map(basis)
    operators = [test.T @ (operator[:, tile.i] @ isometry) for operator in (tile.M, tile.K)]
    # A decoder changes the trial state while the pressure solve uses the
    # fixed test map. Its interior correction must preserve every pressure
    # moment, including moments assembled on the shared skeleton.
    pressure = tile.B[:, tile.i]
    operators.append(pressure @ isometry)
    constraints = np.vstack(operators)
    row_norm = np.linalg.norm(constraints, axis=1)
    significant = row_norm > 1e-12 * np.max(row_norm)
    normalized = constraints[significant] / row_norm[significant, None]
    viable = linalg.null_space(normalized, rcond=1e-11)
    if viable.shape[1] < correction_rank:
        raise ValueError(f"Only {viable.shape[1]} compatible nonlinear directions are available")
    modes, correction_spectrum = leading_modes(x @ viable, correction_rank)
    correction_coordinates = viable @ modes
    correction = isometry @ correction_coordinates

    pressure_defects = pressure @ correction
    quality = {
        "basis_mass_orthogonality": float(np.max(np.abs(basis.T @ (tile.Mii @ basis) - np.eye(r)))),
        "correction_mass_orthogonality": float(np.max(np.abs(correction.T @ (tile.Mii @ correction) - np.eye(correction_rank)))),
        "basis_interior_divergence": float(np.max(np.abs(tile.Bii @ basis))),
        "correction_interior_divergence": float(np.max(np.abs(pressure_defects[tile.pi]))),
        "correction_trace_divergence": float(np.max(np.abs(pressure_defects[tile.pb]))),
        "correction_full_divergence": float(np.max(np.abs(pressure_defects))),
        "correction_test_mass_coupling": float(np.max(np.abs(test.T @ (tile.M[:, tile.i] @ correction)))),
        "correction_test_diffusion_coupling": float(np.max(np.abs(test.T @ (tile.K[:, tile.i] @ correction)))),
    }
    if max(quality.values()) > 1e-10:
        raise ValueError(f"Learned spaces failed the compatibility check: {quality}")
    return basis, correction, {
        "constraints": quality,
        "constrained_correction_dimension": int(viable.shape[1]),
        "pod_energy_per_mode": spectrum.tolist(),
        "correction_energy_per_mode": correction_spectrum.tolist(),
    }


class VariableProjection:
    """Fit sparse features while solving for the output weights exactly."""

    ridge_input = 2e-4
    ridge_output = 2e-4

    def __init__(self, x, y, mask):
        self.x, self.y, self.mask = x, y, mask
        self.hidden = mask.shape[1]
        self.count = int(mask.sum())

    def unpack(self, parameters):
        weight = np.zeros(self.mask.shape)
        weight[self.mask] = parameters[: self.count]
        return weight, parameters[self.count :]

    def evaluate(self, parameters, export=False):
        weight, bias = self.unpack(parameters)
        preactivation = self.x @ weight + bias
        features = activation(preactivation) - activation(bias)
        gram = features.T @ features
        count = len(self.x)
        gram.flat[:: self.hidden + 1] += self.ridge_output * count
        out = linalg.solve(gram, features.T @ self.y, assume_a="pos", check_finite=False)
        residual = features @ out - self.y
        objective = (
            np.sum(residual * residual) / count
            + self.ridge_input * np.dot(parameters, parameters)
            + self.ridge_output * np.sum(out * out)
        )
        backprop = (2.0 / count) * (residual @ out.T)
        nonlinearity_derivative = derivative(preactivation)
        grad_weight = self.x.T @ (backprop * nonlinearity_derivative)
        grad_bias = np.sum(backprop * (nonlinearity_derivative - derivative(bias)), axis=0)
        gradient = np.r_[grad_weight[self.mask], grad_bias] + 2.0 * self.ridge_input * parameters
        if export:
            return float(objective), gradient, weight, bias, out
        return float(objective), gradient


def fit_decoder(x, y, width, density, seed, gradient_limit, budgets):
    if x.shape[0] != y.shape[0] or width < 1 or not 0.0 < density <= 1.0:
        raise ValueError("Invalid training arrays or network size")
    rng = np.random.default_rng(seed)
    fan = max(1, int(round(x.shape[1] * density)))
    mask = np.zeros((x.shape[1], width), dtype=bool)
    for neuron in range(width):
        mask[rng.choice(x.shape[1], fan, replace=False), neuron] = True
    x_scale = np.sqrt(np.mean(x * x, axis=0))
    y_scale = np.sqrt(np.mean(y * y))
    if not np.isfinite(y_scale) or y_scale == 0.0 or not np.all(x_scale > 0.0):
        raise ValueError("Zero or invalid training-mode scale")
    objective = VariableProjection(x / x_scale, y / y_scale, mask)
    initial = np.r_[rng.normal(scale=1.0 / np.sqrt(fan), size=objective.count),
                    rng.uniform(-0.5, 0.5, size=width)]
    value0, gradient0 = objective.evaluate(initial)
    direction = rng.normal(size=initial.size)
    direction /= np.linalg.norm(direction)
    step = 1e-5
    central = (objective.evaluate(initial + step * direction)[0]
               - objective.evaluate(initial - step * direction)[0]) / (2.0 * step)
    analytic = float(gradient0 @ direction)
    np.testing.assert_allclose(central, analytic, atol=2e-8, rtol=2e-5)

    parameters = initial.copy()
    history = []
    for budget in budgets:
        started = perf_counter()
        result = optimize.minimize(
            objective.evaluate, parameters, jac=True, method="L-BFGS-B",
            options={"maxiter": budget, "ftol": 2e-13, "gtol": 0.9 * gradient_limit, "maxls": 40},
        )
        parameters = result.x
        linf = float(np.linalg.norm(result.jac, ord=np.inf))
        stage = {
            "iteration_budget": budget,
            "iterations": int(result.nit),
            "function_evaluations": int(result.nfev),
            "objective": float(result.fun),
            "gradient_linf": linf,
            "optimizer_stop": str(result.message),
            "wall_seconds": perf_counter() - started,
        }
        history.append(stage)
        print(f"AE stage {len(history)}: loss {result.fun:.6e}, gradient {linf:.3e}, iterations {result.nit}", flush=True)
        if linf <= gradient_limit:
            break

    final, grad, weight, bias, out = objective.evaluate(parameters, export=True)
    weight /= x_scale[:, None]
    out *= y_scale
    fresh = VariableProjection(x / x_scale, y / y_scale, mask)
    replay_value, replay_gradient = fresh.evaluate(parameters)
    np.testing.assert_allclose(replay_value, final, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(replay_gradient, grad, rtol=1e-11, atol=1e-13)
    recent = float(np.linalg.norm(grad, ord=np.inf))
    converged = bool(recent <= gradient_limit and final < value0)
    audit = {
        "activation": "0.5*(x+x/(1+x*x))",
        "width": width,
        "input_density": float(mask.mean()),
        "ridge_input": objective.ridge_input,
        "ridge_output": objective.ridge_output,
        "seed": seed,
        "training_rows": len(x),
        "converged": converged,
        "initial_objective": value0,
        "final_objective": final,
        "gradient_limit": gradient_limit,
        "final_gradient_linf": recent,
        "replay_gradient_linf": float(np.linalg.norm(replay_gradient, ord=np.inf)),
        "directional_derivative_finite_difference": float(central),
        "directional_derivative_analytic": analytic,
        "optimization_schedule": history,
        "optimizer_updates": sum(row["iterations"] for row in history),
    }
    checkpoint = {"parameters": parameters, "initial_parameters": initial, "gradient": grad,
                  "mask": mask, "x_scale": x_scale, "y_scale": y_scale,
                  "rng_state": json.dumps(rng.bit_generator.state)}
    return (weight, bias, out), audit, checkpoint


def read_manifest(path):
    record = json.loads(path.read_text())
    donors = record["donors"]
    if not donors or set(d["split"] for d in donors) != set(SPLITS):
        raise ValueError("Independent train, validation, and test parents are required")
    for key in ("id", "seed", "trajectory_sha256"):
        items = [d[key] for d in donors]
        if len(set(items)) != len(items):
            raise ValueError(f"Duplicated donor {key}; parent partitions overlap")
    if any(d["width"] != 1 or d["n"] != donors[0]["n"] for d in donors):
        raise ValueError("All donors must be matched unit-square simulations")
    physics = record["physics"]
    if physics["nu"] != physics["kappa"]:
        raise ValueError("Shared mass and stiffness constraints require equal diffusivities")
    return record


def crops(tile, fem, origins, donor, data_dir):
    path = Path(donor["path"])
    path = path if path.is_absolute() else data_dir / path
    if sha256(path) != donor["trajectory_sha256"]:
        raise ValueError(f"Sealed donor archive has changed: {path}")
    with np.load(path, allow_pickle=False) as archive:
        times, u, c = (archive[name] for name in ("times", "u", "c"))
    if (times.ndim != 1 or len(times) < 2 or times[0] != 0.0 or np.any(np.diff(times) <= 0.0)
            or u.shape != (len(times), fem.Mu.shape[0])
            or c.shape != (len(times), fem.Mc.shape[0])
            or not all(np.isfinite(a).all() for a in (times, u, c))):
        raise ValueError(f"Invalid donor time history: {path}")
    full = tile.extract(fem, u[1:] - u[0], c[1:] - c[0], origins)
    return tile.residual(full.reshape(-1, full.shape[-1]))


def evaluate(tile, basis, correction, model, values):
    weight, bias, out = model
    mass = tile.Mii
    encoded = values @ (mass @ basis)
    pod = values - encoded @ basis.T
    inputs = encoded[:, : basis.shape[1] - ANALYTIC]
    full = (activation(inputs @ weight + bias) - activation(bias)) @ out
    half = (activation((0.5 * inputs) @ weight + bias) - activation(bias)) @ out
    corrected = pod - full @ correction.T

    def squared_norm(a):
        return float(np.sum(a * (mass @ a.T).T))

    energy = squared_norm(values)
    response = np.linalg.norm(full)
    return {
        "rows": len(values),
        "pod_relative_joint_mass": float(np.sqrt(max(0.0, squared_norm(pod) / energy))),
        "autoencoder_relative_joint_mass": float(np.sqrt(max(0.0, squared_norm(corrected) / energy))),
        "decoder_coefficient_l2": float(response),
        "decoder_nonlinearity_relative_l2": float(np.linalg.norm(full - 2.0 * half) / max(response, 1e-30)),
    }


def run(args):
    from .dd import LocalTile
    from .fem import FEM

    started = perf_counter()
    if args.output.exists():
        raise FileExistsError(f"Choose a fresh training directory: {args.output}")
    info = read_manifest(args.manifest)
    manifest_hash = sha256(args.manifest)
    donors = info["donors"]
    n, m, rank = donors[0]["n"], args.tile, args.rank
    if n % m:
        raise ValueError("The donor mesh must contain an integer number of tiles per side")
    fem = FEM(n=n, width=1, **info["physics"])
    tile = LocalTile(m=m, cells_per_unit=n, scalar_weight=args.scalar_weight)
    origins = np.array([(x + phase, y) for phase in sorted({0, m // 2})
                        for y in range(0, n, m) for x in range(0, n, m)])
    train_rows = [crops(tile, fem, origins, donor, args.manifest.parent)
                  for donor in donors if donor["split"] == "train"]
    train = np.concatenate(train_rows)
    del train_rows
    isometry = tile.complete_basis()
    basis, correction, spaces = fit_spaces(tile, isometry, train, m, rank, args.correction_rank)
    mass = tile.Mii
    x = train @ (mass @ basis[:, :rank])
    y = train @ (mass @ correction)
    model, audit, checkpoint = fit_decoder(x, y, args.hidden_width, args.density, args.seed,
                                           args.gradient_limit, args.budgets)
    scores = {"train": evaluate(tile, basis, correction, model, train)}
    del train
    weight, bias, out = model
    if scores["train"]["decoder_nonlinearity_relative_l2"] <= 1e-8:
        raise ValueError("The fitted decoder has no measurable nonlinear response")
    args.output.mkdir(parents=True)
    model_path = args.output / "model.npz"
    np.savez(model_path, basis=basis, correction=correction,
             W_in=weight, b_in=bias, W_out=out, m=m, n=n,
             scalar_weight=args.scalar_weight, learned=rank, analytic=ANALYTIC)
    optimizer_path = args.output / "optimizer_state.npz"
    np.savez(optimizer_path, **checkpoint)
    with np.load(model_path, allow_pickle=False) as frozen:
        model = tuple(frozen[name] for name in ("W_in", "b_in", "W_out"))
    if audit["converged"]:
        for split in ("validation", "test"):
            rows = [crops(tile, fem, origins, donor, args.manifest.parent)
                    for donor in donors if donor["split"] == split]
            scores[split] = evaluate(tile, basis, correction, model, np.concatenate(rows))
    if sha256(args.manifest) != manifest_hash:
        raise ValueError("Donor manifest changed during training")
    metadata = {
        "m": m, "n": n, "learned": rank, "analytic": ANALYTIC,
        "scalar_mass_weight": args.scalar_weight,
        "analytical_directions": ["streamfunction bubble curl", "scalar bubble", "odd scalar bubble"],
        "model_sha256": sha256(model_path),
        "optimizer_state_sha256": sha256(optimizer_path),
        "donor_manifest_sha256": manifest_hash,
        "donor_parents": donors,
        "physics": info["physics"],
        "crop_origins_xy_cells": origins.tolist(),
        "crop_protocol": "Constrained zero-trace residuals of donor increments after excluding the initial frame",
        "spaces": spaces,
        "training": audit,
        "scores": scores,
        "source_sha256": {name: sha256(Path(__file__).with_name(name)) for name in ("train.py", "fem.py", "dd.py")},
        "wall_seconds": perf_counter() - started,
    }
    (args.output / "model.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    print(f"Frozen RT model {model_path}; donor metrics {json.dumps(scores)}", flush=True)
    return 0 if audit["converged"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tile", type=int, default=12)
    parser.add_argument("--rank", type=int, default=LEARNED)
    parser.add_argument("--correction-rank", type=int, default=12)
    parser.add_argument("--hidden-width", type=int, default=12)
    parser.add_argument("--density", type=float, default=0.25)
    parser.add_argument("--scalar-weight", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=318073)
    parser.add_argument("--gradient-limit", type=float, default=8e-5)
    parser.add_argument("--budgets", type=int, nargs="+", default=(350, 700, 1400))
    args = parser.parse_args()
    if min(args.tile, args.rank, args.correction_rank, args.hidden_width, *args.budgets) < 1:
        parser.error("Tile and model sizes and optimizer budgets must be positive")
    if not np.isfinite(args.scalar_weight) or args.scalar_weight <= 0 or args.gradient_limit <= 0:
        parser.error("Require positive scalar weight and convergence tolerance")
    with threadpool_limits(1):
        return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
