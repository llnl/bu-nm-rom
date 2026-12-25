"""Verify periodic KH data, assembled operators, and full-rank DD-FEM recovery."""

from argparse import ArgumentParser, Namespace
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from threadpoolctl import threadpool_limits

from solve import (
    HEIGHT,
    NU,
    LocalTile,
    RectangularConvection,
    RectangularDDModel,
    RectangularFEM,
    RectangularFusedStepper,
    RectangularModalFEM,
    initial_functions,
    prepare_reduced,
    sha256,
    solver_sources,
    write_json,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"
INITIAL_TOLERANCE = 1e-13
OPERATOR_TOLERANCE = 2e-10
ROLLOUT_TOLERANCE = 2e-8


def max_abs(values):
    return float(np.max(np.abs(values)))


def require_tolerance(checks, tolerance):
    if any(not np.isfinite(value) or value > tolerance for value in checks.values()):
        raise ArithmeticError(f"Verification tolerance {tolerance:g} exceeded: {checks}")


def verify_initial(width):
    """Check the known shear profile and all admissible periodic perturbations."""
    u, v = initial_functions(width=width)
    x = width * np.arange(512) / 512
    y = np.arange(512) / 512
    expected_u = np.tanh(np.cos(2 * np.pi * y) / (2 * np.pi * .03))
    wavelengths = (1, 2, 4, 8)
    amplitudes = (.015, .00375, .001875, .0009375)
    phases = (0., np.pi / 4, np.pi / 8, np.pi / 16)
    harmonic = {
        k: amplitude * np.sin(2 * np.pi * x / k + phase)
        for k, amplitude, phase in zip(wavelengths, amplitudes, phases, strict=True)
        if k <= width
    }
    checks = {
        "analytic_u_max_abs": max_abs(u(x, y) - expected_u),
        "analytic_v_max_abs": max_abs(v(x, y) - sum(harmonic.values())),
        "x_periodicity_max_abs": max(max_abs(u(x + width, y) - u(x, y)), max_abs(v(x + width, y) - v(x, y))),
        "y_periodicity_max_abs": max(max_abs(u(x, y + HEIGHT) - u(x, y)), max_abs(v(x, y + HEIGHT) - v(x, y))),
    }
    if width > 1:
        half_shift = v(x + width / 2, y) - v(x, y)
        checks["half_shift_formula_max_abs"] = max_abs(half_shift + 2 * harmonic[width])
    require_tolerance(checks, INITIAL_TOLERANCE)
    return checks


def trace_pressure_indices(model):
    """Map each uniquely owned tile pressure trace to its periodic P1 node."""
    m = model.tile.m
    owner_y, owner_x, slot = model._p
    owned = np.flatnonzero((owner_y == 0) & (owner_x == 0))
    owned = owned[np.argsort(slot[owned])]
    dy, dx = np.divmod(model.tile.pb[owned], m + 1)
    tile_y, tile_x = np.indices(model.shape[:2])[..., None]
    py = (tile_y * m + dy) % model.ny
    px = (tile_x * m + dx) % model.nx
    indices = py * model.nx + px
    np.testing.assert_equal(indices.shape, model.pshape)
    np.testing.assert_equal(np.unique(indices).size, indices.size)
    return indices


def weak_divergence(fem, velocity):
    return fem.Bx @ velocity[0] + fem.By @ velocity[1]


def verify_full_rank(width=8, n=8, dt=.0002, steps=8):
    """With a complete tile space, the native DD-FEM step recovers the FOM."""
    nx = width * n
    direct = RectangularFEM(nx, n, Lx=float(width), Ly=float(HEIGHT))
    modal = RectangularModalFEM(nx, n, dt, Lx=float(width), Ly=float(HEIGHT))
    functions = initial_functions(width=width)
    x, y = direct.V.global_coordinates()
    rhs = np.stack([direct.E.T @ (direct.V.dx * f(x, y)).ravel() for f in functions])
    initial, _ = direct.sparse_factor(direct.M)(rhs)
    projected = modal.project(*functions)

    tile = LocalTile(2, n)
    kernel = tile.nullspace()
    tile_mass = kernel.T @ (tile.Mii @ kernel)
    modes = kernel @ solve_triangular(cholesky(tile_mass), np.eye(len(tile_mass)))
    model = RectangularDDModel(tile, modes, nx=nx, ny=n)
    expected_rank = len(tile.interior) - np.linalg.matrix_rank(tile.Bii.toarray())
    np.testing.assert_equal(model.r, expected_rank)
    np.testing.assert_allclose(modes.T @ (tile.Mii @ modes), np.eye(model.r), atol=OPERATOR_TOLERANCE, rtol=0.)
    np.testing.assert_allclose(tile.Bii @ modes, 0., atol=OPERATOR_TOLERANCE, rtol=0.)

    convection = RectangularConvection(model, projected)
    viscous = NU * model.project((direct.K @ projected.T).T)
    stepper = RectangularFusedStepper(model, dt, NU, viscous, convection, 1)
    trace = trace_pressure_indices(model)
    comparisons = dict.fromkeys((
        "fem_velocity_max_abs", "fem_pressure_max_abs", "dd_velocity_max_abs", "dd_trace_pressure_max_abs",
    ), 0.)
    constraints = {"initial_projection_max_abs": max_abs(initial - projected)}
    divergence = periodic_jump = 0.
    full_states = direct.evolve(initial, dt, steps)
    modal_states = modal.saved_states(projected, steps, 1)
    for step, ((reference, pressure), (modal_step, field, modal_pressure)) in enumerate(zip(full_states, modal_states, strict=True)):
        np.testing.assert_equal(step, modal_step)
        if step:
            stepper.step(prepare_next=step < steps)
        state, trace_pressure = stepper.state()
        dd_velocity = projected + model.decode(state)
        trace_reference = pressure[trace]
        differences = {
            "fem_velocity_max_abs": max_abs(field - reference),
            "fem_pressure_max_abs": max_abs(modal_pressure - pressure),
            "dd_velocity_max_abs": max_abs(dd_velocity - reference),
            "dd_trace_pressure_max_abs": max_abs(trace_pressure - (trace_reference - trace_reference.mean())),
        }
        require_tolerance(differences, ROLLOUT_TOLERANCE)
        for name, error in differences.items():
            comparisons[name] = max(comparisons[name], error)
        divergence = max(divergence, max_abs(weak_divergence(direct, field)), max_abs(weak_divergence(direct, dd_velocity)))
        for candidate in (field, dd_velocity):
            ids = direct.seams[0]
            lifted = (direct.P @ candidate.T).T
            periodic_jump = max(periodic_jump, max_abs(lifted[:, ids[0]] - lifted[:, ids[1]]))

    constraints.update(weak_divergence_max_abs=divergence, periodic_velocity_jump_max_abs=periodic_jump)
    require_tolerance(constraints, OPERATOR_TOLERANCE)
    np.testing.assert_equal(stepper.evaluations, steps)
    return {"mesh_rows_columns": [n, nx], "tiles_rows_columns": list(model.shape[:2]), "complete_interior_rank": model.r,
            "dt": dt, "steps": steps, "rollout_differences": comparisons, "constraints": constraints}


def verify_learned(family, width=1, dt=.0002, steps=7, stride=1):
    """Check frozen learned assembly and momentum balance during short advancement."""
    if family not in ("pod", "autoencoder"):
        raise ValueError(f"Unknown learned family: {family}")
    basis = FIXTURES / "basis.npz" if family == "pod" else None
    checkpoint = FIXTURES / "model.npz" if family == "autoencoder" else None
    options = Namespace(basis=basis, model=checkpoint, rank=40 if basis else None, width=width, dt=dt, stride=stride)
    model, fem, origin, reconstruct, stepper, metadata = prepare_reduced(options)

    rng = np.random.default_rng(60328)
    probe = rng.normal(scale=.001, size=model.shape)
    velocity = model.decode(probe)
    reconstructed = reconstruct(probe)
    nodal_load = rng.normal(size=origin.shape)
    trace = trace_pressure_indices(model)
    owners = np.concatenate((model._ii.ravel(), model._bb.ravel()))
    np.testing.assert_array_equal(np.sort(owners), np.arange(origin.size))

    def exact_load(state):
        return model.project(fem.convection(origin + reconstruct(state)))

    checks = {
        "projection_adjoint_max_abs": abs(float(np.vdot(probe, model.project(nodal_load)) - np.vdot(velocity, nodal_load))),
        "mass_assembly_max_abs": max_abs(model.mass(probe) - model.project((fem.M @ velocity.T).T)),
        "stiffness_assembly_max_abs": max_abs(model.stiffness(probe) - model.project((fem.K @ velocity.T).T)),
        "trace_divergence_max_abs": max_abs(model.divergence(probe) - weak_divergence(fem, velocity)[trace]),
        "nonlinear_correction_divergence_max_abs": max_abs(weak_divergence(fem, reconstructed - velocity)),
        "convection_load_max_abs": max_abs(metadata["load"](probe) - exact_load(probe)),
        "initial_divergence_max_abs": max_abs(weak_divergence(fem, origin)),
    }

    # Reconstruct the scheduled loads from the saved DD state and independent quadrature.
    viscous = fem.nu * model.project((fem.K @ origin.T).T)
    state, _ = stepper.state()
    history, loads, samples = [state.copy()], [], []
    balances, divergence = [], []
    for index in range(steps):
        if index % stride == 0:
            samples.append(exact_load(history[-1]))
            loads.append(samples[-1])
        elif index < stride:
            loads.append(exact_load(history[-1]))
        else:
            fraction = (index % stride) / stride
            loads.append(samples[-1] + fraction * (samples[-1] - samples[-2]))

        stepper.step(prepare_next=index + 1 < steps)
        state, pressure = stepper.state()
        if index == 0:
            change = state - history[-1]
            convection = loads[-1]
        else:
            change = 1.5 * state - 2. * history[-1] + .5 * history[-2]
            convection = 2. * loads[-1] - loads[-2]
        balance = model.mass(change) + dt * (
            fem.nu * model.stiffness(state) + viscous + convection - model.gradient(pressure)
        )
        balances.append(max_abs(balance))
        divergence.append(max_abs(weak_divergence(fem, origin + reconstruct(state))))
        history.append(state.copy())

    checks.update(startup_momentum_balance_max_abs=balances[0], bdf2_momentum_balance_max_abs=max(balances[1:]),
                  advanced_divergence_max_abs=max(divergence))
    require_tolerance(checks, OPERATOR_TOLERANCE)
    np.testing.assert_equal(stepper.evaluations, min(stride, steps) + (steps - 1) // stride)
    return {"family": family, "mesh_rows_columns": [model.ny, model.nx], "tiles_rows_columns": list(model.shape[:2]),
            "learned_rank": model.r - 3, "artifact_sha256": metadata["artifact_sha256"], "convection_evaluations": stepper.evaluations,
            "decoder_correction_max_abs": max_abs(reconstructed - velocity), "checks": checks}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--width", default=8, choices=(1, 2, 4, 8), type=int)
    parser.add_argument("--n", default=8, type=int)
    parser.add_argument("--steps", default=8, type=int)
    parser.add_argument("--learned", action="store_true", help="Also check both frozen fixture models on a unit-width box")
    args = parser.parse_args()
    if args.n < 4 or args.n % 2 or args.steps < 2:
        parser.error("Use an even mesh with at least four rows and at least two time steps.")
    if args.output.exists():
        raise FileExistsError(args.output)

    with threadpool_limits(limits=1):
        report = {
            "status": "passed",
            "initial": verify_initial(args.width),
            "recovery": verify_full_rank(width=args.width, n=args.n, steps=args.steps),
            "tolerances": {"initial": INITIAL_TOLERANCE, "operator": OPERATOR_TOLERANCE, "rollout": ROLLOUT_TOLERANCE},
            "source_sha256": solver_sources(),
            "verifier_sha256": sha256(Path(__file__)),
        }
        if args.learned:
            report["pod"] = verify_learned("pod")
            report["autoencoder"] = verify_learned("autoencoder", stride=3)
    write_json(args.output, report)
    print(f"Verified Kelvin–Helmholtz solver. Report saved to {args.output}")


if __name__ == "__main__":
    main()
