"""Checks for the standalone one-dimensional heat tutorial."""

import hashlib
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from diffusion import FEM, Settings, run
from optimized_solvers import ModalReduced, PrepackedReduced
from verify import assembled_transform, check_conformity, coordinate_map, dense_assembly


def test_fem_converges_to_manufactured_heat_solution():
    """With dt proportional to h², both discretization errors are second order."""
    diffusivity = 0.1
    final_time = 1 / 16
    wave_number = 2 * np.pi
    errors = []
    for elements in (16, 32, 64):
        h = 1 / elements
        dt = h**2 / 4
        x = h * np.arange(1, elements)
        initial = np.sin(wave_number * x)
        expected = np.exp(-diffusivity * wave_number**2 * final_time) * initial
        fem = FEM(elements, h, diffusivity, dt)
        state = initial.copy()
        for _ in range(round(final_time / dt)):
            state = fem.step(state)
        errors.append(np.linalg.norm(state - expected) / np.linalg.norm(expected))

    refinement_factors = np.asarray(errors[:-1]) / errors[1:]
    np.testing.assert_allclose(refinement_factors, 4, rtol=0.05)


def p1_squared_norm(fields, h):
    """Integrate the squared nodal interpolant exactly over each element."""
    a = fields[:, :-1]
    b = fields[:, 1:]
    return h * np.sum(a**2 + a * b + b**2, axis=1) / 3


@pytest.mark.regression
def test_rank_eight_workflow_reconstructs_fem_frames(tmp_path):
    settings = Settings(tiles=6, elements=32, rank=8, steps=120,
                        training_parents=8, save_every=10, repeats=1)
    output = tmp_path / "rank-eight"
    with threadpool_limits(limits=1):
        run(output, settings)

    metadata = json.loads((output / "results.json").read_text())
    field_archive = output / "results.npz"
    assert metadata["results_sha256"] == hashlib.sha256(field_archive.read_bytes()).hexdigest()
    assert metadata["full_free_dofs"] == 191
    assert metadata["reduced_free_dofs"] == 53
    assert metadata["reduced_shared_interface_dofs"] == 5

    with np.load(field_archive, allow_pickle=False) as archive:
        time, full, reduced = (archive[key] for key in ("t", "full", "reduced"))
        snapshots, basis = (archive[key] for key in ("local_snapshots", "local_basis"))
        assert full.shape == reduced.shape == (13, 193)
        np.testing.assert_allclose(time, np.arange(13) * settings.dt * settings.save_every)
        assert snapshots.shape == (104, 33)
        assert basis.shape == (33, 8)
        np.testing.assert_array_equal(snapshots[:, [0, -1]], 0)
        np.testing.assert_array_equal(basis[[0, -1]], 0)
        np.testing.assert_allclose(basis.T @ basis, np.eye(8), atol=1e-12)
        np.testing.assert_array_equal(full[:, [0, -1]], 0)
        np.testing.assert_array_equal(reduced[:, [0, -1]], 0)
        np.testing.assert_allclose(
            reduced[0, ::settings.elements], full[0, ::settings.elements], atol=1e-13,
        )

        h = 1 / settings.elements
        full_energy = p1_squared_norm(full, h)
        reduced_energy = p1_squared_norm(reduced, h)
        assert np.all(np.diff(full_energy) < 0)
        assert np.all(np.diff(reduced_energy) < 0)
        relative_error = np.sqrt(p1_squared_norm(reduced - full, h) / full_energy)
        assert np.max(relative_error) < 1e-5
        np.testing.assert_allclose(
            np.max(relative_error), metadata["relative_errors"]["maximum_relative_l2"], rtol=1e-10,
        )


@pytest.mark.regression
@pytest.mark.parametrize("solver_type", [ModalReduced, PrepackedReduced])
@pytest.mark.parametrize("rank", [3, 8])
def test_optimized_solver_matches_dense_global_backward_euler(solver_type, rank):
    tiles, local_elements = 4, 9
    h, diffusivity, dt = 1 / local_elements, 0.03, 0.002
    rng = np.random.default_rng(57391)
    local_x = np.linspace(0, 1, local_elements + 1)
    interior = np.linalg.qr(rng.normal(size=(local_elements - 1, rank)))[0]
    transform = np.column_stack((1 - local_x, local_x, np.pad(interior, ((1, 1), (0, 0)))))
    total_elements = tiles * local_elements
    initial = np.r_[0., rng.normal(size=total_elements - 1), 0.]

    mass, stiffness = dense_assembly(total_elements, h, diffusivity)
    indices, coordinates = coordinate_map(tiles, rank)
    trial = assembled_transform(transform, indices, coordinates)
    global_mass = trial.T @ mass @ trial
    global_system = trial.T @ (mass + dt * stiffness) @ trial
    independent = np.r_[initial[local_elements:-1:local_elements], np.zeros(tiles * rank)]
    # Hold the shared traces fixed and project the interior in the global mass norm.
    interior_trial = trial[:, tiles - 1:]
    independent[tiles - 1:] = np.linalg.solve(
        global_mass[tiles - 1:, tiles - 1:], interior_trial.T @ mass @ (initial - trial @ independent),
    )

    solver = solver_type(transform, tiles, h, diffusivity, dt)
    state = solver.project(initial)
    np.testing.assert_array_equal(state[:-1, 1], initial[local_elements:-1:local_elements])
    for _ in range(13):
        field = solver.reconstruct(state)
        np.testing.assert_allclose(field, trial @ independent, atol=2e-12, rtol=2e-12)
        check_conformity(state, field, local_elements)
        previous = state.copy()
        next_state = solver.step(state)
        np.testing.assert_array_equal(state, previous)
        state = next_state
        independent = np.linalg.solve(global_system, global_mass @ independent)
