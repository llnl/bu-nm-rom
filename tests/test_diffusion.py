"""Checks for the standalone one-dimensional heat tutorial."""

import hashlib
import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from diffusion import FEM, Settings, run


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
