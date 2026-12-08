"""Independently check the 1D diffusion FEM and conforming DD-FEM operators."""
import json

import numpy as np

from diffusion import FEM, Reduced


def dense_assembly(elements, h, diffusivity):
    """Assemble P1 operators from their independent two-node element formulas."""
    mass = np.zeros((elements + 1, elements + 1))
    stiffness = np.zeros_like(mass)
    element_mass = (h / 6) * np.array([[2.0, 1.0], [1.0, 2.0]])
    element_stiffness = (diffusivity / h) * np.array([[1.0, -1.0], [-1.0, 1.0]])
    for element in range(elements):
        nodes = slice(element, element + 2)
        mass[nodes, nodes] += element_mass
        stiffness[nodes, nodes] += element_stiffness
    return mass, stiffness


def make_transform(local_elements, rank):
    x = np.linspace(0, 1, local_elements + 1)
    interior = np.sin(np.pi * x[1:-1, None] * np.arange(1, rank + 1))
    basis = np.pad(np.linalg.qr(interior, mode="reduced")[0], ((1, 1), (0, 0)))
    return np.column_stack((1 - x, x, basis))


def coordinate_map(tiles, rank):
    """Map conforming global reduced coordinates to each local tile's state."""
    indices = np.full((tiles, rank + 2), -1, dtype=int)
    indices[1:, 0] = np.arange(tiles - 1)
    indices[:-1, 1] = np.arange(tiles - 1)
    indices[:, 2:] = (tiles - 1) + np.arange(tiles * rank).reshape(tiles, rank)
    return indices, tiles * rank + tiles - 1


def assembled_transform(local_transform, indices, num_coordinates):
    local_elements = len(local_transform) - 1
    transform = np.zeros((len(indices) * local_elements + 1, num_coordinates))
    for tile, tile_indices in enumerate(indices):
        start = tile * local_elements
        for column, global_index in enumerate(tile_indices):
            if global_index >= 0:
                transform[start:start + local_elements + 1, global_index] = local_transform[:, column]
    # Interface rows are shared by adjacent tiles. Their only nonzero entry is
    # the endpoint lift corresponding to that tile boundary.
    num_interfaces = len(indices) - 1
    np.testing.assert_array_equal(transform[::local_elements][1:-1, :num_interfaces],
                                  np.eye(num_interfaces))
    return transform


def reduced_from_local(local_operator, indices, num_coordinates):
    result = np.zeros((num_coordinates, num_coordinates))
    for tile in indices:
        active = tile >= 0
        active_indices = tile[active]
        result[np.ix_(active_indices, active_indices)] += local_operator[np.ix_(active, active)]
    return result


def check_conformity(state, field, local_elements):
    if state[0, 0] != 0 or state[-1, 1] != 0:
        raise AssertionError("Physical endpoint coordinates changed")
    np.testing.assert_array_equal(state[:-1, 1], state[1:, 0])
    np.testing.assert_allclose(field[::local_elements][1:-1], state[:-1, 1], atol=2e-14, rtol=0)
    np.testing.assert_array_equal(field[[0, -1]], 0.0)


def check_reduced(tiles, local_elements, rank, h, diffusivity, dt, mass, stiffness, initial):
    local_transform = make_transform(local_elements, rank)
    reduced = Reduced(local_transform, tiles, h, diffusivity, dt)
    indices, num_coordinates = coordinate_map(tiles, rank)
    transform = assembled_transform(local_transform, indices, num_coordinates)
    projected_mass = transform.T @ mass @ transform
    projected_stiffness = transform.T @ stiffness @ transform
    assembled_mass = reduced_from_local(reduced.local_mass, indices, num_coordinates)
    assembled_stiffness = reduced_from_local(reduced.local_stiffness, indices, num_coordinates)
    np.testing.assert_allclose(assembled_mass, projected_mass, atol=2e-14, rtol=2e-13)
    np.testing.assert_allclose(assembled_stiffness, projected_stiffness, atol=2e-14, rtol=2e-13)
    np.linalg.cholesky(assembled_mass)
    np.linalg.cholesky(assembled_stiffness)

    state = reduced.project(initial)
    reconstructed = reduced.reconstruct(state)
    check_conformity(state, reconstructed, local_elements)

    # Recover the coordinates of the initializer it actually used. This verifies
    # time integration independently of the choice of field-to-state projection.
    direct_coordinates, *_ = np.linalg.lstsq(transform, reconstructed, rcond=None)
    np.testing.assert_allclose(transform @ direct_coordinates, reconstructed, atol=2e-14)
    lhs = projected_mass + dt * projected_stiffness
    energy = [float(reconstructed @ mass @ reconstructed)]
    step_max_error = 0.0
    identity_max_error = 0.0
    for _ in range(20):
        direct_coordinates = np.linalg.solve(lhs, projected_mass @ direct_coordinates)
        state = reduced.step(state)
        next_field = reduced.reconstruct(state)
        check_conformity(state, next_field, local_elements)
        expected = transform @ direct_coordinates
        step_max_error = max(step_max_error, float(np.max(np.abs(next_field - expected))))
        np.testing.assert_allclose(next_field, expected, atol=2e-13, rtol=2e-12)
        energy.append(float(next_field @ mass @ next_field))
        increment = next_field - reconstructed
        backward_euler_identity = (energy[-1] - energy[-2] + increment @ mass @ increment
                                   + 2 * dt * (next_field @ stiffness @ next_field))
        identity_max_error = max(identity_max_error, abs(float(backward_euler_identity)))
        reconstructed = next_field
    if np.any(np.diff(energy) > 2e-14) or identity_max_error > 2e-13:
        raise AssertionError("Backward Euler mass norm identity failed")
    return {
        "mass_assembly_max_error": float(np.max(np.abs(assembled_mass - projected_mass))),
        "stiffness_assembly_max_error": float(np.max(np.abs(assembled_stiffness - projected_stiffness))),
        "direct_step_max_error": step_max_error,
        "backward_euler_energy_identity_max_error": identity_max_error,
        "mass_norm_squared_initial": energy[0],
        "mass_norm_squared_final": energy[-1],
    }, reconstructed


def verify():
    tiles, local_elements = 4, 9
    elements = tiles * local_elements
    h, diffusivity, dt = 1 / elements, 0.07, 0.004
    fem = FEM(elements, h, diffusivity, dt)
    mass, stiffness = dense_assembly(elements, h, diffusivity)
    free_mass = mass[1:-1, 1:-1]
    free_stiffness = stiffness[1:-1, 1:-1]
    dofs = np.arange(1, elements)
    theta = 3 * np.pi / elements
    sine = np.sin(theta * dofs)
    eigenvalue = 12 * diffusivity * np.sin(theta / 2)**2 / (h**2 * (2 + np.cos(theta)))
    np.testing.assert_allclose(fem.mass(sine), free_mass @ sine, atol=2e-14, rtol=2e-13)
    np.testing.assert_allclose(free_stiffness @ sine, eigenvalue * free_mass @ sine,
                               atol=2e-14, rtol=2e-13)
    u = sine.copy()
    for _ in range(20):
        u = fem.step(u)
    exact_sine = (1 + dt * eigenvalue)**-20 * sine
    np.testing.assert_allclose(u, exact_sine, atol=2e-13, rtol=2e-12)

    two_element_h = 0.5
    two_element_mass, two_element_stiffness = dense_assembly(2, two_element_h, diffusivity)
    interior_mass = two_element_mass[1, 1]
    expected_interior = interior_mass / (interior_mass + dt * two_element_stiffness[1, 1])
    two_element_fem = FEM(2, two_element_h, diffusivity, dt)
    actual_interior = two_element_fem.step(np.ones(1))[0]
    np.testing.assert_allclose(actual_interior, expected_interior, atol=2e-14, rtol=0)

    x = np.linspace(0, 1, elements + 1)
    initial = np.sin(np.pi * x) + 0.35 * np.sin(5 * np.pi * x)
    initial[[0, -1]] = 0.0
    partial, _ = check_reduced(tiles, local_elements, 3, h, diffusivity, dt, mass, stiffness, initial)
    full, recovered = check_reduced(tiles, local_elements, local_elements - 1, h, diffusivity, dt,
                                    mass, stiffness, initial)
    expected = initial[1:-1].copy()
    for _ in range(20):
        expected = fem.step(expected)
    np.testing.assert_allclose(recovered[1:-1], expected, atol=2e-13, rtol=2e-12)

    return {
        "status": "passed",
        "elements": elements,
        "tiles": tiles,
        "steps": 20,
        "fom_discrete_sine_max_error": float(np.max(np.abs(u - exact_sine))),
        "two_element_fom_step_error": float(abs(actual_interior - expected_interior)),
        "partial_rank": partial,
        "full_rank": full,
        "full_rank_fom_max_error": float(np.max(np.abs(recovered[1:-1] - expected))),
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
