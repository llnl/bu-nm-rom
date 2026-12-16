"""Two fast tile updates for the conforming 1D diffusion example."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from diffusion import Reduced, TridiagonalFactor, local_matrix_action


class ModalReduced:
    """Diagonalize the tile interior while keeping the endpoint lifts fixed."""

    def __init__(self, transform, tiles, h, diffusivity, dt):
        if tiles < 3 or transform.shape[1] < 3:
            raise ValueError("Use at least three tiles and one interior mode")
        self.tiles = tiles
        self.elements = len(transform) - 1
        mass_action = local_matrix_action(2 * h / 3, h / 6, transform)
        stiffness_action = local_matrix_action(2 * diffusivity / h, -diffusivity / h, transform)
        mass = transform.T @ mass_action
        stiffness = transform.T @ stiffness_action

        # Q^T M_zz Q = I and Q^T K_zz Q = diag(eigenvalues).
        self.eigenvalues, rotation = eigh(stiffness[2:, 2:], mass[2:, 2:])
        interior = transform[:, 2:] @ rotation
        interior_mass_action = mass_action[:, 2:] @ rotation
        self.transform = np.column_stack((transform[:, :2], interior))
        self.mass_action = np.column_stack((mass_action[:, :2], interior_mass_action))
        self.projection_factor = cho_factor(interior.T @ interior_mass_action)

        mass_bz = mass[:2, 2:] @ rotation
        system_bz = (mass[:2, 2:] + dt * stiffness[:2, 2:]) @ rotation
        system_bb = mass[:2, :2] + dt * stiffness[:2, :2]
        self.inverse_diagonal = 1 / (1 + dt * self.eigenvalues)
        self.particular_from_boundary = np.ascontiguousarray(mass_bz * self.inverse_diagonal)
        self.interior_from_boundary = np.ascontiguousarray(system_bz * self.inverse_diagonal)
        self.ports_from_interior = np.ascontiguousarray((mass_bz - self.interior_from_boundary).T)
        self.ports_from_boundary = mass[:2, :2] - self.particular_from_boundary @ system_bz.T

        schur = system_bb - self.interior_from_boundary @ system_bz.T
        self.interface_factor = TridiagonalFactor(
            np.full(tiles - 1, schur[0, 0] + schur[1, 1]),
            np.full(tiles - 2, schur[0, 1]),
        )

    project = Reduced.project
    reconstruct = Reduced.reconstruct

    def step(self, state):
        """Advance one backward Euler step using diagonal interior solves."""
        boundary, interior = state[:, :2], state[:, 2:]
        particular = interior * self.inverse_diagonal + boundary @ self.particular_from_boundary
        ports = boundary @ self.ports_from_boundary + interior @ self.ports_from_interior

        interface_rhs = ports[:-1, 1] + ports[1:, 0]
        endpoints = np.zeros(self.tiles + 1)
        endpoints[1:-1] = self.interface_factor.solve(interface_rhs)
        boundary = np.column_stack((endpoints[:-1], endpoints[1:]))
        return np.column_stack((boundary, particular - boundary @ self.interior_from_boundary))


class PrepackedReduced(Reduced):
    """Precompute the dense map from the old tile state to condensed data."""

    def __init__(self, transform, tiles, h, diffusivity, dt):
        super().__init__(transform, tiles, h, diffusivity, dt)
        # The row-state map produces [condensed endpoint RHS, particular interior].
        particular = cho_solve(self.interior_factor, self.local_mass[:, 2:].T).T
        ports = self.local_mass[:, :2] - particular @ self.boundary_from_interior.T
        self.step_map = np.column_stack((ports, particular))

    def step(self, state):
        """Advance one backward Euler step with the precomputed dense map."""
        packed = state @ self.step_map
        interface_rhs = packed[:-1, 1] + packed[1:, 0]
        endpoints = np.zeros(self.tiles + 1)
        endpoints[1:-1] = self.interface_factor.solve(interface_rhs)
        packed[:, 0] = endpoints[:-1]
        packed[:, 1] = endpoints[1:]
        packed[:, 2:] -= packed[:, :2] @ self.interior_from_boundary.T
        return packed
