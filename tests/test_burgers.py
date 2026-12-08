"""Tiny deterministic checks of Burgers finite-volume and decomposition paths."""

import numpy as np
import pytest

from ddom_burgers.config import BoundaryConfig, LinearSolverConfig, NewtonConfig
from ddom_burgers.ddfom import BurgersDDFOMModel
from ddom_burgers.ddrom import (
    BurgersDDROMModel, GaussNewtonConfig, IdentityManifold, ReducedLinearSolverConfig,
    solve_gauss_newton_time_step,
)
from ddom_burgers.ddrom.manifolds import AffinePODManifold
from ddom_burgers.fom.model import BurgersFOMModel
from ddom_burgers.fom.newton import solve_newton_time_step
from ddom_burgers.grid import CellCenteredGrid
from ddom_burgers.indexing import DDStateLayout, StateLayout, SubdomainLayout


PERIODIC = BoundaryConfig("periodic")
MIXED = BoundaryConfig(
    west="periodic",
    east="periodic",
    south="homogeneous_dirichlet",
    north="homogeneous_neumann",
)
DIRICHLET = BoundaryConfig("homogeneous_dirichlet")
DT = 0.021
NU = 0.037


@pytest.fixture
def grid():
    return CellCenteredGrid(-1, 2, 0, 1, Nx=6, Ny=4)


def assemble(model, new, old):
    evaluation, cache = model.assemble_residual_phase(new, old, t_new=DT, dt=DT)
    jacobian = model.assemble_jacobian_phase(cache).jacobian
    return evaluation.residual, jacobian


def test_subdomain_layout_strips_and_canonical_roundtrip(grid):
    partition = SubdomainLayout(grid, nsub_x=3, nsub_y=2)
    layout = DDStateLayout(partition)
    u = np.arange(24, dtype=float).reshape(4, 6)
    v = 100 + u
    canonical = StateLayout(Nx=6, Ny=4).pack(u, v)

    tile_cells = ([0, 1, 6, 7], [2, 3, 8, 9], [4, 5, 10, 11],
                  [12, 13, 18, 19], [14, 15, 20, 21], [16, 17, 22, 23])
    expected = np.concatenate([
        np.r_[indices, 100 + np.asarray(indices)] for indices in tile_cells
    ])
    np.testing.assert_array_equal(layout.from_canonical(canonical), expected)
    np.testing.assert_array_equal(layout.to_canonical(expected), canonical)
    np.testing.assert_array_equal(partition.side_owned_global_indices(4, "west"), [14, 20])
    np.testing.assert_array_equal(partition.side_owned_global_indices(4, "north"), [20, 21])
    np.testing.assert_array_equal(partition.owned_global_indices(2), tile_cells[2])


def test_rejects_invalid_decomposition_and_unpaired_periodic_boundary(grid):
    with pytest.raises(ValueError, match="not exactly divisible"):
        SubdomainLayout(grid, nsub_x=4, nsub_y=2)
    with pytest.raises(ValueError, match="periodic.*pair"):
        BoundaryConfig(
            west="periodic", east="homogeneous_neumann",
            south="homogeneous_dirichlet", north="homogeneous_dirichlet",
        )


@pytest.mark.parametrize("boundary", [PERIODIC, MIXED, DIRICHLET])
def test_ddfom_assembly_matches_canonical_fom_across_seams(grid, boundary):
    fom = BurgersFOMModel(grid, boundary, nu=NU, epsilon_up=0.05)
    dd = BurgersDDFOMModel(grid, SubdomainLayout(grid, 3, 2), boundary, nu=NU, epsilon_up=0.05)
    rng = np.random.default_rng(142)
    old, new = rng.uniform(-0.4, 0.4, size=(2, 2 * grid.N))

    residual, jacobian = assemble(fom, new, old)
    dd_residual, dd_jacobian = assemble(dd, dd.from_fom_state(new), dd.from_fom_state(old))
    # Mapping a canonical index vector determines the exact DD row/column permutation.
    canonical_indices = np.arange(2 * grid.N, dtype=float)
    gather = dd.to_fom_state(canonical_indices).astype(int)
    np.testing.assert_allclose(dd.to_fom_state(dd_residual), residual, rtol=0, atol=2e-14)
    np.testing.assert_allclose(
        dd_jacobian.toarray()[np.ix_(gather, gather)], jacobian.toarray(), rtol=0, atol=3e-14,
    )


@pytest.mark.parametrize("decomposed", [False, True], ids=["fom", "ddfom"])
def test_backward_euler_jacobian_matches_central_differences(grid, decomposed):
    if decomposed:
        model = BurgersDDFOMModel(grid, SubdomainLayout(grid, 3, 2), MIXED, nu=NU, epsilon_up=0.05)
    else:
        model = BurgersFOMModel(grid, MIXED, nu=NU, epsilon_up=0.05)
    rng = np.random.default_rng(2921)
    old, new = rng.uniform(-0.43, 0.43, size=(2, 2 * grid.N))
    _, jacobian = assemble(model, new, old)

    # Check every column, including both fields at physical and tile boundaries.
    h = 2e-6
    differences = []
    for direction in np.eye(new.size):
        plus, _ = model.assemble_residual_phase(new + h * direction, old, t_new=DT, dt=DT)
        minus, _ = model.assemble_residual_phase(new - h * direction, old, t_new=DT, dt=DT)
        differences.append((plus.residual - minus.residual) / (2 * h))
    np.testing.assert_allclose(jacobian.toarray(), np.column_stack(differences), rtol=3e-7, atol=3e-9)


def test_jacobian_cache_cannot_be_reused_or_carried_across_residuals(grid):
    model = BurgersFOMModel(grid, MIXED)
    state = np.zeros(2 * grid.N)
    _, stale = model.assemble_residual_phase(state, state, t_new=DT, dt=DT)
    _, current = model.assemble_residual_phase(state, state, t_new=DT, dt=DT)
    with pytest.raises(RuntimeError, match="stale"):
        model.assemble_jacobian_phase(stale)
    model.assemble_jacobian_phase(current)
    with pytest.raises(RuntimeError, match="consumed"):
        model.assemble_jacobian_phase(current)


@pytest.mark.regression
@pytest.mark.parametrize("decomposed", [False, True], ids=["fom", "ddfom"])
def test_periodic_shear_newton_march_matches_discrete_diffusion(grid, decomposed):
    smoothing = 0.018
    if decomposed:
        model = BurgersDDFOMModel(
            grid, SubdomainLayout(grid, 3, 2), PERIODIC, nu=NU, epsilon_up=smoothing,
        )
        from_canonical, to_canonical = model.from_fom_state, model.to_fom_state
    else:
        model = BurgersFOMModel(grid, PERIODIC, nu=NU, epsilon_up=smoothing)
        from_canonical = to_canonical = np.asarray

    # u(y) with v=0 has no physical advection. At a y face the smoothed
    # upwind flux is epsilon/2 * (u_below - u_above), adding epsilon*dy/2
    # to the viscosity in the discrete Laplacian for this shear.
    shear = 0.4 * np.sin(2 * np.pi * (np.arange(grid.Ny) + 0.5) / grid.Ny)
    initial = np.r_[np.repeat(shear, grid.Nx), np.zeros(grid.N)]
    eigenvalue = 4 * np.sin(np.pi / grid.Ny) ** 2 / grid.dy**2
    effective_viscosity = NU + smoothing * grid.dy / 2
    decay = 1 / (1 + DT * effective_viscosity * eigenvalue)
    state = from_canonical(initial)
    for n in range(1, 4):
        result = solve_newton_time_step(
            model, state, t_new=n * DT, dt=DT,
            newton_config=NewtonConfig(
                absolute_residual_tolerance=1e-12, relative_residual_tolerance=1e-12,
            ),
            linear_solver_config=LinearSolverConfig(),
        )
        assert result.status == "converged", result.failure_reason
        state = result.state
        np.testing.assert_allclose(to_canonical(state), decay**n * initial, rtol=0, atol=2e-12)


def test_affine_pod_projection_and_decoder_jacobian():
    mean = np.array([1.0, -2.0, 3.0])
    basis = np.array([[0.6, 0.0], [0.8, 0.0], [0.0, 1.0]])
    orthogonal = np.array([-0.8, 0.6, 0.0])
    model = AffinePODManifold(mean, basis)
    coordinates = np.array([2.0, -0.5])
    field = mean + np.array([1.2, 1.6, -0.5])
    np.testing.assert_allclose(model.encode(field + 3 * orthogonal), coordinates, atol=2e-15)
    decoded, jacobian = model.decode_and_jacobian(coordinates)
    np.testing.assert_allclose(decoded, field, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(jacobian, basis)
    with pytest.raises(ValueError, match="orthonormal"):
        AffinePODManifold(mean, 2 * basis)


@pytest.mark.regression
def test_identity_ddrom_gauss_newton_matches_ddfom_newton(grid):
    dd = BurgersDDFOMModel(
        grid, SubdomainLayout(grid, 3, 2), MIXED, nu=NU, epsilon_up=0.05,
    )
    identity = IdentityManifold(dd.decomposition.N_local)
    rom = BurgersDDROMModel(dd, identity, identity)
    physical = dd.from_fom_state(np.random.default_rng(924).uniform(-0.35, 0.35, 2 * grid.N))
    reduced = rom.encode_global(physical)
    np.testing.assert_array_equal(rom.decode_global(reduced), physical)

    newton = NewtonConfig(absolute_residual_tolerance=1e-12, relative_residual_tolerance=1e-12)
    gauss_newton = GaussNewtonConfig(
        absolute_gradient_tolerance=1e-12,
        relative_gradient_tolerance=1e-12,
        relative_residual_change_tolerance=0.0,
        hessian_symmetry_tolerance=1e-12,
        max_iterations=10,
    )
    for n in range(1, 4):
        full_step = solve_newton_time_step(
            dd, physical, t_new=n * DT, dt=DT,
            newton_config=newton, linear_solver_config=LinearSolverConfig(),
        )
        reduced_step, decoded, _ = solve_gauss_newton_time_step(
            rom, reduced, rom.decode_global(reduced), t_new=n * DT, dt=DT,
            gauss_newton_config=gauss_newton,
            linear_solver_config=ReducedLinearSolverConfig("dense_direct"),
        )
        assert full_step.status == "converged", full_step.failure_reason
        assert reduced_step.status == "converged", reduced_step.failure_reason
        assert decoded is not None
        np.testing.assert_allclose(decoded, full_step.state, rtol=0, atol=3e-12)
        physical, reduced = full_step.state, reduced_step.state
