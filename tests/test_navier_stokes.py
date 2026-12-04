"""Small deterministic tests for the periodic, stabilized Navier–Stokes example."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal


@pytest.fixture(scope="module")
def navier_stokes_modules():
    from ddrom import NS_ddrom_core
    from fom import NS_fom_core

    return NS_fom_core, NS_ddrom_core


def _stencils(field, hx, hy):
    x_plus = np.roll(field, -1, axis=0)
    x_minus = np.roll(field, 1, axis=0)
    y_plus = np.roll(field, -1, axis=1)
    y_minus = np.roll(field, 1, axis=1)
    return (
        (x_plus - x_minus) / (2 * hx),
        (y_plus - y_minus) / (2 * hy),
        (x_plus + x_minus - 2 * field) / hx**2
        + (y_plus + y_minus - 2 * field) / hy**2,
    )


def test_periodic_stencil_on_rectangular_grid(navier_stokes_modules):
    fom, _ = navier_stokes_modules
    nx, ny, lx, ly = 7, 5, 2.5, 1.2
    field = np.random.default_rng(31).normal(size=(nx, ny))
    operators = fom.build_2d_fd_operators(nx, ny, lx, ly)
    expected = _stencils(field, lx / (nx - 1), ly / (ny - 1))
    for operator, derivative in zip(operators, expected):
        assert_allclose(operator @ field.ravel(), derivative.ravel(), atol=2e-13, rtol=0)
        assert_allclose(operator @ np.ones(nx * ny), 0, atol=2e-13, rtol=0)


@pytest.mark.parametrize("tau", [0.0, 0.007])
def test_residual_jacobian_and_domain_assembly(navier_stokes_modules, tau):
    fom, dd = navier_stokes_modules
    nx, ny, lx, ly = 6, 9, 2.0, 1.3
    n = nx * ny
    hx, hy = lx / (nx - 1), ly / (ny - 1)
    dt, nu = 0.13, 0.08
    rng = np.random.default_rng(57)
    state = rng.normal(size=(3, nx, ny))
    prev_u, prev_v, fx, fy = rng.normal(size=(4, nx, ny))
    dx, dy, lap = fom.build_2d_fd_operators(nx, ny, lx, ly)
    linear = fom.build_I_dt_minus_nu_Lap(lap, dt, nu)
    tau_lap = tau * lap if tau else None

    def evaluate(fields):
        u, v, p = fields.reshape(3, n)
        convection = fom.build_convective_op(u, v, dx, dy)
        residual = fom.get_R(
            u, v, p, dx, dy, linear, convection, prev_u.ravel(),
            prev_v.ravel(), fx.ravel(), fy.ravel(), dt, tau_lap,
        )
        return residual, fom.get_dRdw(u, v, linear, dx, dy, convection, tau_lap)

    u, v, p = state
    du_x, du_y, lap_u = _stencils(u, hx, hy)
    dv_x, dv_y, lap_v = _stencils(v, hx, hy)
    dp_x, dp_y, lap_p = _stencils(p, hx, hy)
    expected = np.stack([
        (u - prev_u) / dt - nu * lap_u + u * du_x + v * du_y + dp_x - fx,
        (v - prev_v) / dt - nu * lap_v + u * dv_x + v * dv_y + dp_y - fy,
        du_x + dv_y - tau * lap_p,
    ])
    residual, jacobian = evaluate(state)
    assert_allclose(residual, expected.ravel(), atol=1e-13, rtol=0)

    # Central differences recompute the velocity-dependent convection operator.
    eps = 2e-6
    for component in range(3):
        direction = np.zeros_like(state)
        direction[component] = rng.normal(size=(nx, ny))
        plus, _ = evaluate(state + eps * direction)
        minus, _ = evaluate(state - eps * direction)
        assert_allclose(
            jacobian @ direction.ravel(), (plus - minus) / (2 * eps),
            atol=2e-8, rtol=0,
        )

    augmented_jac, augmented_residual = fom.augment_kkt_mean_zero_pressure(
        jacobian, residual, p.ravel(), n,
    )
    gauge = np.r_[np.zeros(2 * n), np.full(n, 1 / n)]
    assert_array_equal(augmented_jac[:-1, :-1].toarray(), jacobian.toarray())
    assert_array_equal(augmented_jac.toarray()[-1], np.r_[gauge, 0.0])
    assert_array_equal(augmented_jac.toarray()[:-1, -1], -gauge)
    assert_array_equal(augmented_residual[:-1], residual)
    assert augmented_residual[-1] == pytest.approx(p.mean(), abs=1e-15)

    partition = dd.DDPartition(nx, ny, 3, 3)
    adapter = dd.NSLocalOpsAdapter(
        partition, dx, dy, linear, dd.build_local_residual_and_jac, tau_lap,
    )
    adapter.set_state(prev_u, prev_v, fx, fy, dt)
    assembled_rows = []
    for sid, mapping in enumerate(partition.maps):
        rows = mapping.rows_i
        assembled_rows.extend(rows)
        halo = mapping.S_i
        assert_array_equal(halo[partition.row_pos_in_S[sid]], rows)
        global_rows = np.concatenate([rows + component * n for component in range(3)])
        global_cols = np.concatenate([halo + component * n for component in range(3)])
        local_state = state.reshape(3, n)[:, halo].ravel()
        local_res, local_jac = adapter.residual_jacobian(sid, local_state)
        assert_allclose(local_res, residual[global_rows], atol=1e-13, rtol=0)
        assert_allclose(
            local_jac.toarray(), jacobian[global_rows][:, global_cols].toarray(),
            atol=1e-13, rtol=0,
        )
        outside = np.setdiff1d(np.arange(3 * n), global_cols)
        assert_allclose(jacobian[global_rows][:, outside].toarray(), 0, atol=0, rtol=0)
    assert_array_equal(np.sort(assembled_rows), np.arange(n))
    # Opposite edges in both directions contribute to the first tile's halo.
    assert (nx - 1) * ny in partition.S[0]
    assert ny - 1 in partition.S[0]


@pytest.mark.parametrize(
    "nsub_x,nsub_y,first_tile_directions",
    [
        (3, 1, {0: 0, 1: 2, 2: 1}),
        (1, 3, {0: 0, 1: 4, 2: 3}),
        (1, 1, {0: 0}),
    ],
)
def test_periodic_partition_with_singleton_axis(
    navier_stokes_modules, nsub_x, nsub_y, first_tile_directions,
):
    _, dd = navier_stokes_modules
    nx, ny = 6, 9
    partition = dd.DDPartition(nx, ny, nsub_x, nsub_y)
    assert partition.maps[0].pattern_by_blk == first_tile_directions
    assert set(partition.lidx_template_by_dir) == set(first_tile_directions.values())
    for sid, mapping in enumerate(partition.maps):
        # Build the periodic five-point halo by shifting an ownership mask.
        owned = partition.owner == sid
        halo_mask = owned.copy()
        for axis in range(2):
            halo_mask |= np.roll(owned, 1, axis=axis) | np.roll(owned, -1, axis=axis)
        assert_array_equal(mapping.rows_i, np.flatnonzero(owned.ravel()))
        assert_array_equal(mapping.S_i, np.flatnonzero(halo_mask.ravel()))
        for source_tile, direction in mapping.pattern_by_blk.items():
            local_indices = partition.lidx_template_by_dir[direction]
            assert_array_equal(
                partition.rows[source_tile][local_indices],
                mapping.S_i[mapping.cols_by_blk[source_tile]],
            )


def _shear_problem():
    nx, ny, lx, ly = 6, 9, 2.0, 1.2
    dt, nu, tau = 0.05, 0.1, 0.025
    nt = 5
    mode = 3  # One full period in each of the three y tiles.
    phase = 2 * np.pi * mode * np.arange(ny) / ny
    shear = np.broadcast_to(np.cos(phase), (nx, ny))
    hy = ly / (ny - 1)
    decay = nu * 4 * np.sin(np.pi * mode / ny)**2 / hy**2

    def forcing(t, x, y):
        # The discrete shear has no advective term and zero divergence.
        return np.stack([(1 + t) * shear, np.zeros_like(y)], axis=-1)

    expected = []
    amplitude = 0.0
    for step in range(1, nt + 1):
        amplitude = (amplitude + dt * (1 + step * dt)) / (1 + dt * decay)
        expected.append(amplitude * shear)
    return (nx, ny, lx, ly, nt, dt, nu, tau), forcing, shear, np.asarray(expected)


def _check_shear_history(result, expected, nt):
    velocity, pressure, steps, iterations, _ = result
    assert steps == list(range(1, nt + 1, 2))
    assert 0 < iterations <= 7 * nt
    assert_allclose(np.asarray(velocity)[..., 0], expected[::2], atol=3e-10, rtol=0)
    assert_allclose(np.asarray(velocity)[..., 1], 0, atol=3e-10, rtol=0)
    assert_allclose(pressure, 0, atol=3e-10, rtol=0)


@pytest.mark.regression
def test_fom_advances_manufactured_discrete_shear(navier_stokes_modules):
    fom, _ = navier_stokes_modules
    settings, forcing, _, expected = _shear_problem()
    result = fom.run_fom_simulation(*settings, forcing_fun=forcing, save_every=2)
    _check_shear_history(result, expected, settings[4])


@pytest.mark.regression
@pytest.mark.parametrize("solver", ["dense", "sparse"])
def test_shared_rank_one_ddrom_preserves_discrete_shear(navier_stokes_modules, solver):
    fom, dd = navier_stokes_modules
    settings, forcing, shear, expected = _shear_problem()
    nx, ny, lx, ly, nt, dt, nu, tau = settings
    nsub_x, nsub_y = 3, 3
    partition = dd.DDPartition(nx, ny, nsub_x, nsub_y)
    dx, dy, lap = fom.build_2d_fd_operators(nx, ny, lx, ly)
    linear = fom.build_I_dt_minus_nu_Lap(lap, dt, nu)
    local_shear = shear.ravel()[partition.rows[0]]
    local_shear = (local_shear / np.linalg.norm(local_shear))[:, None]
    local_constant = np.ones_like(local_shear) / np.sqrt(local_shear.size)
    velocity_u = dd.make_linear_manifold_with_dir_subnets(
        local_shear, None, partition.lidx_template_by_dir,
    )
    velocity_v_and_pressure = dd.make_linear_manifold_with_dir_subnets(
        local_constant, None, partition.lidx_template_by_dir,
    )
    manifold = dd.VarSeparatedManifoldPack(
        velocity_u, velocity_v_and_pressure, velocity_v_and_pressure, 1, 1, 1,
    )
    result = dd.run_dd_nm_rom(
        *settings, nsub_x, nsub_y, partition, dx, dy, linear, lap,
        forcing_fun=forcing, manifold=manifold, solver=solver,
        save_every=2, pmean_penalty=1.0,
    )
    _check_shear_history(result, expected, nt)
