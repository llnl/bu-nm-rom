"""OT sparse assembly, tangent actions and the bu-nm-rom nonlinear solver."""
import numpy as np
import pytest
from scipy import sparse

from athena_ot import BUILD
from ddom_burgers.config import LinearSolverConfig, NewtonConfig
from ddom_burgers.fom.newton import solve_newton_time_step
from ddom_ot import OTDDFOMModel
from verify_jacobian import verify_columns, verify_evolved
from verify_ot import native_run

pytestmark = pytest.mark.skipif(
    not (BUILD / "libot.so").exists(), reason="Run python ddrom-mhd/orszag-tang/build.py for Athena++ tests"
)


@pytest.fixture
def case():
    m = OTDDFOMModel(12, 10, 3, 2, lx=1.25, ly=0.84, gamma=1.4)
    rng = np.random.default_rng(995)
    q = rng.uniform(-0.3, 0.3, m.shape)
    q[:, 0] += 1.1
    q[:, 3] += 1.6
    return m, q, rng.normal(size=m.shape)


def test_every_backward_euler_column():
    verify_columns()


@pytest.mark.regression
def test_athena_evolved_vortex_direction():
    verify_evolved()


@pytest.mark.parametrize("order, dt", [(1, 0.002), (2, 0.002), (2, 1e-5)])
def test_spatial_stencil_actions_and_conservation(case, order, dt):
    # A small dt exercises unsaturated CT weights whose derivatives are nonzero.
    m, q, v = case
    jac = m.rhs_jacobian(q, dt, order)
    assert sparse.isspmatrix_csr(jac) and jac.has_canonical_format
    action = (jac @ v.ravel()).reshape(m.shape)
    np.testing.assert_allclose(action, m.rhs_jvp(q, v, dt, order), rtol=1e-12, atol=1e-12)
    h = 5e-7
    fd = (m.rhs(q + h*v, dt, order) - m.rhs(q - h*v, dt, order)) / (2*h)
    np.testing.assert_allclose(action, fd, rtol=3e-7, atol=3e-7)
    np.testing.assert_allclose(action.sum(axis=(0, 2, 3)), 0, atol=3e-12)
    np.testing.assert_allclose(m.div_b(action), 0, atol=3e-12)


@pytest.mark.parametrize("nx, ny, px, py", [(12, 10, 3, 2), (4, 12, 1, 3), (12, 4, 3, 1)])
def test_single_block_permutation_and_periodic_aliases(nx, ny, px, py):
    ref = OTDDFOMModel(nx, ny)
    m = OTDDFOMModel(nx, ny, px, py)
    q = np.random.default_rng(23).uniform(-0.2, 0.2, (6, ny, nx))
    q[0] += 1.0
    q[3] += 2.0
    dt = 0.001
    a = ref.backward_euler_jacobian(ref.from_fom_state(q), dt)
    b = m.backward_euler_jacobian(m.from_fom_state(q), dt)
    perm = m.from_fom_state(np.arange(q.size).reshape(q.shape)).astype(int).ravel()
    delta = b - a[perm][:, perm]
    np.testing.assert_allclose(delta.data, 0, atol=2e-14)
    v = np.random.default_rng(29).normal(size=m.shape)
    np.testing.assert_allclose(b @ v.ravel(), m.backward_euler_jvp(m.from_fom_state(q), v, dt).ravel(),
                               rtol=2e-13, atol=2e-13)


def test_explicit_vl2_trial_and_old_directions(case):
    m, q, v = case
    dt, h = 0.002, 5e-7
    new = q + 0.01
    dnew = (m.residual(new + h*v, q, dt) - m.residual(new - h*v, q, dt)) / (2*h)
    np.testing.assert_allclose(m.residual_jacobian() @ v.ravel(), dnew.ravel(), atol=1e-9)
    dold = (m.residual(new, q + h*v, dt) - m.residual(new, q - h*v, dt)) / (2*h)
    np.testing.assert_allclose(-m.step_jvp(q, v, dt), dold, rtol=2e-7, atol=2e-8)


def test_two_phase_cache_ownership_and_lifetime(case):
    m, q, v = case
    dt = 0.002
    expected = m.backward_euler_jvp(q, v, dt)
    _, stale = m.assemble_residual_phase(q, q, t_new=dt, dt=dt)
    _, current = m.assemble_residual_phase(q, q, t_new=dt, dt=dt)
    q[:] = 0.0
    with pytest.raises(RuntimeError, match="stale"):
        m.assemble_jacobian_phase(stale)
    with pytest.raises(ValueError, match="different"):
        OTDDFOMModel(12, 10, 3, 2, lx=1.25, ly=0.84, gamma=1.4).assemble_jacobian_phase(current)
    jac = m.assemble_jacobian_phase(current).jacobian
    np.testing.assert_allclose(jac @ v.ravel(), expected.ravel(), rtol=1e-12, atol=1e-12)
    with pytest.raises(RuntimeError, match="consumed"):
        m.assemble_jacobian_phase(current)


@pytest.mark.regression
def test_existing_newton_driver_solves_ot_step():
    m = OTDDFOMModel(12, 12, 3, 3)
    initial, _, _ = native_run(m, 0.003)
    q = m.from_fom_state(initial)
    dt = 0.003
    result = solve_newton_time_step(
        m, q.ravel(), t_new=dt, dt=dt, newton_config=NewtonConfig(),
        linear_solver_config=LinearSolverConfig(),
    )
    assert result.status == "converged", result.failure_reason
    assert len(result.records) > 0
    updated = result.state.reshape(m.shape)
    residual = m.backward_euler_residual(updated, q, dt)
    assert np.linalg.norm(residual) < 1e-10
    np.testing.assert_allclose(m.div_b(updated), m.div_b(q), atol=1e-12)
