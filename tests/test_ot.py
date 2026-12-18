"""OT ownership, local flux assembly, constrained transport and time defects."""
import numpy as np
import pytest

from athena_ot import AthenaBlock, BUILD
from ddom_ot import OTDDFOMModel
from verify_ot import native_rhs, native_run, verify

native = pytest.mark.skipif(
    not (BUILD / "libot.so").exists(), reason="Run python ddrom-mhd/orszag-tang/build.py for Athena++ tests"
)


def test_ownership_and_periodic_corners():
    model = OTDDFOMModel(24, 16, 3, 2)
    q = np.arange(6 * 16 * 24).reshape(6, 16, 24)
    tiles = model.from_fom_state(q)
    assert tiles.shape == (6, 6, 8, 8)
    np.testing.assert_array_equal(tiles[4], q[:, 8:, 8:16])
    np.testing.assert_array_equal(model.to_fom_state(tiles), q)
    wrapped = np.pad(q, ((0, 0), (2, 3), (2, 3)), mode="wrap")
    for sid in range(6):
        y, x = 8 * (sid // 3), 8 * (sid % 3)
        np.testing.assert_array_equal(model._window(tiles, sid, 2, 3),
                                      wrapped[:, y:y+13, x:x+13])


def test_invalid_layout_and_shape():
    for nsub_x in (0, 5, 8):
        with pytest.raises(ValueError, match="tiles"):
            OTDDFOMModel(24, 16, nsub_x, 2)
    model = OTDDFOMModel(24, 16, 3, 2)
    with pytest.raises(ValueError, match="canonical"):
        model.from_fom_state(np.zeros((6, 24, 16)))
    with pytest.raises(ValueError, match="DD state"):
        model.rhs(np.zeros((6, 16, 24)), 0.001)


@native
@pytest.mark.parametrize("px, py", [(1, 1), (3, 1), (1, 2), (3, 2), (6, 5)])
def test_rhs_vs_native_cartesian_block(px, py):
    # Irregular data break the symmetries of OT. Generate face B as a discrete curl.
    model = OTDDFOMModel(24, 20, px, py, lx=1.375, ly=0.75, gamma=1.4)
    rng = np.random.default_rng(173)
    q = rng.uniform(-0.2, 0.2, size=(6, model.ny, model.nx))
    q[0] += 1
    q[3] += 2
    az = rng.normal(scale=0.001, size=q.shape[1:])
    q[4] = 0.2 + (np.roll(az, -1, axis=0) - az) / (model.ly / model.ny)
    q[5] = 0.1 - (np.roll(az, -1, axis=1) - az) / (model.lx / model.nx)
    tiles = model.from_fom_state(q)
    reference = AthenaBlock(model.nx, model.ny, model.lx, model.ly, model.gamma)
    dt = 0.002
    for order in (1, 2):
        r = model.rhs(tiles, dt, order)
        expected = native_rhs(reference, q, dt, order)
        np.testing.assert_allclose(model.to_fom_state(r), expected, rtol=0, atol=2e-12)
        np.testing.assert_allclose(r.sum(axis=(0, 2, 3)), 0, atol=2e-12)
        np.testing.assert_allclose(model.div_b(r), 0, atol=2e-12)
    np.testing.assert_allclose(model.div_b(model.step(tiles, dt)), 0, atol=2e-13)
    np.testing.assert_array_equal(model.to_fom_state(tiles), q)


@native
def test_uniform_state_and_invalid_inputs():
    model = OTDDFOMModel(16, 16, 2, 2)
    state = np.ones(model.shape)
    state[:, 3] = 4
    np.testing.assert_array_equal(model.rhs(state, 0.001), 0)
    for dt in (0, -1, np.nan):
        with pytest.raises(ValueError, match="positive dt"):
            model.rhs(state, dt)
    with pytest.raises(ValueError, match="order"):
        model.rhs(state, 0.001, order=3)
    for channel in (0, 3):
        bad = state.copy()
        bad[-1, channel, -1, -1] = 0
        with pytest.raises(ValueError, match="floor"):
            model.rhs(bad, 0.001)
    state[0, 4, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        model.rhs(state, 0.001)


@native
def test_trial_state_defects_against_native_operators():
    model = OTDDFOMModel(24, 24, 3, 3)
    dt = 0.0001
    old, new, steps = native_run(model, dt)
    assert steps == [dt]
    change = np.zeros_like(new)
    change[0, 8, 16] = 0.01
    trial = new + change
    x, y = model.from_fom_state(trial), model.from_fom_state(old)
    np.testing.assert_allclose(model.to_fom_state(model.residual(x, y, dt)),
                               change, rtol=0, atol=2e-14)
    block = AthenaBlock(model.nx, model.ny, model.lx, model.ly, model.gamma)
    expected = trial - old - dt * native_rhs(block, trial, dt, 2)
    np.testing.assert_allclose(model.to_fom_state(model.backward_euler_residual(x, y, dt)),
                               expected, rtol=0, atol=2e-14)


@native
@pytest.mark.regression
def test_evolved_ot_against_standalone_athena():
    verify()
