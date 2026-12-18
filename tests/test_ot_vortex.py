"""Parameterized MHD initialization, solver pin and reduced predictions."""
import hashlib

import h5py
import numpy as np
import pytest

from athena_ot import BUILD
from ddom_ot import OTDDFOMModel
from vortex import catalog, initialize, layouts, parameters, pressure
from vortex_native import NativeCase
from ot_admissibility import Admissibility
from ot_pod import SharedPOD, fit_shared_pod
from ot_rom import OTDDROMModel
from run_vortex import run
from run_vortex_tiled import Projection, rollout

native = pytest.mark.skipif(not (BUILD / "vortex/libot.so").exists(),
                            reason="Run python ddrom-mhd/orszag-tang/build.py --vortex")


def test_manifests():
    np.testing.assert_equal(catalog().shape, (121, 2))
    # Fingerprints of the ordered parameter arrays and split labels checked
    # against the two ideal-ot-athena manifests at 09e6d6c.
    for n, digest in [(3, "e03f302644add3b92b836bcf28df2640c7c5f6119bc8cff78b2bc2a064f66b6a"),
                      (6, "dfe3f7449b29a565a57fb95b63efd6727c8c05317db35bb1b78608c0c9ca9743")]:
        a, labels = layouts(n)
        assert hashlib.sha256(a.astype("<f8").tobytes()+",".join(labels).encode()).hexdigest() == digest
        assert np.unique(a.reshape(len(a), -1), axis=0).shape[0] == len(a)
    assert list(layouts(3)[1][[0, 1, 2, 5]]) == ["train", "train", "train", "test"]
    assert np.all(layouts(6)[1] == "test")


def test_single_vortex_and_uniform_tiling():
    m = OTDDFOMModel(40, 40, 2, 2)
    pair = (0.84, 8/3)
    q = initialize(m, pair)
    rho, mx, my, _, bx, by = m.to_fom_state(q)
    p = 1 / (m.gamma * pair[0]**2)
    np.testing.assert_allclose(pressure(m, q), p, atol=1e-14)
    np.testing.assert_allclose(rho, 1)
    angle = 2*np.pi*(np.arange(40)+0.5)/40
    np.testing.assert_allclose(mx[:, 0], -np.sin(angle))
    np.testing.assert_allclose(my[0], np.sin(angle))
    np.testing.assert_allclose(bx, np.sqrt(2*p/pair[1])*mx)
    np.testing.assert_allclose(by[0], np.sqrt(2*p/pair[1])*np.sin(2*angle))
    wide = OTDDFOMModel(80, 40, 4, 2, lx=2)
    tiled = initialize(wide, [[pair, pair]])
    np.testing.assert_allclose(wide.to_fom_state(tiled), np.tile(m.to_fom_state(q), (1, 1, 2)),
                               rtol=0, atol=2e-14)


@pytest.mark.parametrize("n", [3, 6])
def test_calibrated_tiled_state(n):
    m = OTDDFOMModel(n*40, n*40, n, n, lx=n, ly=n)
    for tiles in layouts(n)[0]:
        state = initialize(m, tiles)
        np.testing.assert_allclose(parameters(m, state), tiles, rtol=2e-13)
        assert abs(m.div_b(state)).max() < 3e-13
        assert pressure(m, state).min() > 0
    with pytest.raises(ValueError, match="transition"):
        initialize(m, tiles, width=0.1)


def test_native_case_uses_faces_and_terminal_time(tmp_path):
    case = NativeCase(tmp_path, 3, 0, 8)
    case.folder.mkdir()
    with h5py.File(case.folder / "MHD.state.00000.athdf", "w") as f:
        f.attrs["VariableNames"] = np.array("dens Etot mom1 mom2 Bcc1 Bcc2 B1 B2".split(), "S")
        f.attrs["Time"] = 0.0
        f["hydro"] = np.broadcast_to(np.arange(8.0)[:, None, None, None, None], (8, 1, 1, 24, 24))
    np.testing.assert_array_equal(case.frame(0)[0, :, 0, 0], [0, 2, 3, 1, 6, 7])
    log = case.folder / "native.log"
    log.write_text("".join(f"cycle={i} time={0.005*i} dt=0.005\n" for i in range(601)))
    np.testing.assert_equal(np.asarray(case.intervals()), np.full((300, 2), 0.005))
    log.write_text(log.read_text().replace("cycle=7 ", "cycle=8 "))
    with pytest.raises(ValueError, match="cycle"):
        case.intervals()


@native
@pytest.mark.parametrize("dt", [0.002, 1e-5])
def test_vortex_jacobian(dt):
    m = OTDDFOMModel(8, 8, 2, 2, vortex=True)
    rng = np.random.default_rng(995)
    q = rng.uniform(-0.3, 0.3, m.shape)
    q[:, 0] += 1.1
    q[:, 3] += 1.6
    v = rng.normal(size=m.shape)
    h = 5e-7
    fd = (m.rhs(q+h*v, dt) - m.rhs(q-h*v, dt)) / (2*h)
    jvp = m.rhs_jvp(q, v, dt)
    np.testing.assert_allclose(jvp, fd, atol=3e-7, rtol=3e-7)
    np.testing.assert_allclose(m.rhs_jacobian(q, dt) @ v.ravel(), jvp.ravel(), atol=1e-12)
    jac = m.backward_euler_jacobian(q, dt)
    np.testing.assert_allclose(jac @ v.ravel(), (v - dt*fd).ravel(), atol=1e-9)


@native
def test_vl2_projection_and_rejection(monkeypatch):
    m = OTDDFOMModel(8, 8, 2, 2, vortex=True)
    q = initialize(m, (1, 3))
    target = m.step(q, 0.002)
    pod = fit_shared_pod(m, [q, target], 3)
    rom = OTDDROMModel(m, q, pod)
    projection = Projection(rom)
    info, state, z = next(rollout(projection, [[0.002]]))
    assert info["cycle"] == 1
    np.testing.assert_allclose(z, rom.encode_global(target), atol=1e-13)
    np.testing.assert_allclose(rom.decoder.T @ (state-target).ravel(), 0, atol=1e-13)
    np.testing.assert_allclose(m.div_b(state), 0, atol=1e-13)
    bad = state.copy()
    bad[:, 3] = -1
    monkeypatch.setattr(projection, "project", lambda _: (bad, z))
    result, = rollout(projection, [[0.002], [0.001]])
    assert result[0]["min_pressure"] < 0 and result[1:] == (None, None)


def test_pressure_constraint_gradient_at_tile_corners():
    m = OTDDFOMModel(8, 8, 2, 2)
    q = initialize(m, (1, 3))
    rng = np.random.default_rng(209)
    phi, _ = np.linalg.qr(rng.normal(size=(80, 6)))
    pod = SharedPOD((4, 4), (1/8, 1/8), "curl", phi, np.ones(6))
    rom = OTDDROMModel(m, q, pod)
    correction = Admissibility(Projection(rom))
    trial = q.copy()
    trial[:, 3, -1, -1] -= 1
    a, _ = correction._inequalities(trial)
    dz = rng.normal(size=24)
    direction = (rom.decoder @ dz).reshape(m.shape)
    h = 1e-6
    dp = (pressure(m, trial+h*direction) - pressure(m, trial-h*direction))/(2*h)
    expected = dp[pressure(m, trial) < correction.pressure]/(m.gamma-1)
    np.testing.assert_allclose(a @ dz, expected, rtol=1e-8, atol=1e-9)


def test_repair_changes_coordinates_and_preserves_curl():
    m = OTDDFOMModel(8, 8, 2, 2)
    q = initialize(m, (1, 3))
    phi = np.zeros((5, 4, 4, 2))
    phi[0, :, :, 0] = 0.25
    phi[3, :, :, 1] = 0.25
    pod = SharedPOD((4, 4), (1/8, 1/8), "curl", phi.reshape(-1, 2), np.ones(2))
    rom = OTDDROMModel(m, q, pod)
    correction = Admissibility(Projection(rom))
    z = np.zeros(8)
    z[0], z[3] = -4.5, -5
    state, fixed = correction.correct(rom.decode_global(z).reshape(m.shape), z)
    assert np.min(state[:, 0]) >= correction.density
    assert np.min(pressure(m, state)) >= correction.pressure
    assert correction.steps == 1 and correction.iterations >= 2
    np.testing.assert_array_equal(rom.decode_global(fixed), state.ravel())
    np.testing.assert_allclose(m.div_b(state), 0, atol=1e-13)
    np.testing.assert_array_equal(fixed[4:], 0)


@native
def test_bisect_failed_predictor(monkeypatch):
    model = OTDDFOMModel(8, 8, 2, 2, vortex=True)
    q = initialize(model, (1, 3))
    pod = fit_shared_pod(model, [q, model.step(q, 0.002)], 3)
    projection = Projection(OTDDROMModel(model, q, pod))
    expected, = rollout(projection, [[0.001, 0.001]])
    original = OTDDFOMModel.step

    def limited(m, state, dt):
        if dt > 0.001:
            raise ValueError("Density or gas pressure reached an Athena++ floor")
        return original(m, state, dt)

    monkeypatch.setattr(OTDDFOMModel, "step", limited)
    info, state, _ = next(rollout(projection, [[0.002]], subcycle=True))
    assert info["time"] == 0.002 and info["cycle"] == 2 and info["retries"] == 1
    np.testing.assert_array_equal(state, expected[1])
    failed, = rollout(projection, [[0.02]], subcycle=True)
    assert failed[0]["retries"] == 4 and failed[1:] == (None, None)


@native
@pytest.mark.regression
def test_implicit_transfer(tmp_path):
    rows = run(tmp_path, steps=4, ranks=[8])
    assert len(rows) == 4 and rows[-1]["relative_error"] < 0.1
    assert max(row["max_div_b"] for row in rows) < 1e-12
    with np.load(tmp_path / "reference.npz") as ref:
        assert not np.any(np.all(ref["train"] == ref["test"], axis=1))
        assert ref["time"][-1] == 0.04
