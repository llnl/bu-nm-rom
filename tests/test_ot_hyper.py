"""Small-grid reference checks for window hyper-reduction and admissibility."""
import numpy as np
import pytest

from athena_ot import BUILD
from ddom_ot import OTDDFOMModel
from vortex import initialize, pressure
from ot_graph import Graph
from ot_hyper import Config, HyperROM, window_positions
from ot_labels import AUTOENCODER, POD, display_name, forecast_file
from ot_pod import SharedPOD
from ot_windows import PositiveStep, Windows


native = pytest.mark.skipif(not (BUILD/"vortex/libot.so").exists(), reason="Build MHD first")


def problem():
    model = OTDDFOMModel(32, 32, 4, 4, vortex=True)
    q = initialize(model, [1., 3.])
    return model, q


def graph(name, depth, seed=72):
    random = np.random.default_rng(seed)
    widths = [4] + [8]*depth + [3]
    layers = [(random.normal(scale=.2, size=(b, a)), random.normal(scale=.1, size=b))
              for a, b in zip(widths, widths[1:])]
    layers[-1][0][:, ::2] = 0.
    return Graph(np.linspace(.8, 1.4, 4), layers, dict(activation=name, depth=depth))


@pytest.mark.parametrize("name, depth", [("silu", 1), ("tanh", 1), ("sigmoid", 3), ("silu", 2)])
def test_masked_tangent(name, depth):
    net = graph(name, depth)
    z, v = np.random.default_rng(4).normal(size=(2, 7, 4))
    _, jac = net.lift(z, jacobian=True)
    h = 1e-5
    fd = (net.lift(z+h*v)-net.lift(z-h*v))/(2*h)
    np.testing.assert_allclose(fd[:, 4:], (jac @ v[..., None])[..., 0], atol=1e-10)
    # BLAS can round a batch of identical rows differently from the singleton offset.
    np.testing.assert_allclose(net.lift(0*z), 0., atol=1e-15)


@native
def test_two_stage_windows_match_full_and_check_outside_samples():
    model, initial = problem()
    rng = np.random.default_rng(9)
    q = initial.copy()
    q[:, :4] += rng.normal(scale=.02, size=q[:, :4].shape)
    windows = Windows(model, [(0, 0), (7, 6), (31, 30)])
    dt = .002
    reference = model.to_fom_state((model.step(q, dt)-q)/dt)
    for value, (j, i) in zip(windows.rhs(q, dt), windows.origins):
        local = np.roll(reference, (-j, -i), axis=(1, 2))[:, :4, :4]
        np.testing.assert_allclose(value, local, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(windows.minima(q), [q[:, 0].min(), pressure(model, q).min()])
    q[10, 4, 4, 0] += 8
    np.testing.assert_allclose(windows.minima(q)[1], pressure(model, q).min(), atol=1e-12)
    assert windows.minima(q)[1] < 0
    q[11, 0, 1, 3] = np.nan
    assert not np.isfinite(windows.minima(q)).any()


@pytest.mark.parametrize("dimension", [0, 4])
@pytest.mark.parametrize("network", ["linear", "sparse"])
@native
def test_hyper_sampled_residual_and_forecast(network, dimension):
    model, initial = problem()
    rng = np.random.default_rng(2)
    basis = np.linalg.qr(rng.normal(size=(320, 7)))[0]
    pod = SharedPOD((8, 8), (1/32, 1/32), "curl", basis, np.ones(7))
    cfg = Config(8, 4, network, dimension, 6 if dimension else 1, 4)
    net = graph("tanh", 1) if network != "linear" else None
    modes = np.linalg.qr(rng.normal(size=(64, dimension)))[0] if dimension else None
    rom = HyperROM(model, initial, cfg, pod, net, modes)
    z = rng.normal(scale=.02, size=rom.shape)
    v = rng.normal(size=rom.shape)
    a, jac = rom.sampled(z, True)
    fields = model.to_fom_state(rom.decode(z)-initial)
    expected = np.stack([fields[:, j:j+4, i:i+4] for j, i in rom.sampler.origins])
    np.testing.assert_allclose(a, expected.reshape(a.shape), atol=1e-13)
    h = 1e-5
    fd = (rom.sampled(z+h*v)-rom.sampled(z-h*v))/(2*h)
    if dimension:
        jv = jac @ v
    else:
        jv = (jac @ v[..., None])[..., 0]
    np.testing.assert_allclose(jv, fd, atol=1e-10)
    q, z, info, coords = rom.forecast(2, collect=True)
    assert info["status"] == "ok" and info["time"] == pytest.approx(.02)
    assert info["min_pressure"] >= .04 and info["min_density"] >= .1
    np.testing.assert_allclose(rom.decode(coords[-1]), q, atol=1e-14)
    np.testing.assert_allclose(model.div_b(q), 0., atol=2e-13)
    q, _, report, _ = rom.forecast(schedule=[[.002, .003, .005]])
    assert report["status"] == "ok" and report["steps"] == 3
    with pytest.raises(ValueError, match="intervals"):
        rom.forecast(schedule=[[.002]])


@native
@pytest.mark.parametrize("nonlinear", [False, True])
def test_reduced_backtracking_and_fail_closed(nonlinear):
    model, initial = problem()
    sampler = Windows(model, [(0, 0)])
    guard = PositiveStep(sampler)
    guard.check_initial(initial)

    def decode(z):
        q = initial.copy()
        q[10, 0, 4, 3] -= 1.25*z[0]
        q[10, 3, 4, 4] -= 4*(z[0]**2 if nonlinear else z[0])
        return q

    q, z = guard.accept(decode, np.zeros(1), np.ones(1))
    assert guard.limited == 1 and 0 < z[0] < 1
    _, conservative = PositiveStep(sampler, refinements=0).accept(decode, np.zeros(1), np.ones(1))
    assert z[0] >= conservative[0]
    assert pressure(model, q).min() >= .04 and q[:, 0].min() >= .1
    np.testing.assert_allclose(q, decode(z))
    with pytest.raises(RuntimeError, match="positive"):
        PositiveStep(sampler, halvings=0).accept(decode, np.zeros(1), np.ones(1))
    with pytest.raises(FloatingPointError):
        guard.accept(decode, np.zeros(1), np.array([np.nan]))


def test_invalid_config_and_sampling():
    with pytest.raises(ValueError):
        Config(8, 4, steps=0)
    with pytest.raises(ValueError):
        window_positions(problem()[0], Config(8, 4, windows=20))


@pytest.mark.parametrize("family,old", [(POD, "DD-LS-ROM"), (AUTOENCODER, "DD-NM-ROM")])
def test_existing_forecasts_use_project_labels(tmp_path, family, old):
    assert display_name(old) == family
    path = tmp_path/f"{old}_011_p8_r20.npz"
    path.touch()
    assert forecast_file(tmp_path, family, 11, 8, 20, reading=True) == path
    current = forecast_file(tmp_path, family, 11, 8, 20)
    assert current.name == family.replace(" ", "_") + "_011_p8_r20.npz"
    current.touch()
    assert forecast_file(tmp_path, family, 11, 8, 20, reading=True) == current
