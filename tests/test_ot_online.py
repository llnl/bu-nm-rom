"""End-to-end standalone DD solver checks with synthetic, nonproprietary weights."""
import json
import subprocess

import numpy as np
import pytest

from athena_ot import BUILD
from ddom_ot import OTDDFOMModel
from export_online import export
from vortex import catalog, initialize, pressure
from ot_hyper import Config, HyperROM, load_trial
from ot_pod import SharedPOD
from run_online import invoke
from verify_online import symmetry


EXE = BUILD/"vortex/ot_online"
pytestmark = pytest.mark.skipif(not EXE.exists(), reason="Build with --vortex --online")


def trial(tmp_path, net, n=32):
    rng = np.random.default_rng(621)
    model = OTDDFOMModel(n, n, n//8, n//8, vortex=True)
    folder = tmp_path/"p8_r4"
    folder.mkdir()
    pod = SharedPOD((8, 8), (1/n, 1/n), "curl",
                    np.linalg.qr(rng.normal(size=(320, 7)))[0], np.ones(7))
    pod.save(folder/"pod.npz")
    info = dict(train=[0, 120], rank=4, patch=8)
    (folder/"training.json").write_text(json.dumps(info))
    modes = np.linalg.qr(rng.normal(size=(model.shape[0]*4, 5)))[0]
    np.savez(folder/"spatial.npz", modes=modes)
    if net != "linear":
        depth = {"tanh": 1, "silu": 2, "sigmoid": 3}[net]
        arrays = dict(meta=json.dumps(dict(info, depth=depth, activation=net)),
                      scale=np.linspace(.4, .8, 4))
        sizes = [4]+[8]*depth+[3]
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            arrays[f"w{i}"] = rng.normal(scale=.25, size=(b, a))
            arrays[f"b{i}"] = rng.normal(scale=.1, size=b)
        arrays[f"w{depth}"][:, ::2] = 0
        np.savez(folder/f"{net}.npz", **arrays)
    cfg = Config(8, 4, net, 5, 6, 4, 2)
    path = tmp_path/"model.ot"
    export(path, cfg, tmp_path, n)
    return path, cfg, model


@pytest.mark.parametrize("net", ["linear", "tanh", "sigmoid", "silu"])
def test_cpp_vs_python(tmp_path, net):
    path, cfg, m = trial(tmp_path, net)
    q0 = initialize(m, catalog()[24])
    py = HyperROM(m, q0, cfg, *load_trial(tmp_path, cfg, 24))
    expected, _, info, _ = py.forecast(2)
    q, result = invoke(path, 24, 2, 4, executable=EXE)
    assert info["status"] == result["status"] == "ok"
    assert result["time"] == pytest.approx(.02)
    np.testing.assert_allclose(q, expected, atol=2.e-11, rtol=1.e-11)
    np.testing.assert_allclose(m.div_b(q), 0., atol=2.e-13)
    assert pressure(m, q).min() > .04


def test_native_grid_symmetry_and_moving_reference(tmp_path):
    assert symmetry(32, 79, EXE) < 1.e-12
    path, cfg, m = trial(tmp_path, "silu")
    q, info = invoke(path, 79, 2, 4, (24, 1, .3, .5), EXE)
    assert info["status"] == "ok" and info["steps"] == 2 and info["macro_steps"] > 2
    assert pressure(m, q).min() > 0
    np.testing.assert_allclose(m.div_b(q), 0., atol=1.e-12)
    predictor, ctrl = invoke(path, 79, 2, 4, (24, 0, .3, .5), EXE)
    assert info["macro_steps"] == ctrl["macro_steps"] and ctrl["steps"] == 0
    assert np.linalg.norm(q-predictor) > 1.e-8


def test_half_domain_trajectory_against_full_grid(tmp_path):
    path, _, m = trial(tmp_path, "linear")
    actual, info = invoke(path, 24, 10, 4, (32, 0, .3, .5), EXE)
    assert info["status"] == "ok" and not info["recovered"]
    q = initialize(m, catalog()[24])
    time, steps = 0., 0
    for target in np.arange(1, 11)*.01:
        while target-time > 1.e-14:
            rho, mx, my, _, bx, by = m.to_fom_state(q)
            b2 = (.5*(bx+np.roll(bx,-1,1)))**2 + (.5*(by+np.roll(by,-1,0)))**2
            gas = pressure(m, q)
            speed = np.maximum(abs(mx),abs(my))/rho + np.sqrt((m.gamma*gas+b2)/rho)
            dt = min(target-time, .3/(32*speed.max()))
            q = m.step(q, dt)
            time += dt
            steps += 1
    assert info["macro_steps"] == steps
    np.testing.assert_allclose(actual, q, atol=2.e-11, rtol=2.e-11)


@pytest.mark.parametrize("strategy", ["guard-low", "retract", "retract-low"])
def test_direct_positivity_options(tmp_path, strategy):
    path, _, _ = trial(tmp_path, "linear")
    expected, default = invoke(path, 79, 2, 4, executable=EXE)
    actual, info = invoke(path, 79, 2, 4, (strategy,), EXE)
    assert info["status"] == default["status"] == "ok"
    np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-14)


def test_reject_training_or_corrupt_input(tmp_path):
    path, _, _ = trial(tmp_path, "linear")
    out = tmp_path/"state"
    for index, msg in [(0, "training"), (79, "Truncated")]:
        if index == 79:
            path.write_bytes(path.read_bytes()[:-128])
        result = subprocess.run([EXE, path, str(index), "1", "4", out],
                                capture_output=True, text=True)
        assert result.returncode == 1 and msg in result.stderr and not out.exists()
