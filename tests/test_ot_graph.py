"""Checks for nonlinear DD, resolution transfer and paired performance metrics."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ddom_ot import OTDDFOMModel
from ot_baselines import prolong
from ot_graph import Graph, GraphProjection
from ot_pod import SharedPOD
from run_ot_pareto import models, patch_ranks, predict, summarize


def example(zero=False):
    rng = np.random.default_rng(721)
    m = OTDDFOMModel(12, 8, 3, 2)
    modes = np.linalg.qr(rng.normal(size=(80, 5)))[0]
    pod = SharedPOD((4, 4), (1/12, 1/8), "curl", modes, np.ones(5))
    layers = [(rng.normal(scale=.15, size=(out, inp)), rng.normal(scale=.1, size=out))
              for inp, out in [(3, 7), (7, 7), (7, 2)]]
    if zero:
        layers[-1][0].fill(0.)
    graph = Graph(np.array([.7, 1., 1.3]), layers, {})
    state = rng.normal(size=m.shape)
    return GraphProjection(m, state, pod, graph, tol=1e-9), rng


def test_graph_physical_jacobian_and_adjoint():
    proj, rng = example()
    m = proj.rom.fom
    v = proj.rom.pod.decoder(m)
    z, dz = rng.normal(size=(2, proj.linear.rom.size))
    y, jac = proj.graph.lift(z.reshape(-1, 3), jacobian=True)
    np.testing.assert_array_equal(proj.decode(z*0).ravel(), proj.rom.reference)
    np.testing.assert_allclose(proj.gram(y).ravel(), v.T @ (v @ y.ravel()), atol=1e-13)
    np.testing.assert_allclose(proj.decode(z).ravel(), proj.rom.reference + v @ y.ravel(), atol=1e-13)
    h = 1e-5
    # Previous state and dt are fixed in the VL2 defect, so only the decoder varies.
    fd = (proj.decode(z+h*dz)-proj.decode(z-h*dz)).ravel()/(2*h)
    jv = v @ proj.tangent(jac, dz).ravel()
    assert np.linalg.norm(fd-jv) < 1e-9*np.linalg.norm(jv)
    test = rng.normal(size=jv.shape)
    jt = proj.transpose(jac, (v.T @ test).reshape(y.shape))
    np.testing.assert_allclose(test @ jv, jt @ dz, atol=1e-13)
    np.testing.assert_allclose(m.div_b(jv.reshape(m.shape)), 0., atol=1e-13)


def test_graph_projection_matches_manifold_and_stationary_off_manifold():
    proj, rng = example()
    z = rng.normal(size=proj.linear.rom.size)
    start = np.zeros_like(z)
    target = proj.decode(z)
    state, solution = proj.project(target, start)
    np.testing.assert_allclose(solution, z, atol=1e-8)
    np.testing.assert_allclose(state, target, atol=1e-8)
    target += rng.normal(scale=.02, size=state.shape)
    state, coeff = proj.project(target, start)
    assert np.linalg.norm(state-target) < np.linalg.norm(proj.decode(start)-target)
    _, jac = proj.graph.lift(coeff.reshape(-1, 3), jacobian=True)
    v = proj.rom.pod.decoder(proj.rom.fom)
    grad = proj.transpose(jac, (v.T @ (state-target).ravel()).reshape(-1, 5))
    assert np.linalg.norm(grad) < 1e-8 and proj.cg_iterations > 0
    np.testing.assert_array_equal(start, 0.)


def test_graph_with_zero_correction_matches_linear_projection():
    proj, rng = example(zero=True)
    target = rng.normal(size=proj.rom.fom.shape)
    state, z = proj.project(target, rng.normal(size=proj.linear.rom.size))
    expected, coeff = proj.linear.project(target)
    np.testing.assert_allclose(state, expected, atol=1e-12)
    np.testing.assert_allclose(z, coeff, atol=1e-12)


def test_exclude_training_trajectories(tmp_path):
    proj, _ = example()
    proj.rom.pod.save(tmp_path/"p4_r3.pod.npz")
    arrays = {"scale": proj.graph.scale, "meta": json.dumps({"patch": 4, "train": [0, 120]})}
    for i, (w, b) in enumerate(proj.graph.layers):
        arrays[f"w{i}"], arrays[f"b{i}"] = w, b
    np.savez(tmp_path/"p4_r3.graph.npz", **arrays)
    with pytest.raises(ValueError, match="disjoint"):
        models(tmp_path, 4, 3, [11, 120])
    pod, graph = models(tmp_path, 4, 3, [11, 60])
    assert pod.rank == 5 and graph.rank == 3


@pytest.mark.parametrize("factor", [2, 4, 8])
def test_transfer_preserves_averages_face_fluxes_and_divergence(factor):
    n = 8
    rng = np.random.default_rng(75)
    q = rng.normal(size=(6, n, n))
    a = rng.normal(size=(n, n))
    q[4] = np.roll(a, -1, 0)-a+.3
    q[5] = a-np.roll(a, -1, 1)-.2
    fine = prolong(q, factor)
    blocks = fine.reshape(6, n, factor, n, factor)
    np.testing.assert_allclose(blocks[:4].mean((2, 4)), q[:4], atol=2e-14)
    np.testing.assert_allclose(blocks[4, :, :, :, 0].mean(1), q[4], atol=2e-14)
    np.testing.assert_allclose(blocks[5, :, 0].mean(2), q[5], atol=2e-14)
    m = OTDDFOMModel(n*factor, n*factor)
    np.testing.assert_allclose(m.div_b(m.from_fom_state(fine)), 0., atol=1e-12)
    q[4, 0, 0] += .01
    with pytest.raises(ValueError, match="divergence-free"):
        prolong(q, factor)


def test_paired_summary_and_pareto_dominance():
    rows = []
    for name, errors, cpu in [("ref", [0, 0], [10, 20]), ("fast", [.03, .04], [1, 5]),
                              ("tie", [.03, .04], [1, 5]), ("slow", [.03, .04], [2, 6]),
                              ("bad", [.06, .06], [1, 5]), ("partial", [0], [1]),
                              ("failed", [0, 0], [1, 1])]:
        for i, (e, t) in enumerate(zip(errors, cpu)):
            rows.append(dict(name=name, family=name, case=i, relative_error=e, cpu=t,
                             speedup=[10, 20][i]/t, status="failed" if name=="failed" and i else "ok"))
    summary = {s["name"]: s for s in summarize(rows, [0, 1])}
    assert set(summary) == {"ref", "fast", "tie", "slow", "bad"}
    assert {n for n, s in summary.items() if s["pareto"]} == {"ref", "fast", "tie"}
    assert summary["fast"]["speedup"] == 5.
    assert summary["fast"]["error"] == pytest.approx(.05/np.sqrt(2))


def test_rank_plan():
    assert patch_ranks([8, 16, 32], 20, None) == {8: 20, 16: 20, 32: 20}
    plan = patch_ranks([8, 16, 32], 20, 20480)
    assert plan == {8: 5, 16: 20, 32: 80}
    assert all((512//p)**2*r == 20480 for p, r in plan.items())
    with pytest.raises(ValueError, match="Budget"):
        patch_ranks([8], 20, 20000)


@pytest.mark.parametrize("nonlinear", [True, False])
def test_forecast_uses_own_history_and_reports_failure(monkeypatch, nonlinear):
    proj, rng = example()
    m = proj.rom.fom
    q0 = np.zeros(m.shape)
    q0[:, 0], q0[:, 3] = 1., 2.
    case = SimpleNamespace(model=m, frames=4, frame={0: q0}.__getitem__,
                           intervals=lambda: [[.004, .006], [.01], [.01]])
    expected = [q0]
    for i in range(3):
        increment = rng.normal(scale=1e-3, size=proj.linear.rom.size)
        if nonlinear:
            delta = proj.decode(increment).ravel()
        else:
            delta = proj.linear.rom.decode_global(increment)
        expected.append(q0+(delta-proj.rom.reference).reshape(q0.shape))
    steps = []

    def advance(self, state, dt):
        np.testing.assert_allclose(state, expected[len(steps)], atol=1e-7)
        steps.append(dt)
        if len(steps) == 4:
            raise ValueError("stage failed")
        return expected[len(steps)]

    monkeypatch.setattr(OTDDFOMModel, "step", advance)
    args = case, proj.rom.pod, proj.graph, nonlinear, 1
    result, z, info = predict(*args, forecast_frames=2)
    assert steps == [.004, .006, .01] and info["status"] == "ok"
    np.testing.assert_allclose(result, m.to_fom_state(expected[-1]), atol=1e-7)
    steps.clear()
    result, z, info = predict(*args, forecast_frames=3)
    assert result is None and z is None and info["status"] == "failed"
    assert info["failed_step"] == 4 and info["failed_time"] == pytest.approx(.03)
