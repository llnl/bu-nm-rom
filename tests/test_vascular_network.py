"""Physics, projection and trajectory checks for the compliant vessel tree."""

import json
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from vascular_flow import Solver, Tree, balance, errors, operators, pulse, train, tree

RESULTS = Path(__file__).resolve().parents[1] / "ddrom-biology/vascular-network/results"
DT = 1 / 160
N = 32


@pytest.fixture(scope="module")
def local_model():
    return train(N)


def test_tree_connectivity_and_outlets():
    net = tree(4)
    assert len(net.area) == 15
    assert_array_equal(net.terminal > 0, np.arange(15) >= 7)
    parents = np.arange(14) // 2
    assert_allclose(net.curves[1:, 0], net.curves[parents, -1])
    assert np.all(net.area[1:] < net.area[parents])
    assert balance(np.ones((2, 1, N + 1))) == 0
    q = np.zeros((2, 3, N + 1))
    q[1, :, 0] = [0, 1, 2]
    q[1, 0, -1] = 2.5
    assert balance(q) == 0.5


def test_zero_resistance_leaf_counts_towards_outlet_error():
    net = tree(2)
    net.terminal[1] = 0
    q = np.ones((1, 3, 5))
    p = np.ones((1, 3, 4))
    result = q.copy()
    result[0, 1, -1] = 2
    assert_allclose(errors(net, (q, p), (result, p))["outlet_flow"], 1 / np.sqrt(2))


def test_independent_endpoint_gradients():
    x = np.linspace(0, 1, 5)
    basis = np.column_stack([(1 - x) ** 2, x])
    _, grad, pressure, *_ = operators(4, basis)
    assert_allclose(pressure @ grad.toarray(), np.diff(basis, axis=0), atol=1e-14)


def test_mass_and_discrete_gradient():
    mass, grad, *_ = operators(N)
    x = np.linspace(0, 1, N + 1)
    assert_allclose(mass.sum(), 1)
    assert_allclose(mass.diagonal()[[0, -1]], 0.5 / N)
    assert_allclose(grad @ x, np.full(N, 1 / N))
    assert_allclose(grad @ np.ones_like(x), 0)


def test_local_basis_and_quadrature(local_model):
    basis, (ids, weights) = local_model
    assert_array_equal(basis[[0, -1]], np.eye(2, 5))
    assert_allclose(basis[:, 2:].T @ basis[:, 2:], np.eye(3), atol=1e-12)
    assert len(np.unique(ids)) == len(ids) <= 8
    assert np.all(weights > 0)
    mass, grad, pressure, values, weighted = operators(N, basis, (ids, weights))
    full_mass, full_grad, *_ = operators(N)
    assert_allclose(mass.toarray(), basis.T @ (full_mass @ basis), atol=1e-14)
    assert_allclose(pressure @ grad.toarray(), full_grad @ basis, atol=1e-13)
    assert_allclose(values, basis[ids])
    assert_allclose(weighted, weights[:, None] * basis[ids])


@pytest.mark.parametrize(
    "ids,weights",
    [([1, 1], [1, 1]), ([0, 33], [1, 1]), ([0], [-1]), ([0], [np.nan]), ([], [])],
)
def test_reject_invalid_rule(local_model, ids, weights):
    with pytest.raises(ValueError, match="Quadrature"):
        Solver(tree(1), N, DT, local_model[0], (ids, weights))


def test_invalid_inputs(local_model):
    with pytest.raises(ValueError, match="levels"):
        tree(0)
    with pytest.raises(ValueError, match="time step"):
        Solver(tree(), N, 0)
    with pytest.raises(ValueError, match="Rank"):
        train(N, N, 8)
    with pytest.raises(ValueError, match="endpoint"):
        Solver(tree(), N, DT, local_model[0][:, ::-1])
    solver = Solver(tree(2), N, DT)
    with pytest.raises(ValueError, match="stride"):
        solver.run([1.0], save=0)
    with pytest.raises(ValueError, match="single tube"):
        solver.run([1.0], outlet=[0.0])


@pytest.mark.parametrize("reduced", [False, True])
def test_output_stride_and_restart(local_model, reduced):
    solver = Solver(tree(3), N, DT, *(local_model if reduced else ()))
    inlet = pulse(np.arange(1, 80) * DT)
    for dense, saved in zip(solver.run(inlet), solver.run(inlet, 4)):
        assert_allclose(saved, dense[3::4], rtol=0, atol=1e-12)
    for field in solver.run(np.zeros(8)):
        assert_array_equal(field, 0)


@pytest.mark.regression
@pytest.mark.parametrize("flow", [0.3, -0.3])
def test_steady_pressure_drop(flow):
    """Analytic steady solution exercises terminal resistance and signed drag."""
    tube = Tree(np.array([0.2]), np.ones(1), np.array([2.0]))
    drop = 0.2 * (0.8 * flow + 0.7 * flow * abs(flow))
    inlet = 2 * flow + drop
    q, p = Solver(tube, N, DT).run(np.full(1600, inlet), 1600)
    assert_allclose(q, flow, atol=1e-10, rtol=0)
    assert_allclose(p[0, 0], inlet - drop * (np.arange(N) + 0.5) / N, atol=1e-9, rtol=0)


@pytest.mark.regression
def test_full_rank_recovery_and_conservation(local_model):
    net = tree(3)
    inlet = pulse(np.arange(1, 161) * DT)
    basis, rule = local_model
    square = np.column_stack([basis[:, :2], np.eye(N + 1)[:, 1:-1]])
    full = Solver(net, N, DT).run(inlet)
    recovered = Solver(net, N, DT, square).run(inlet)
    for x, y in zip(full, recovered):
        assert_allclose(x, y, rtol=0, atol=1e-10)
    for q, p in [
        full,
        recovered,
        Solver(net, N, DT, basis).run(inlet),
        Solver(net, N, DT, basis, rule).run(inlet),
    ]:
        assert balance(q) < 1e-10
        storage = 0.22 * net.area * net.length / N
        dp = np.diff(p, axis=0, prepend=np.zeros_like(p[:1]))
        assert_allclose(dp * storage[:, None] / DT + np.diff(q, axis=2), 0, atol=1e-11)


@pytest.mark.regression
def test_published_trajectory():
    """Compare independent FEM probes and frozen-ROM errors, excluding wall time."""
    net = tree()
    drive = pulse(np.arange(1, 481) * DT)
    with np.load(RESULTS / "basis.npz") as z:
        solver = Solver(net, 256, DT, z["B"], (z["ids"], z["weights"]))
    assert solver.size == 346
    full = Solver(net, 256, DT).run(drive, 4)
    reduced = solver.run(drive, 4)
    probes = ([9, 39, 59, 89, 119], [0, 3, 8, 31, 62], [0, 10, 20, 30, -1])
    assert_allclose(
        full[0][probes],
        [0.29901371, 0.08508818, 0.03973295, 0.01280255, 0.01555308],
        atol=1e-8,
        rtol=0,
    )
    assert_allclose(
        full[1][probes],
        [0.65571196, 0.48298920, 0.42350970, 0.31095748, 0.50787250],
        atol=1e-8,
        rtol=0,
    )
    expected = json.loads((RESULTS / "results.json").read_text())["models"]["HR"][
        "errors"
    ]
    actual = errors(net, full, reduced)
    for key, value in expected.items():
        assert_allclose(actual[key], value, rtol=1e-5, atol=1e-10)
    assert balance(reduced[0]) < 1e-10


@pytest.mark.regression
def test_retrained_model_on_modulated_pulse():
    """Compare outputs rather than SVD signs or exact sample choices."""
    net = tree()
    t = np.arange(1, 481) * DT
    inlet = 1.15 * pulse(1.25 * t) * (1 + 0.12 * np.sin(4 * np.pi * t))
    full = Solver(net, 256, DT).run(inlet, 4)
    reduced = Solver(net, 256, DT, *train()).run(inlet, 4)
    assert balance(reduced[0]) < 1e-10
    for value in errors(net, full, reduced).values():
        assert value < 0.002
