"""Conforming lung-wall elements, pressure loads and nonlinear regression checks."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

DIR = Path(__file__).resolve().parents[1] / "ddrom-biology/lung-tissue"
with patch.object(sys, "path", [str(DIR), *sys.path]):
    from alveoli import IDENTITY, LAM, RIM, Q, Sheet, edges, geometry, nominal, tdofs
    from train_lung import Fit, snapshots, train


@pytest.fixture(scope="module")
def fit():
    return Fit.load(DIR / "results/basis.npz")


@pytest.mark.parametrize("kind", [0, 1, 2])
def test_signed_area_and_stress_derivative(kind):
    g = geometry(kind)
    rim = g.X[RIM].ravel()
    assert_allclose(g.area.sum() + 0.5 * rim @ Q @ rim, 1.0, atol=1e-13)
    rng = np.random.default_rng(721)
    u = rng.normal(size=g.X.size) * 0.0001
    v = rng.normal(size=g.X.size)

    def energy(w):
        F = IDENTITY + np.einsum("tij,tj->ti", g.B, w[tdofs])
        logJ = np.log(np.linalg.det(F.reshape(-1, 2, 2)))
        x = rim + w[-len(rim) :]
        return (
            g.area @ (0.5 * ((F * F).sum(axis=1) - 2) - logJ + 0.5 * LAM * logJ**2)
            - 0.5 * 0.021 * x @ Q @ x
        )

    F = IDENTITY + np.einsum("tij,tj->ti", g.B, u[tdofs])
    expected = np.sum(
        g.area[:, None] * nominal(F) * np.einsum("tij,tj->ti", g.B, v[tdofs])
    )
    expected -= 0.021 * v[-len(rim) :] @ Q @ (rim + u[-len(rim) :])
    h = 1.0e-8
    assert_allclose(
        (energy(u + h * v) - energy(u - h * v)) / (2 * h), expected, atol=3e-8, rtol=0
    )


def test_shared_edges_and_projected_residual(fit):
    kinds = np.array([2, 1, 0, 2])
    mu = np.array([1.0, 4.0, 1.5, 1.0])
    model = Sheet(kinds, mu, fit, sampled=False)
    full = Sheet(kinds, mu)
    z = np.random.default_rng(0).normal(size=model.nd) * 1.0e-4
    z[model.fixed] = 0
    v = model.local(z)
    assert_allclose(v[0, edges[1]], v[1, edges[3]], atol=1e-14)
    assert_allclose(v[0, edges[2]], v[2, edges[0]], atol=1e-14)
    u = np.zeros(full.nd)
    u[full.ids] = v.reshape(4, -1)
    p = np.linspace(0.01, 0.025, 4)
    forces = full.residual(u, p)
    # Split assembled loads equally among all incident copies of a node.
    weights = np.bincount(full.ids.ravel())
    local = (forces / weights)[full.ids]
    projected = np.stack([f @ fit.models[k][0] for k, f in zip(kinds, local)])
    target = np.bincount(model.ids.ravel(), projected.ravel())
    target[model.fixed] = 0
    assert_allclose(model.residual(z, p), target, atol=2e-13, rtol=0)


def test_condensed_correction(fit):
    kinds = [0, 2, 1, 2]
    model = Sheet(kinds, [1, 1.2, 3.0, 2.0], fit)
    applied = np.zeros((model.nd, model.nd))
    for i, k in enumerate(kinds):
        T = fit.models[k][0]
        applied[np.ix_(model.ids[i], model.ids[i])] += model.mu[i] * (
            T.T @ geometry(k).K @ T
        )
    rhs = np.random.default_rng(33).normal(size=model.nd)
    rhs[model.fixed] = 0
    step = model.correction(rhs)
    mask = np.setdiff1d(np.arange(model.nd), model.fixed)
    assert_allclose((applied @ step)[mask], rhs[mask], rtol=0, atol=1e-10)


@pytest.mark.regression
def test_retrained_cluster():
    fit = train(snapshots(), k=8, r=8, budget=56)
    for T, ids, w in fit.models:
        assert np.min(w) > 0 and len(np.unique(ids)) == len(ids) <= 56
    kinds = np.arange(9) % 3
    mu = np.ones(9)
    mu[4] = 3.0
    results = []
    for basis in (None, fit):
        model = Sheet(kinds, mu, basis)
        u, _, res = model.solve(0.015)
        assert res < 1.0e-9
        results.append(model.local(u))
    assert np.linalg.norm(results[0] - results[1]) / np.linalg.norm(results[0]) < 0.03


@pytest.mark.regression
def test_stiff_patch_reduces_air_space_expansion(fit):
    kinds = np.arange(9) % 3
    gains = []
    for factor in (1.0, 2.0, 4.0):
        mu = np.ones(9)
        mu[4] = factor
        model = Sheet(kinds, mu, fit)
        u, _, _ = model.solve(0.018)
        X = geometry(kinds[4]).X
        rim = (X + model.local(u)[4])[RIM].ravel()
        gains.append(0.5 * rim @ Q @ rim - (1 - geometry(kinds[4]).area.sum()))
        relaxed, _, _ = model.solve(0.0, u)
        assert np.max(abs(relaxed)) < 1e-6
    assert gains[0] > gains[1] > gains[2] > 0
