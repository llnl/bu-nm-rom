"""Independent discrete checks for 2D vascular Navier–Stokes assembly."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-biology/vascular-flow-2d"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from reduced import Local, Reduced
    from vessels import Element, Full, forcing, mesh, network, port_map


def elements():
    return {k: Element(mesh(k, 3), 0.02, 0.025) for k in ("tube", "fork", "bend")}


@pytest.mark.parametrize("kind", ["tube", "bend", "fork"])
def test_affine_divergence_and_convection(kind):
    e = elements()[kind]
    # For u=(2x+y,x-y), div u=1 and grad u is constant on each triangle.
    jac = np.array([[2.0, 1.0], [1.0, -1.0]])
    field = e.grid.mid @ jac
    assert_allclose(e.D @ field.ravel(), e.area, atol=1e-14)
    expected = e.mass * 0.02 * (field @ jac).ravel()
    assert_allclose(e.convection(field.ravel()), expected, atol=1e-14)


def test_ports_and_uniform_pressure():
    els = elements()
    _, count, openings = port_map(els, network())
    assert count == 14 * 3
    assert openings == [(0, 0), (4, 1), (5, 1), (8, 1), (9, 1)]
    u, p = Full(els, network()).run(np.full((4, 5), 1.25))
    assert_allclose(u, 0.0, atol=1e-12)
    assert_allclose(p, 1.25, atol=1e-12)


def test_sampled_convection():
    e = elements()["fork"]
    rng = np.random.default_rng(7)
    local = Local(e, rng.normal(size=(len(e.mass), 50)), 8, 19)
    x = rng.normal(size=local.B.shape[1])
    assert_allclose(
        local.nonlinear(x), e.convection(local.B @ x)[local.ids], atol=1e-12
    )
    assert_allclose(e.D @ local.B[:, e.nt :], 0.0, atol=1e-12)


@pytest.mark.regression
def test_untruncated_components_recover_monolithic_flow():
    # A complete zero-trace solenoidal basis and all nonlinear samples
    # remove both approximations. Recover cell pressure as well as velocity.
    rng = np.random.default_rng(61)
    els = elements()
    models = {}
    for k, e in els.items():
        rank = len(e.free) - e.nt - len(e.area) + 1
        snapshots = rng.normal(size=(len(e.mass), len(e.free) + 5))
        models[k] = Local(e, snapshots, rank, len(e.free))
    drive = forcing(0.02 * np.arange(1, 31))
    ref = Full(els, network()).run(drive, 3)
    pred = Reduced(els, network(), models).run(drive, 3)
    for x, y in zip(ref, pred):
        assert_allclose(x, y, atol=2e-11, rtol=0)
