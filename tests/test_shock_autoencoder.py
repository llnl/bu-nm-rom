"""Test the learned conservative decoder and its global latent evolution."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/shock-tube"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from autoencoder import FrontAutoencoder, Gate, fit
    from compare_manifolds import front_metrics
    from shock_tube import FullDG, conserved, primitive, simulate


def test_decoder_preserves_means_and_assembles_restricted_dg():
    model = FrontAutoencoder.from_weights(EXAMPLE / "results/front-autoencoder.npz", 3)
    x = (np.arange(model.cells) + 0.5) / model.cells
    q = conserved(
        np.column_stack(
            (1 + 0.21 * np.sin(8 * x), 0.31 + 0.2 * x, 0.72 + 0.15 * np.cos(7 * x))
        )
    )
    z = model.encode(q)
    decoded = model.decode(z)
    assert_allclose(model.encode(decoded), z, atol=2e-14, rtol=0)
    ends = model.reconstruct(z, ends_only=True)
    assert_allclose(ends[:, 0], decoded[model.starts], atol=2e-14, rtol=0)
    assert_allclose(
        ends[:, 1], decoded[model.starts + model.sizes - 1], atol=2e-14, rtol=0
    )
    full_rhs, full_bc = FullDG(model.cells).rhs(decoded)
    rhs, bc = model.rhs(z)
    assert_allclose(rhs, model.encode(full_rhs), rtol=2e-12, atol=2e-12)
    assert_allclose(bc, full_bc, atol=1e-13)
    constant = np.tile(q[0], (model.cells, 1))
    assert_allclose(model.rhs(model.encode(constant))[0], 0, atol=1e-12)
    # The nonlinear blend changes with its input and stays between the candidates.
    weights = model.gate(np.array([[0.0, 0.01, 1.0, 1.0], [0.6, 0.2, 0.1, 0.2]]))
    assert np.all((0 < weights) & (weights < 1)) and abs(np.diff(weights)).item() > 1e-3


def test_small_autoencoder_training():
    scales, gate, fixed = fit(24, 4, 3, 17)
    assert isinstance(gate, Gate) and 0 <= fixed <= 1
    m = FrontAutoencoder(24, 4, 2, scales, gate)
    _, q, balance = simulate(m, 64, 5)
    assert np.all(primitive(q)[:, :, [0, 2]] > 0)
    assert np.max(abs(balance)) < 1e-11


@pytest.mark.regression
def test_saved_autoencoder_sod_shock_is_sharp_and_low_ringing():
    model = FrontAutoencoder.from_weights(EXAMPLE / "results/front-autoencoder.npz", 32)
    t, q, balance = simulate(model, 720, 5)
    x = (np.arange(model.cells) + 0.5) / model.cells
    ringing, thickness = front_metrics(x, primitive(q[-1]), t[-1])
    assert max(ringing) < 0.04
    assert 5 < thickness < 12
    assert np.max(abs(balance)) < 1e-12
