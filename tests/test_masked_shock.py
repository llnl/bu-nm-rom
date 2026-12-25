"""Check the structural mask and exact restriction to the flux traces."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/shock-tube"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from autoencoder import stencil
    from masked_decoder import MaskedAutoencoder, inputs, silu
    from shock_tube import FullDG, conserved


def test_mask_and_sampled_hidden_units_match_full_decoder():
    m = MaskedAutoencoder.from_weights(EXAMPLE / "results/masked-weights.npz", 2)
    x = (np.arange(m.cells) + 0.5) / m.cells
    q = conserved(
        np.column_stack(
            [1 + 0.28 * np.cos(6 * x), 0.38 + 0.19 * np.sin(5 * x), 0.72 + 0.13 * x]
        )
    )
    z = m.encode(q)
    full = m.decode(z)
    ends = m.reconstruct(z, ends_only=True)
    assert_allclose(ends[:, 0], full[m.starts], atol=1e-13)
    assert_allclose(ends[:, 1], full[m.starts + m.sizes - 1], atol=1e-13)
    assert_allclose(m.encode(full), z, atol=1e-13)
    frac, slope, span, left, right = stencil(z)
    affine = inputs(frac, span, left, right, m.scales) @ m.weights.W + m.weights.bias
    for n, ids, coord, _ in m.length_classes:
        matrix = m.weights.output_matrix(n)
        assert_array_equal(matrix.getnnz(axis=0), 2)
        assert_allclose(np.asarray(matrix.sum(axis=0)), 0.0, atol=1e-14)
        assert len(np.unique(matrix[[0, n - 1]].indices)) == 2 * len(m.weights.output)
        i = ids[len(ids) // 2]
        pre = affine[i, :, None, :] + coord[:, None] * m.weights.position
        h = silu(pre).reshape(3, -1)
        y = z[i] + slope[i] * (((np.arange(n) + 0.5) / n - 0.5)[:, None] + matrix @ h.T)
        assert_allclose(y, full[m.starts[i] + np.arange(n)], atol=1e-13)
    rhs, bc = m.rhs(z)
    dg_rhs, dg_bc = FullDG(m.cells).rhs(full)
    assert_allclose(rhs, m.encode(dg_rhs), atol=5e-12)
    assert_allclose(bc, dg_bc, atol=1e-13)
