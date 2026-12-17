"""Regression checks for comparing retrained and frozen rod models."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

CONTACT = Path(__file__).resolve().parents[1] / "ddrom-biology/elastic-rod/contact"
# Keep the example's local imports (notably rod.py) out of other tests.
with patch.dict(sys.modules), patch.object(sys, "path", [str(CONTACT), *sys.path]):
    from validate import check_retrained


class TestRodContact(unittest.TestCase):
    def setUp(self):
        with np.load(CONTACT / "frozen.npz") as archive:
            self.frozen = dict(archive)
        self.orig = {key: value.copy() for key, value in self.frozen.items()}

    def test_equivalent_modes_and_roundoff(self):
        basis = self.orig["basis"]
        basis[:, 0] *= -1
        basis[:, 1:3] = basis[:, 1:3] @ (np.array([[1, 1], [-1, 1]]) / np.sqrt(2))
        self.orig["weights"][0] += 1e-14
        check_retrained(self.orig, self.frozen)

    def test_changed_subspace(self):
        # Row permutation preserves orthonormality but changes the physical space.
        self.orig["basis"] = self.orig["basis"][::-1]
        with self.assertRaises(AssertionError):
            check_retrained(self.orig, self.frozen)

    def test_invalid_basis(self):
        basis = self.orig["basis"]
        for invalid in (basis[:, :-1], 2 * basis, np.zeros_like(basis)):
            with self.subTest(shape=invalid.shape), self.assertRaises(AssertionError):
                check_retrained(dict(self.orig, basis=invalid), self.frozen)

    def test_changed_quadrature(self):
        for key in ("weights", "ids"):
            changed = self.orig[key].copy()
            changed[0] += 1
            with self.subTest(key=key), self.assertRaises(AssertionError):
                check_retrained(dict(self.orig, **{key: changed}), self.frozen)
