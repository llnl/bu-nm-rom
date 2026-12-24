"""Numerical verification for the periodic Kelvin–Helmholtz example."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import numpy as np
import pytest
from threadpoolctl import threadpool_limits


EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/kelvin-helmholtz"
SPEC = spec_from_file_location("kelvin_helmholtz_verify", EXAMPLE / "verify.py")
verification = module_from_spec(SPEC)
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    SPEC.loader.exec_module(verification)
    from artifacts import load_artifact
    from score import manufactured_check
    from solve import initial_functions


@pytest.mark.parametrize("width", (1, 2, 4, 8))
def test_initial_condition_is_periodic_and_has_the_expected_wavelengths(width):
    verification.verify_initial(width)
    if width > 1:
        _, transverse = initial_functions(width=width)
        x = 1 / 8
        assert abs(transverse(x, .123) - transverse(x + width / 2, .123)) > 1e-4


@pytest.mark.regression
def test_periodic_dd_fem_recovers_independent_sparse_fem_at_complete_rank():
    with threadpool_limits(limits=1):
        report = verification.verify_full_rank(width=8, n=4, steps=4)

    assert report["mesh_rows_columns"] == [4, 32]
    assert report["tiles_rows_columns"] == [2, 16]
    assert report["complete_interior_rank"] == 17
    assert max(report["rollout_differences"].values()) < verification.ROLLOUT_TOLERANCE
    assert report["constraints"]["periodic_velocity_jump_max_abs"] < verification.INITIAL_TOLERANCE


@pytest.mark.regression
@pytest.mark.parametrize(("family", "stride", "evaluations", "checksum"), (
    ("pod", 1, 7, "93361c35189908a8f5ff0efde3914f04c910ecbd77869fc1e86d75270fd8d444"),
    ("autoencoder", 3, 5, "5e97b526a026693ce68947a8f605c91b889bfa6f686f19996206dbcd421501f1"),
))
def test_frozen_models_assemble_and_advance(family, stride, evaluations, checksum):
    with threadpool_limits(limits=1):
        report = verification.verify_learned(family, stride=stride)

    assert report["artifact_sha256"] == checksum
    assert report["mesh_rows_columns"] == [60, 60]
    assert report["tiles_rows_columns"] == [10, 10]
    assert report["learned_rank"] == 40
    assert report["convection_evaluations"] == evaluations
    assert max(report["checks"].values()) < verification.OPERATOR_TOLERANCE
    if family == "pod":
        np.testing.assert_equal(report["decoder_correction_max_abs"], 0.)
    else:
        assert report["decoder_correction_max_abs"] > 1e-10


def test_pod_rank_and_frozen_artifact_integrity(tmp_path):
    fixtures = verification.FIXTURES
    with pytest.raises(ValueError, match="Choose rank"):
        load_artifact(SimpleNamespace(model=None, basis=fixtures / "basis.npz", rank=0))

    basis = tmp_path / "basis.npz"
    basis.write_bytes((fixtures / "basis.npz").read_bytes() + b"changed")
    (tmp_path / "summary.json").write_bytes((fixtures / "summary.json").read_bytes())
    with pytest.raises(ValueError, match="checksum"):
        load_artifact(SimpleNamespace(model=None, basis=basis, rank=40))


def test_p2_cross_mesh_norms_and_space_time_weighting():
    with threadpool_limits(limits=1):
        manufactured_check()
