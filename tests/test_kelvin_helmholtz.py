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
    from animate_workflow import sample_p2
    from artifacts import load_artifact
    from score import manufactured_check
    from solve import initial_functions, prepare_reduced, reduced_frames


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


def test_animation_samples_periodic_velocity_and_curl_on_both_sides_of_seams():
    # These quadratics agree at opposite edges but have different one-sided derivatives.
    n, width = 6, 4
    grid_x, grid_y = np.meshgrid(np.arange(2 * n * width) / (2 * n), np.arange(2 * n) / (2 * n))
    velocity = np.stack((grid_y * (1 - grid_y), grid_x * (width - grid_x)))
    x = np.array([.001, .205, .499, width - .001])
    y = np.array([.004, .36, .502, .999])
    xx, yy = np.meshgrid(x, y)
    samples = sample_p2(n, width, x, y, curl=False) @ velocity[0].ravel()
    curl = sample_p2(n, width, x, y, curl=True) @ velocity.ravel()
    np.testing.assert_allclose(samples, (yy * (1 - yy)).ravel(), atol=1e-12, rtol=0.)
    np.testing.assert_allclose(curl, (width - 2 * xx - 1 + 2 * yy).ravel(), atol=1e-12, rtol=0.)


@pytest.mark.regression
@pytest.mark.parametrize("width", (4, 8))
def test_coarsened_tiles_advance_both_frozen_representations(width):
    artifacts = verification.FIXTURES / "pareto"
    time_step, stride, steps = .05 / 48, 2, 48
    settings = (
        {"basis": artifacts / "e4585fc4f8f2/basis.npz", "model": None, "rank": 24},
        {"basis": None, "model": artifacts / "1295e34eb923/model.npz", "rank": None},
    )
    fields = []
    with threadpool_limits(limits=1):
        for setting in settings:
            args = SimpleNamespace(width=width, dt=time_step, stride=stride, **setting)
            model, fem, origin, reconstruct, stepper, meta = prepare_reduced(args)
            frames = list(reduced_frames(model, fem, origin, reconstruct, stepper,
                                         meta["diagnostics"], steps, steps))
            step, velocity, pressure, diagnostics = frames[-1]
            assert step == steps
            assert model.shape[:2] == (6, 6 * width)
            assert model.r == 27
            assert fem.ny == 36 and fem.nx == 36 * width
            assert stepper.evaluations == 25
            assert diagnostics["periodic_velocity_jump"] < 1e-12
            assert diagnostics["weak_divergence_linf"] < 1e-9
            assert abs(pressure.mean()) < 1e-12
            assert np.max(np.abs(velocity - origin)) > 1e-4
            fields.append(velocity)
    assert np.max(np.abs(fields[0] - fields[1])) > 1e-10
