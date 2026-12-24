"""Numerical recovery and coupling of the two-rate POD/DG patches."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics" / "four-quadrant"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from euler2d import primitive, solve
    from fine_mesh_study import audit_setting, timed_settings
    from two_rate_pod import MODES, decoder, project_outputs, solve_two_rate
    from two_rate_study import DG, density_lines, initial


def test_donor_modes_and_four_average_constraints():
    with np.load(MODES.with_name("two-rate-pod-training.npz")) as data:
        gram = data["gram"]
    q = np.linalg.qr(np.column_stack((np.ones(36), np.eye(36)[:, :-1])))[0][:, 1:]
    _, v = np.linalg.eigh(q.T @ gram @ q)
    computed = q @ v[:, -3:]
    stored = np.load(MODES)
    np.testing.assert_allclose(
        computed @ computed.T, stored @ stored.T, atol=1e-11, rtol=0
    )
    w = decoder()
    np.testing.assert_allclose(w.sum(axis=1), 1, atol=1e-13)
    np.testing.assert_allclose(
        w.reshape(2, 3, 2, 3, 4).mean(axis=(1, 3)).reshape(4, 4), np.eye(4), atol=1e-13
    )


def test_all_dg_recovers_monolithic_residual_and_trajectory():
    q = initial("shock_537001", 24)
    defects = []

    def observe(t, field, mask, defect):
        assert mask.all()
        defects.append(abs(defect).max())

    patch = solve_two_rate(q, 48, side=24, frames=49, all_dg=True, observer=observe)
    full, budget = solve(q, None, 1, 48, 49, 0.25, euler=True)
    np.testing.assert_allclose(patch, full, rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        np.diff(patch, axis=0) * 192, np.diff(full, axis=0) * 192, atol=3e-12, rtol=0
    )
    assert max(defects) < 1e-13 and np.abs(budget).max() < 1e-13


def test_both_rates_with_switching_preserve_conservation():
    q = initial("shock_537003", 60)
    counts = []

    def observe(t, field, mask, defect):
        counts.append(mask.sum())
        assert abs(defect).max() < 2e-12
        assert primitive(field)[..., [0, 3]].min() > 0

    h = solve_two_rate(q, 72, side=60, frames=7, observer=observe)
    assert h.shape == (7, 60, 60, 4) and len(counts) == 73
    assert min(counts) > 0 and max(counts) < 100 and len(set(counts)) > 1


def test_every_step_ringing_audit_matches_reference_time():
    case = "shock_537001"
    mesh, steps = 24, 48
    spec = {"method": DG, "mesh": mesh, "steps": steps}
    history, _ = solve(initial(case, mesh), None, 1, steps, steps + 1, 0.25, euler=True)
    fine = project_outputs(history[-1:], 512)[0]
    exact = [density_lines(q[..., 0]) for q in project_outputs(history, 128)]
    # A reference with twice as many time levels must use only the coincident states.
    lines = np.zeros((2 * steps + 1, len(exact[0])))
    lines[::2] = exact
    for step in (0, 7, steps):
        perturbed = lines.copy()
        perturbed[2 * step] *= 0.97
        record = audit_setting(case, spec, fine, perturbed)
        np.testing.assert_allclose(record["field_errors"], 0, atol=1e-14)
        np.testing.assert_allclose(record["peak_ringing"], 1 / 0.97 - 1, atol=1e-13)
        assert record["observations"] == steps + 1 and record["peak_step"] == step
        assert timed_settings([record], [case]) == []
    assert timed_settings([audit_setting(case, spec, fine, lines)], [case]) == [spec]
