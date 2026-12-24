"""Numerical recovery and coupling of the two-rate POD/DG patches."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics" / "four-quadrant"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from euler2d import primitive, solve
    from fine_mesh_study import audit_setting, timed_settings
    from two_rate_gate import (
        check_table,
        confirm_times,
        front,
        refinement_panel,
        repeated_wins,
        scores,
    )
    from two_rate_pod import MODES, decoder, project_outputs, solve_two_rate
    from two_rate_study import DG, POD, density_lines, initial, run
    from worst_error_study import REPORT


def test_fine_mesh_curves_reproduce_the_audited_scores():
    data = json.loads(REPORT.read_text())
    cases = data["environment"]["evaluation"]
    panel = refinement_panel(cases)
    rows = scores(panel, cases)
    assert rows.keys() == data["scores"].keys()
    for name, expected in data["scores"].items():
        np.testing.assert_allclose(rows[name]["error"], expected["worst_error_pct"])
        np.testing.assert_allclose(
            rows[name]["seconds"], expected["mean_case_median_seconds"]
        )
    assert "Two-rate POD/DG 456/576 threshold=0.08" in front(rows, "POD")
    assert "Coarse DG 384/576" in front(rows, "DG")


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


def test_study_runs_requested_sensor_threshold():
    case = "shock_537003"
    spec = {"method": POD, "mesh": 60, "steps": 72}
    tuned = run(case, {**spec, "threshold": 0.08}, frames=2)
    expected = solve_two_rate(initial(case, 60), 72, threshold=0.08, frames=2)
    np.testing.assert_array_equal(tuned, expected)
    assert np.max(abs(tuned[-1] - run(case, spec, frames=2)[-1])) > 1e-6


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


def test_pareto_gate_requires_one_family_and_strict_wins(tmp_path):
    # The AE beats the fast coarse mesh and POD beats the accurate one.
    # Combining those two witnesses must not pass the single-family gate.

    def row(family, error, times):
        return {
            "family": family,
            "cases": {"shock": {"error_pct": error, "seconds": times}},
        }

    panel = {
        "C1": row("DG", 3, [1, 1, 1]),
        "C2": row("DG", 2, [2, 2, 2]),
        "A": row("AE", 2.5, [0.8, 0.8, 0.8]),
        "P": row("POD", 1.8, [1.5, 1.5, 1.5]),
        "same_time": row("POD", 1.7, [1, 1, 1]),
        "same_error": row("POD", 3, [0.7, 0.7, 0.7]),
    }
    table = scores(panel, ["shock"])
    assert check_table(table, "shock", "split", None, tmp_path)["status"] == 1
    assert repeated_wins(table, panel, ["shock"], "C1") is None
    panel["P"] = row("POD", 1.8, [0.8, 0.9, 1.1])
    table = scores(panel, ["shock"])
    assert check_table(table, "shock", "median", None, tmp_path)["status"] == 0
    assert repeated_wins(table, panel, ["shock"], "C1") is None
    panel["P"] = row("POD", 1.8, [0.8, 0.9, 0.95])
    assert repeated_wins(scores(panel, ["shock"]), panel, ["shock"], "C1") == "P"


def test_close_timing_confirmation_needs_consistent_paired_wins():
    times = {"DG": {"shock": [1.0] * 15}, "POD": {"shock": [0.9] * 11 + [1.05] * 4}}
    assert not confirm_times(times, ["shock"], "DG", "POD")["pass"]
    times["POD"]["shock"][11] = 0.95
    result = confirm_times(times, ["shock"], "DG", "POD")
    assert result["faster_pairs"] == 12 and result["pass"]
