"""Exact rollout targets, independently evolved latent means and tuned checkpoints."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from numpy.testing import assert_allclose

EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/shock-tube"
with patch.object(sys, "path", [str(EXAMPLE), *sys.path]):
    from benchmark_tuned_autoencoder import paired_holdout
    from continuous_elements import subgroup_profile, trace_table
    from pareto_elements import CommonOutput
    from shock_tube import LEFT, RIGHT, conserved, exact, primitive
    from sod_elements import rollout
    from tune_autoencoder import GEOMETRIES, OUT, load_tuned_model
    from tuning_cases import local_cases, riemann_solution
    from visualize_pareto import ringing_case


@pytest.mark.regression
def test_animated_case_uses_equal_budgets_and_reproduces_saved_ringing():
    report = json.loads((OUT / "ae-tuning-pareto.json").read_text())
    saved = json.loads((OUT / "sod-ringing.json").read_text())
    _, _, _, case = ringing_case(report)
    assert case["training_tubes"] == 16
    pod, ae = (case["methods"][m] for m in ("POD", "AE"))
    assert pod["unknowns"] == ae["unknowns"] == 3072
    assert pod["steps"] == ae["steps"] == 1440
    assert len(case["metric_times"]) == 21
    for wave in ("contact", "shock"):
        for name in ("AE", "POD"):
            assert_allclose(
                case["methods"][name]["ringing"][wave],
                saved["methods"][name]["ringing"][wave],
                rtol=1e-5,
                atol=1e-8,
            )
        assert np.all(
            np.asarray(ae["ringing"][wave]) < np.asarray(pod["ringing"][wave])
        )


def test_exact_rollout_targets_for_sod_mirror_and_contact():
    x = (np.arange(512) + 0.5) / 512
    assert_allclose(
        riemann_solution(x, 0.12, 0.5, LEFT, RIGHT), exact(x, 0.12), atol=1e-12
    )
    mirror = riemann_solution(x, 0.12, 0.5, RIGHT, LEFT)
    assert_allclose(mirror, exact(1 - x, 0.12) * [1, -1, 1], atol=1e-12)
    left, right = [0.8, -0.25, 1.1], [0.3, -0.25, 1.1]
    expected = np.where((x < 0.4 - 0.25 * 0.12)[:, None], left, right)
    assert_allclose(riemann_solution(x, 0.12, 0.4, left, right), expected, atol=1e-12)


def test_local_cfl_accounts_for_acceleration_inside_the_riemann_fan():
    for _, _, _, speed, truth, scales in local_cases(178301, 2):
        signal = abs(truth[..., 1]) + np.sqrt(1.4 * truth[..., 2] / truth[..., 0])
        assert speed >= signal.max()
        assert (scales > 0).all()


@pytest.mark.parametrize("steepness", [3.0, 32.0])
def test_profile_steepness_preserves_cell_means(steepness):
    tables = trace_table(16, steepness)
    assert_allclose(
        tables[:, 1:-1].mean(axis=1), np.linspace(0, 1, len(tables)), atol=3e-14
    )
    assert np.all(np.diff(tables, axis=1) >= -3e-14)


def test_released_finalists_converged_and_selected_without_using_test_scores():
    data = json.loads((OUT / "ae-tuning-selection.json").read_text())
    assert len(data["geometries"]) == len(GEOMETRIES)
    assert (
        len({data[key] for key in ("screen_seed", "selection_seed", "test_seed")}) == 3
    )
    for row in data["geometries"]:
        best = row["models"]["selected"]
        fit = row["full_fits"][str(best["trial"])]
        assert fit["converged"] and fit["rows"] > 0
        choices = [
            a["score"]
            for values in row["calibrations"].values()
            for a in values
            if a["score"] is not None
        ]
        assert row["selection_score"] == min(choices)
        assert len(row["screen"]) == len(data["design"])


@pytest.mark.regression
@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_fixed_element_width_checkpoint_conservation(k):
    n, size = 512, 16
    x = (np.arange(n) + 0.5) / n
    model = load_tuned_model(n, size, k)
    initial = conserved(exact(x, 0))
    _, q, budget = rollout(model, initial, 160, 5, 0.12)
    assert np.abs(budget).max() < 1e-12
    z = model.encode(q[-1])
    assert z.shape == (n * k // size, 3)
    assert_allclose(model.encode(model.decode(z)), z, atol=3e-13)
    if k > 1:
        full = subgroup_profile(
            z,
            k,
            model.args,
            model.coords,
            model.bins,
            True,
            model.threshold,
            True,
            model.activation,
        )
        restricted = subgroup_profile(
            z,
            k,
            model.face_args,
            model.face_coords,
            1,
            True,
            model.threshold,
            True,
            model.activation,
        )
        assert_allclose(full, restricted, atol=3e-13)


@pytest.mark.regression
def test_released_sod_operating_point_and_matched_gate_ablation():
    n = 4096
    x = (np.arange(n) + 0.5) / n
    initial, truth = conserved(exact(x, 0)), exact(x, 0.2)
    model = load_tuned_model(2048, 4, 1)
    solver = CommonOutput(model, n)
    assert solver.encode(initial).size == 1536

    def final_error():
        _, q, b = rollout(solver, initial, 400, 41, 0.2)
        assert abs(b).max() < 1e-12
        return (
            abs(primitive(q[-1]) - truth).sum(axis=0) / abs(truth).sum(axis=0)
        ).mean()

    assert_allclose(final_error(), 0.00279553, rtol=3e-5)
    model.threshold = np.inf
    assert 0.0034 < final_error() < 0.0035


def test_holdout_resamples_whole_tubes_and_reports_failed_rollout():
    result = paired_holdout([0.2, 0.6, 0.8, 0.4], [0.3, 0.7, 0.9, 0.5])
    assert result["improved_tubes"] == result["tubes"] == 2
    assert_allclose(result["difference_ci95"], [-0.1, -0.1], atol=1e-14)
    assert paired_holdout(None, [0.3, 0.7]) is None
