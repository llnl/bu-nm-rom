"""Recovery and reproducibility for local linear joint LSPG tracer transport."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

TRACER = Path(__file__).resolve().parents[1] / "ddrom-erf/tracer"
sys.path.insert(0, str(TRACER))
try:
    from joint_lspg import CASES, Accelerated, assemble, build, fit, solver, training
    from joint_lspg.__main__ import evaluate
    from joint_lspg.problem import DT, OUT, Case, Fourier, Native, relative, stages
    from joint_lspg.solver import Blocked, Fused
finally:
    sys.path.pop(0)

TOL = 2.0e-10


@pytest.fixture(scope="module")
def modes():
    return fit(archived=True)


def state():
    """Excite nonsmooth seams in x and both sides of z = 4 m."""
    x = np.random.default_rng(1946).normal(1.0, 0.2, (64, 64))
    x[0, 31] -= 1
    x[-1, 32] += 2
    x[8, 16] += 0.7
    return x


@pytest.mark.parametrize(("width", "top", "stride"), [(4, 8, 1), (8, 16, 4)])
def test_full_order_recovery(modes, width, top, stride):
    s = Case("recovery", 64, 12, stride)
    model = assemble(s, modes, width, width**2, top, top**2, verify=True)
    assert model.dofs == s.n**2
    native = Native(s)
    x = state()

    def rhs(u):
        return DT * (native.A @ u.ravel()).reshape(u.shape)

    assert relative(model.project(x), x) < TOL
    assert relative(model.increment(x), rhs(x)) < TOL
    for got, want in zip(model.advance_stages(x), stages(x, rhs), strict=True):
        assert relative(got, want) < TOL
    expected = native.run(x)
    restarted = native.run(expected[1])
    for solve in (
        model,
        Accelerated(model),
        Fused(model, 0.0),
        Blocked(model, 0.0, capacity=1),
        Fourier(s, s.n),
    ):
        result = solve.run(x)
        assert relative(result, expected) < TOL
        assert relative(solve.run(expected[1]), restarted) < TOL
        np.testing.assert_allclose(result.sum(axis=(1, 2)), x.sum(), rtol=TOL)


@pytest.mark.parametrize("kind", ["modal", "pod"])
def test_reduced_step_projects_the_complete_rk3_target(modes, kind):
    s = Case("check", 64, 1, 1)
    x = state()
    p = assemble(s, modes, 4, 12, 8, 25, kind=kind)
    target = Native(s).run(p.project(x))[-1]
    u = p.run(x)[1]
    assert relative(u, p.project(target)) < TOL
    assert np.linalg.norm(p.project(u - target)) < TOL
    assert (
        relative(
            Accelerated(p).run(x),
            assemble(s, modes, 4, 12, 8, 25, optimized=False, kind=kind).run(x),
        )
        < TOL
    )


def test_independent_donors_and_validation(modes):
    assert training.verify_donor() < 2.0e-12
    assert set(training.TRAIN).isdisjoint(training.VALID)
    valid = np.stack([training.donor(seed) for seed in training.VALID])
    with (OUT / "training/validation.csv").open() as stream:
        recorded = list(csv.DictReader(stream))
    for row, expected in zip(
        training.validation_rows(modes, valid), recorded, strict=True
    ):
        for name in ("b", "width", "kind", "rank", "rows"):
            assert str(row[name]) == expected[name]
        assert (
            abs(row["relative_projection"] - float(expected["relative_projection"]))
            < TOL
        )


def test_corrupt_basis_fails_audit(tmp_path, modes):
    changed = modes["pod_4_4"].copy()
    changed[2, 1] += 0.1
    np.savez(tmp_path / "bases.npz", **{**modes, "pod_4_4": changed})
    audit = json.loads((OUT / "training/audit.json").read_text())
    (tmp_path / "audit.json").write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="pod_4_4"):
        fit(archived=True, folder=tmp_path)


@pytest.mark.parametrize("layout", [(4, 12, 8, 25), (8, 6, 16, 12)])
def test_output_error_budget(modes, layout, monkeypatch):
    s = Case("check", 64, 16, 4)
    p = assemble(s, modes, *layout)
    x = state()
    x[:, :16] *= 1.0e-8
    baseline = p.run(x)
    monkeypatch.setattr(solver, "c2r", None)
    assert relative(Accelerated(p).run(x), baseline) < TOL
    assert relative(Fused(p, 0.0).run(x), baseline) < TOL
    for budget in (1.0e-6, 1.0e-3):
        y = Fused(p, budget).run(x)
        error = np.linalg.norm(
            (y - baseline).reshape(s.frames, -1), axis=1
        ) / np.linalg.norm(x)
        assert 0 < error.max() < budget + TOL
        for z in p.zones:
            local = y[:, :, z.lo : z.hi].sum(axis=(1, 2))
            np.testing.assert_allclose(local, x[:, z.lo : z.hi].sum(), rtol=TOL)


def test_single_recorded_examples(modes):
    s = CASES["single"]
    fine = Native(s).run(s.field())
    with np.load(TRACER.parent / "reference/erf.npz", allow_pickle=False) as gold:
        assert s.steps * DT == float(gold["tracer_time"])
        assert relative(fine[-1], gold["tracer"]) < 1.0e-11
    exact = np.stack([s.field(t=t) for t in s.times])
    with (OUT / s.name / "points.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    selected = {}
    for row in rows:
        selected[(row["method"], row["implementation"], row["variant"])] = row
    assert {k[1] for k in selected} == {
        "parent",
        "fused",
        "direct",
        "zero",
        "local",
        "blocks",
    }
    for row in selected.values():
        model = build(s, modes, row)
        output = model.run(s.field(int(row["n"])))
        metrics = evaluate(output, fine, exact)
        for name, value in metrics.items():
            assert abs(value - float(row[name])) < TOL, (row["id"], name)


def test_layout_budgets_are_frozen_from_local_validation():
    with (OUT / "training/validation.csv").open() as stream:
        validation = {
            (r["b"], r["rank"]): float(r["relative_projection"])
            for r in csv.DictReader(stream)
            if r["kind"] == "pod"
        }
    for name in CASES:
        with (OUT / name / "points.csv").open() as stream:
            for row in csv.DictReader(stream):
                implementation = row["implementation"]
                if implementation == "local":
                    bottom = validation[row["b"], row["rank"]]
                    top = validation[row["top_b"], row["top_rank"]]
                    expected = min(0.001, 0.05 * min(bottom, top))
                elif implementation in ("fused", "blocks"):
                    expected = 1.0e-6
                else:
                    expected = 0.0
                assert float(row["budget"]) == expected, (name, row["id"])
