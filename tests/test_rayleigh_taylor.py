"""Portable Rayleigh–Taylor workflow and exact-space regressions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits


EXAMPLE = Path(__file__).resolve().parents[1] / "ddrom-hydrodynamics/rayleigh-taylor"


@pytest.fixture
def rt(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from rtflow import study

    return study


@pytest.mark.regression
def test_train_assemble_and_score_a_cross_mesh_rt_trajectory(rt, tmp_path):
    donors, model, reference, candidate = (tmp_path / key for key in ("donors", "model", "reference", "candidate"))
    with threadpool_limits(1):
        manifest = rt.generate_donors(donors, n=6, dt=.05, seed=1047132, workers=1, horizon=.2)
        settings = SimpleNamespace(output=model, manifest=donors / "manifest.json", tile=3, rank=3, scalar_weight=1.)
        fitted = rt.train_pod(settings)
        rt.solve_fem(reference, {**rt.TARGET, "n": 8, "dt": .05}, .2, family="fine_fem")
        run = rt.solve_dd(SimpleNamespace(model=model, output=candidate, family="pod", dt=.05,
                                          horizon=.2, schedule=None, loads="degree5", trace="ordered"))
        scored = rt.score(reference, candidate, tmp_path / "score.json")

    assert [parent["split"] for parent in manifest["donors"]].count("train") == 8
    assert len({parent["seed"] for parent in manifest["donors"]}) == 12
    assert fitted["training"]["training_rows"] == 128
    assert fitted["spaces"]["basis_mass_orthogonality_max_abs"] < 1e-12
    assert run["tiles_rows_columns"] == [2, 8]
    assert run["saved_frames"] == 3 and run["invariants_passed"]
    assert run["max_abs_discrete_velocity_divergence"] < 1e-10
    assert run["trace_kernel"]["kernel"] == "superlu-symmetric-ordering-low-pivot"
    assert run["load_kernel"]["kernel"] == "degree5-conservative-skew-quadrature"
    assert all(0. < scored["errors"][name]["space_time_relative_l2"] < 2.
               for name in ("velocity", "vorticity", "concentration"))


@pytest.mark.regression
def test_complete_local_basis_recovers_full_fem_with_native_orbit_loads(rt, tmp_path):
    from rtflow.dd import DDModel, LocalTile
    from rtflow.fast_trace_fourier import fourier_trace_provider
    from rtflow.fem import FEM

    with threadpool_limits(1):
        fem = FEM(n=4, width=4, **rt.PHYSICS)
        initial = fem.initial(rt.TARGET["modes"], center=rt.TARGET["center"], delta=rt.DELTA)
        rng = np.random.default_rng(8)
        u, c = rng.standard_normal(fem.Mu.shape[0]), rng.standard_normal(fem.Mc.shape[0])
        direct_loads = fem.loads(u, c)
        full = list(fem.march(.05, .2, 2, initial))
        meta = rt.install_loads(fem, "orbit", tmp_path)
        for expected, actual in zip(direct_loads, fem.loads(u, c)):
            np.testing.assert_allclose(expected, actual, rtol=1e-12, atol=1e-13)
        tile = LocalTile(m=2, cells_per_unit=4)
        model = DDModel(fem, tile, tile.complete_basis())
        model._trace_factor = fourier_trace_provider(model)
        reduced = list(model.march(.05, .2, 2, initial))

    assert meta["kernel"] == "degree5-dunavant-orbit-momentum-loads"
    assert (tmp_path / "rt_orbit_kernel.so").is_file()
    assert len(full) == len(reduced) == 3
    for (t, u, c, p), (rt_time, ru, rc, rp) in zip(full, reduced):
        np.testing.assert_allclose(rt_time, t, rtol=0, atol=1e-15)
        np.testing.assert_allclose(ru, u, rtol=0, atol=2e-12)
        np.testing.assert_allclose(rc, c, rtol=0, atol=2e-12)
        p = p[model.p_nodes]
        weights = fem.pressure_weights[model.p_nodes]
        p = p - weights @ p / weights.sum()
        np.testing.assert_allclose(rp, p, rtol=0, atol=2e-12)
