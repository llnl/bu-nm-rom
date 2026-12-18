"""Full-resolution MHD data with smaller DD patches and an exact periodic solve."""
from dataclasses import replace
import json

import h5py
import numpy as np
import pytest

from athena_ot import BUILD
from ddom_ot import OTDDFOMModel
from vortex import initialize
from vortex_native import NativeCase, input_file
from ot_patches import PatchDecoder, PatchProjection, fit_patch_pod
from ot_pod import SharedPOD, fit_shared_pod
from ot_rom import OTDDROMModel
from run_vortex_patches import cases, compare
from run_vortex_tiled import Projection


@pytest.mark.parametrize("patch,count", [(8, 4096), (16, 1024), (32, 256)])
def test_resolution_independent_of_patch(tmp_path, patch, count):
    train, test = cases(tmp_path)
    assert [c.index for c in train] == [0, 120]
    case = replace(test[0], patch=patch)
    m = case.model
    assert m.shape == (count, 6, patch, patch)
    state = initialize(m, case.tiles)
    np.testing.assert_array_equal(m.to_fom_state(state), initialize(test[0].model, case.tiles)[0])
    assert m.nx == m.ny == 512 and m.lx == m.ly == 1
    spec = input_file(1, 512, pair=case.tiles[0, 0], frames=case.frames)
    assert "ms = 0.84\n" in spec and "tlim = 1.0" in spec and "initial_conditions_file" not in spec
    _, transfer = cases(tmp_path, tiled=True)
    large = replace(transfer[-1], patch=patch).model
    assert large.shape == (36*count, 6, patch, patch)
    assert large.nx == 3072 and large.lx == 6
    with pytest.raises(ValueError, match="divide"):
        replace(case, patch=15)


@pytest.mark.parametrize("py,px", [(1, 1), (1, 2), (2, 3), (3, 4), (5, 5)])
def test_local_curl_and_fft_against_sparse_projection(py, px):
    rng = np.random.default_rng(60)
    m = OTDDFOMModel(6*px, 4*py, px, py, lx=px, ly=py)
    phi = np.linalg.qr(rng.normal(size=(5*6*4, 10)))[0]
    pod = SharedPOD((4, 6), (1/6, 1/4), "curl", phi, np.ones(10))
    q0 = rng.normal(size=m.shape)
    q = rng.normal(size=m.shape)
    direct = OTDDROMModel(m, q0, pod)
    fast = PatchDecoder(m, q0, pod)
    z = rng.normal(size=fast.size)
    np.testing.assert_allclose(fast.decode_global(z), direct.decode_global(z), atol=2e-14)
    np.testing.assert_allclose(fast.adjoint(q), direct.decoder.T @ q.ravel(), atol=2e-14)
    ref, zref = Projection(direct).project(q)
    state, coeff = PatchProjection(fast).project(q)
    np.testing.assert_allclose(coeff, zref, atol=2e-13)
    np.testing.assert_allclose(state, ref, atol=2e-13)
    np.testing.assert_allclose(m.div_b(state-q0), 0, atol=2e-13)


def test_patch_gram_matches_svd(tmp_path, monkeypatch):
    train = [NativeCase(tmp_path, 1, i, cells=16, patch=4, frames=7) for i in (0, 120)]
    m = train[0].model
    rng = np.random.default_rng(1)
    data = {}
    for case in train:
        q = initialize(m, case.tiles)
        frames = [q]
        for _ in range(6):
            d = rng.normal(scale=0.01, size=(6, 16, 16))
            a = rng.normal(scale=0.02, size=(16, 16))
            d[4] = np.roll(a, -1, axis=0) - a
            d[5] = a - np.roll(a, -1, axis=1)
            frames.append(q + m.from_fom_state(d))
        data[case.index] = frames

    def frame(case, j):
        assert j % 2 == 0
        return data[case.index][j]

    monkeypatch.setattr(NativeCase, "frame", frame)
    expected = fit_shared_pod(m, [data[c.index][::2] for c in train], 8)
    actual = fit_patch_pod(train, 8, stride=2)
    np.testing.assert_allclose(expected.singular_values[:8], actual.singular_values)
    np.testing.assert_allclose(expected.basis @ expected.basis.T, actual.basis @ actual.basis.T,
                               atol=1e-12)
    with pytest.raises(ValueError, match="No frames"):
        fit_patch_pod(train, 8, stride=7)


@pytest.mark.skipif(not (BUILD / "vortex/libot.so").exists(), reason="Build MHD first")
def test_patch_forecast_and_fit_are_distinct(tmp_path):
    """Short in-memory simulation in the original native single-block file layout."""
    train = [NativeCase(tmp_path, 1, i, 16, 4, 4) for i in (0, 120)]
    test = replace(train[0], index=11)
    for case in train + [test]:
        case.folder.mkdir()
        m = replace(case, patch=None).model
        q = initialize(m, case.tiles)
        for j in range(case.frames):
            with h5py.File(case.folder / f"MHD.state.{j:05d}.athdf", "w") as f:
                f.attrs["Time"] = j*0.01
                f.attrs["VariableNames"] = np.array("dens mom1 mom2 Etot B1 B2".split(), "S")
                f["hydro"] = m.to_fom_state(q)[:, None, None]
            for _ in range(5):
                q = m.step(q, 0.002)
        (case.folder / "native.log").write_text("".join(
            f"cycle={k} time={k*0.002} dt=0.002\n" for k in range(16)))
    pod = fit_patch_pod(train, 5, stride=1)
    result = compare(test, pod, tmp_path, predict_frames=1, replay=True)
    assert result["accepted_outputs"] == 1 and result["replay_error"] < 1e-13
    assert result["reduced_dofs"] == 80 and result["full_dofs"] == 1536
    assert json.loads(next(tmp_path.glob("summary_*.json")).read_text()) == result
    rows = np.genfromtxt(next(tmp_path.glob("diagnostics_*.csv")), names=True, delimiter=",")
    assert len(rows) == 3 and np.isfinite(rows["fit_relative_error"]).all()
    assert rows["fit_relative_error"][0] <= rows["relative_error"][0]
    assert np.isnan(rows["relative_error"][1:]).all()
    with pytest.raises(ValueError, match="native"):
        replace(test, cells=32).frame(0)
