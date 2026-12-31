"""Independent discrete and physical checks on a small representative layout."""
import numpy as np
import pytest

import json
from pathlib import Path
import sys

TRACER = Path(__file__).resolve().parents[1] / "ddrom-erf/tracer"
sys.path.insert(0, str(TRACER))
try:
    from joint_lspg import refinement as r, problem
    from joint_lspg.audit import RESULTS, SIZES, audit, read
finally:
    sys.path.pop(0)



def rhs(a):
    # The native upwind operator acts in x only. Each row represents a
    # fixed height. Write the staggered positive-wind flux explicitly.
    u = r.velocity((np.arange(len(a)) + .5)*r.DX)
    right = (-np.roll(a, 1, axis=1) + 5*a + 2*np.roll(a, -1, axis=1))/6
    return -u[:, None]*(right - np.roll(right, 1, axis=1))/r.DX


def test_direct_rk_reproduces_spectral_history():
    fields, balance = r.series("single", 1, 1)
    state = fields[0].copy()
    for frame in fields[1:]:
        first = state + r.DT/3 * rhs(state)
        second = state + r.DT/2 * rhs(first)
        state += r.DT*rhs(second)
        np.testing.assert_allclose(frame, state, atol=2.e-14, rtol=0)
    assert max(abs(balance)) < r.MASS_LIMIT


def test_periodic_translation_and_phase():
    x = (np.arange(64) + .5)*r.DX
    z = x[24:25]
    plume = r.CASES["single"][-1]
    original = r.profile(x, z, 8., plume, 0.)
    period = 8./r.velocity(z)[0]
    shifted = r.profile(x, z, 8., plume, period)
    np.testing.assert_allclose(shifted, original, atol=1.e-15, rtol=0)
    # A bandlimited wave translated to the native centers reproduces its
    # exact samples there, even though every fine center is staggered.
    for factor in (2, 4, 8):
        n = 64*factor
        values = np.sin(6*np.pi*(np.arange(n)+.5)/n)
        phase = np.exp(2j*np.pi*np.fft.rfftfreq(n)*(.5*factor-.5))
        native = np.fft.irfft(np.fft.rfft(values)*phase, n=n)[::factor]
        np.testing.assert_allclose(native, np.sin(6*np.pi*x/8), atol=5.e-15, rtol=0)


def test_crossed_levels_and_mass():
    rows, frames, changes, report = r.study("single", 4)
    assert len(frames) == len(rows)*81
    assert max(r["square_mass_drift"] for r in rows) < 1.e-13
    assert max(r["cfl"] for r in rows) < 1
    assert abs(rows[0]["final"]-rows[0]["square_final"]) < 2.e-14
    assert report["space_time"]["finest_block_max"] < report["space_time"]["native"]
    assert len([c for c in changes if c["space"] >= 2 and c["time"] >= 4]) == 4


def test_reject_unstable_time_step():
    with pytest.raises(ValueError, match="Unstable"):
        r.series("single", 4, 1)


def test_common_inputs_and_base_grid_against_native_model():

    for name, (n, steps, stride, plumes) in r.CASES.items():
        case = problem.CASES[name]
        assert (case.n, case.steps, case.stride) == (n, steps, stride)
        x = (np.arange(n) + .5)*r.DX
        for t in (0., case.times[-1]):
            exact = r.profile(x, x, n*r.DX, plumes, t).T
            np.testing.assert_allclose(exact, case.field(t=t), atol=2.e-14, rtol=0)
    case = problem.CASES["single"]
    native = problem.Native(case).run(case.field())
    np.testing.assert_allclose(r.series("single", 1, 1)[0].transpose(0, 2, 1),
                               native, atol=2.e-14, rtol=0)



@pytest.mark.parametrize("case", SIZES)
def test_gate_and_confirmation(case):
    audit(RESULTS / case)


def test_matched_upstream_timings():
    from statistics import median
    folder = RESULTS.parent / "upstream/results"
    provenance = json.loads((folder / "provenance.json").read_text())
    assert provenance["rounds"] == 31 and provenance["full_rank_relative"] < 2e-10
    scores = read(folder / "matched.csv")
    raw = read(folder / "timings.csv")
    assert len(scores) == 47 and len(raw) == 31 * len(scores)
    for name in SIZES:
        rows = {r["id"]: r for r in scores if r["case"] == name}
        rounds = [r for r in raw if r["case"] == name]
        times = {key: [] for key in rows}
        for trial in range(1, 32):
            group = [r for r in rounds if int(r["trial"]) == trial]
            assert sorted(int(r["position"]) for r in group) == list(range(1, len(rows)+1))
            assert set(r["id"] for r in group) == set(rows)
            for r in group:
                times[r["id"]].append(int(r["ns"]))
        for uid, row in rows.items():
            assert min(times[uid]) > 0
            assert median(times[uid])/1e6 == float(row["median_ms"])
            assert median(times["fine-fourier"]) / median(times[uid]) == float(row["speedup"])
            assert all(np.isfinite(float(row[k])) and float(row[k]) >= 0 for k in ("fine", "exact"))
