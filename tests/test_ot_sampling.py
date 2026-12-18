"""Audit the sampling benchmark design and comparisons without loading OT data."""
import pytest

from ot_labels import POD
from score_transfer import ATHENA
from run_sampled_transfer import BRACKETS, PATTERNS, schedule, trials
from score_sampled_transfer import comparisons, summarize


def test_plot_keeps_native_controls_and_filters_within_each_method():
    from ot_labels import AUTOENCODER
    from plot_sampled_transfer import curves

    def point(family, cpu, error, runs=3, eligible=True):
        return dict(family=family, runs=str(runs), eligible=str(eligible), pattern="native"
                    if family == ATHENA else "history", cpu=str(cpu), error=str(error),
                    speedup=str(100/cpu))

    data = curves([point(ATHENA, 8, .20, eligible=False), point(POD, 7, .19),
                   point(POD, 9, .21), point(POD, 6, .17, runs=1),
                   point(POD, 6, .18, eligible=False), point(AUTOENCODER, 8, .21)])
    assert [r["cpu"] for r in data[ATHENA]] == [8]
    assert [r["cpu"] for r in data[POD]] == [7]
    assert [r["cpu"] for r in data[AUTOENCODER]] == [8]


def test_sampling_matrix():
    models=[dict(patch=p,rank=r,method=k,valid_fluctuation_error=p/r)
            for p in (4,8,16) for r in (12,24) for k in ("pod","ae")]
    jobs=list(schedule(models))
    assert len(jobs)==69
    assert len(list(trials(models,1)))==29
    assert len(list(trials(models,0,history=True)))==85
    assert len(list(trials(models,2,history=True)))==45
    assert len({(c,m["method"] if m else "",m["rank"] if m else 0,
                 m["patch"] if m else 0,k) for c,m,k in jobs})==69
    controls={c for c,m,k in jobs if not m}
    assert set(BRACKETS)<=controls
    for c,m,k in jobs:
        if m:
            assert c in controls and c%m["patch"]==0 and (6*c)%PATTERNS[k][1]==0


def test_repeatability_and_median():
    samples=[dict(cells=64,family=POD,rank=24,patch=4,pattern="stripe",
                  cycles=702,error=.1,cpu=t,wall=t/4,rep=i)
             for i,t in enumerate((5.,9.,4.))]
    r,=summarize(samples)
    assert (r["runs"],r["cpu"],r["cpu_min"],r["cpu_max"])==(3,5.,4.,9.)
    samples[1]["cycles"]=703
    with pytest.raises(ValueError,match="Nonrepeatable"):
        summarize(samples)


def test_joint_win_requires_accuracy_and_both_timings():
    def row(family,c,err,cpu,wall,**kwargs):
        return dict(family=family,cells=c,error=err,cpu=cpu,wall=wall,runs=3,
                    cpu_min=cpu-.1,cpu_max=cpu+.1,wall_min=wall-.1,wall_max=wall+.1,
                    pattern="native" if family==ATHENA else "stripe",final_density_min=.1,
                    final_pressure_min=.1,max_div_b=1.e-12,max_mean_drift=1.e-15,
                    reduced_fraction=.8,**kwargs)
    base=[row(ATHENA,512,0.,100.,30.),row(ATHENA,64,.25,9.,3.)]
    better=row(POD,64,.23,8.,2.)
    near_tie=row(POD,64,.24,8.95,2.95)
    slower_wall=row(POD,64,.22,7.,3.1)
    failed=row(POD,64,.2,6.,2.,bad_states=1)
    comparisons(base+[better,near_tie,slower_wall,failed])
    assert better["beats_native"]==better["separated_wins"]=="64"
    assert near_tie["beats_native"]=="64" and not near_tie["separated_wins"]
    assert not slower_wall["beats_native"] and not failed["beats_native"]
    assert slower_wall["with_native_frontier"] and not failed["with_native_frontier"]
