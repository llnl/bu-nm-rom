"""Frozen-basis right-wall test. Run after prepare.py, without refitting."""

import argparse
import hashlib
import json
import platform
from statistics import median

from single import run, setup
import numpy as np
import density as d

out = d.here / "wall_output"
cases = [(256, 1200), (512, 2100)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contact(a):
    # First stored frame with a -1 K front at the last bottom-500 m cell column.
    hits = np.flatnonzero(a[:, :10, -1].min(axis=1) <= -1)
    return int(hits[0]) if hits.size else None


def rise(a):
    # Topmost cell center in the last column colder than or equal to -1 K.
    return np.max(np.where(a[:, :, -1] <= -1, (np.arange(d.NZ) + 0.5) * d.H, 0), axis=1)


def relative(a, b):
    def norm(x):
        return np.sqrt(np.einsum("ijk,ijk->i", x, x))

    return norm(b - a) / norm(a)


def reference(nx, end, reuse):
    path = out / f"ref{nx}.npy"
    shape = (end // 5 + 1, d.NZ, nx)
    if not reuse:
        tmp = out / f"partial{nx}.npy"
        ref = np.lib.format.open_memmap(tmp, "w+", float, shape)
        for j, (q, _) in enumerate(d.trajectory(nx, 15.0, 4000.0, end)):
            ref[j] = q[0]
        ref.flush()
        del ref
        tmp.replace(path)
    ref = np.load(path, mmap_mode="r")
    if (
        ref.shape != shape
        or not np.isfinite(ref).all()
        or not np.all(ref.min((1, 2)) < -1)
    ):
        raise ValueError("invalid reference trajectory")
    np.testing.assert_array_equal(ref[0], d.start(nx, 15.0, 4000.0)[0])
    return ref


def benchmark(nx, end, ref, dest, optimized):
    configs = {
        "full_grid": dict(rank=0, tol=-1, nz=128, threshold=0),
        "active_full": dict(rank=0, threshold=0),
        "ddfem": {},
    }
    if optimized:
        configs["original_grid"] = configs["full_grid"].copy()
        configs["original_ddfem"] = {}
        for key in ("full_grid", "active_full", "ddfem"):
            configs[key].update(method="rk9", steps=1)
    times = {k: [] for k in configs}
    stats = {}
    hit = contact(ref)
    assert hit is not None and 120 < hit < len(ref) - 1
    for rnd in range(8):
        for k in np.random.default_rng(101 + rnd).permutation(list(configs)):
            a, t, counts = run(nx=nx, end=end, **configs[k])
            if rnd:
                times[k].append(t)
            else:
                err = relative(ref, a)
                stats[k] = dict(final_pct=100 * err[-1], peak_pct=100 * err.max())
                if k == "ddfem":
                    np.save(dest / f"rom{nx}.npy", a)
                    local = relative(ref[hit:, :, -16:], a[hit:, :, -16:])
                    hr, ha = rise(ref), rise(a)
                    pred_hit = contact(a)
                    assert pred_hit is not None
                    stats[k].update(
                        impact_s=5 * pred_hit,
                        impact_error_pct=100 * err[hit],
                        preimpact_peak_pct=100 * err[:hit].max(),
                        postimpact_peak_pct=100 * err[hit:].max(),
                        wall_strip_final_pct=100 * local[-1],
                        wall_strip_peak_pct=100 * local.max(),
                        wall_strip_peak_s=int(5 * (hit + np.argmax(local))),
                        max_wall_abs_K=float(
                            abs(a[hit:, :, -1] - ref[hit:, :, -1]).max()
                        ),
                        wall_peak_height_m=float(ha.max()),
                        wall_height_final_m=float(ha[-1]),
                        max_integral_drift=float(
                            abs(a.sum((1, 2), dtype=float) / ref[0].sum() - 1).max()
                        ),
                        active_mean=float(counts[0].mean()),
                        dense_mean=float(counts[1].mean()),
                    )
                    np.savetxt(
                        dest / f"history{nx}.csv",
                        np.column_stack(
                            (
                                np.arange(len(a)) * 5,
                                100 * err,
                                np.r_[np.full(hit, np.nan), 100 * local],
                                hr,
                                ha,
                                ref[:, :, -1].min(1),
                                a[:, :, -1].min(1),
                            )
                        ),
                        delimiter=",",
                        fmt="%.10g",
                        header="time_s,global_error_pct,last_800m_error_pct,ref_height_m,rom_height_m,ref_wall_min_K,rom_wall_min_K",
                        comments="",
                    )
                    assert (
                        abs(hit - pred_hit) <= 1
                        and err.max() < 0.01
                        and abs(hr.max() - ha.max()) <= 100
                    )
            del a
    for k, ts in times.items():
        stats[k].update(times_s=ts, median_s=median(ts))
    if optimized:
        stats.update(
            speedup_vs_original_grid=median(times["original_grid"])
            / median(times["ddfem"]),
            speedup_vs_original_ddfem=median(times["original_ddfem"])
            / median(times["ddfem"]),
        )
        assert stats["ddfem"]["peak_pct"] < stats["original_ddfem"]["peak_pct"]
        assert stats["ddfem"]["wall_strip_peak_pct"] < (0.128 if nx == 256 else 0.102)
        assert stats["ddfem"]["max_integral_drift"] < 1e-6
        assert pred_hit == hit and ha[-1] == hr[-1]
    return dict(
        nx=nx,
        end_s=end,
        reference_impact_s=hit * 5,
        reference_peak_height_m=float(hr.max()),
        reference_height_final_m=float(hr[-1]),
        speedup=median(times["full_grid"]) / median(times["ddfem"]),
        **stats,
    )


def same_step(test, dest, optimized):
    """Compare against native controls with the same FP32 integration settings."""
    nx = test["nx"]
    a = np.load(dest / f"rom{nx}.npy", mmap_mode="r")
    for key, opts in [("full_grid", dict(tol=-1, nz=128)), ("active_full", {})]:
        if optimized:
            opts.update(method="rk9", steps=1)
        ctrl, _, _ = run(nx=nx, end=test["end_s"], rank=0, threshold=0, **opts)
        error = 100 * relative(ctrl.astype(float), a)
        test["ddfem"][f"vs_{key}_pct"] = dict(final=error[-1], peak=error.max())
        del ctrl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--reuse-reference",
        action="store_true",
        help="use existing wall_output/ref*.npy for identical runs",
    )
    ap.add_argument(
        "--optimized",
        action="store_true",
        help="compare nine-stage integration with the original RK4 runs",
    )
    args = ap.parse_args()
    out.mkdir(exist_ok=True)
    dest = out / "optimized" if args.optimized else out
    dest.mkdir(exist_ok=True)
    hashes = {
        f: digest(d.here / f)
        for f in ["modes.npy", "gram.npy", "training0.npy", "training1.npy"]
    }
    data = dict(
        platform=platform.platform(),
        method="rk9" if args.optimized else "rk4",
        sha256=hashes,
        sites=setup(48, 16, 10)[1].tolist(),
        training=[],
        tests=[],
    )
    for j in range(2):
        a = np.load(d.here / f"training{j}.npy", mmap_mode="r")
        assert a.shape == (121, 128, 256) and contact(a) is None
        data["training"].append(
            dict(
                farthest_front_m=float(np.nanmax([d.front(x) for x in a])),
                max_abs_wall_K=float(abs(a[:, :, -1]).max()),
            )
        )
    for nx, end in cases:
        print("Testing", nx, end, flush=True)
        result = benchmark(
            nx, end, reference(nx, end, args.reuse_reference), dest, args.optimized
        )
        same_step(result, dest, args.optimized)
        print(result, flush=True)
        data["tests"].append(result)
    assert all(digest(d.here / f) == h for f, h in hashes.items())
    (dest / "wall.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
