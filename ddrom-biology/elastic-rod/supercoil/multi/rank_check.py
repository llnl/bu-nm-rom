"""Validate the adaptive solutions with the independent whole-rod residual."""

import hashlib
import json
from pathlib import Path
import numpy as np
from run import TURNS
from verify import distance, zones
from multi import start, evaluate, pairs, D
from rod import DS


def main():
    digest = hashlib.sha256(np.load("frozen.npz")["basis"].tobytes()).hexdigest()
    assert digest == "fc685bdf9b232969b01f65d1c651f77dc699f6668911c9d0a5beb44c37f43dd2"
    arrays = {}
    for key in ("full", "sampled", "control", "prior", "adaptive"):
        with np.load(key + ".npz") as z:
            arrays[key] = dict(z)
    fixed = arrays["sampled"]
    control = arrays["control"]
    assert np.max(abs(control["x"] - fixed["x"])) < 1e-8
    assert np.max(abs(control["reaction"] - fixed["reaction"])) < 1e-6
    full = arrays["full"]
    a = arrays["adaptive"]
    prior = arrays["prior"]
    assert int(a["rank"]) == 6
    for key in ("low", "iterations", "pairs", "substeps", "rank", "limit"):
        assert np.array_equal(a[key], prior[key]), key
    changes = {
        key: float(np.max(abs(a[key] - prior[key])))
        for key in ("x", "torque", "reaction")
    }
    assert (
        changes["x"] < 1e-9 and changes["torque"] < 1e-9 and changes["reaction"] < 1e-7
    )
    retries = {
        key: int(a[key])
        for key in ("retries", "contact_free", "excessive_steps", "fallbacks")
    }
    m, _ = start(True)
    fixed_ids = m.fixed.copy()
    steps = []
    for k, turn in enumerate(TURNS):
        q = a["q"][k]
        n = int(a["low"][k])
        omit = m.ids[np.r_[0:n, 64 - n : 64], 9:-3].ravel()
        assert not np.any(q[omit]) and abs(q[-1] - turn * 2 * np.pi) < 1e-10
        m.fixed = np.r_[fixed_ids, omit]
        x, p, f, t, err, _ = evaluate(m, q, False)
        m.fixed = fixed_ids
        unprojected = evaluate(m, q, False)[4]
        assert err < 1e-9 and abs(t - a["torque"][k]) < 1e-9
        assert (
            abs(f.sum() - a["reaction"][k]) < 1e-8
            and np.max(abs(x - a["x"][k])) < 1e-10
        )
        assert set(map(tuple, p)) == set(map(tuple, pairs(fixed["x"][k])))
        assert set(map(tuple, p)) == set(map(tuple, pairs(prior["x"][k])))
        assert min(p[:, 0].min(), 4096 - p[:, 1].max()) >= (n + 1) * 64
        gap = distance(x) - D
        assert gap > 0
        groups = zones(p, f)
        assert len(groups) == (2 if 1.44 <= turn < 1.70 else 1)
        steps.append(
            dict(
                turn=turn,
                low_patches=2 * n,
                zones=groups,
                reaction=f.sum(),
                extension=x[-1, 0],
                torque=t,
                clearance=gap,
                retained_residual=err,
                full_basis_residual=unprojected,
            )
        )
    times = json.loads(Path("rank_times.json").read_text())
    med = {k: float(np.median(v)) for k, v in times.items()}
    ref = full["x"]
    rest = np.zeros_like(ref[0])
    rest[:, 0] = np.arange(len(rest)) * DS

    def norm(x):
        return np.linalg.norm(x, axis=(1, 2))

    summary = {}
    for key in ("sampled", "adaptive"):
        z = arrays[key]
        e = norm(z["x"] - ref) / norm(ref - rest)
        summary[key] = dict(
            peak_relative_displacement=max(e),
            final_relative_displacement=e[-1],
            final_relative_load=abs(z["reaction"][-1] / full["reaction"][-1] - 1),
            peak_absolute_load_error=max(abs(z["reaction"] - full["reaction"])),
        )
    for k, v in summary["adaptive"].items():
        assert v <= 1.01 * summary["sampled"][k]
    results = dict(
        basis_sha256=digest,
        compiled_loop=bool(a["accelerated"]),
        trial_diagnostics=retries,
        max_change_from_prior=changes,
        relative_to_prior=med["prior"] / med["adaptive"],
        median_seconds=med,
        speedup=med["full"] / med["adaptive"],
        relative_to_fixed=med["sampled"] / med["adaptive"],
        relative_to_control=med["control"] / med["adaptive"],
        mean_modes=12 - 6 * a["low"].mean() / 32,
        mean_low_patches=2 * a["low"].mean(),
        min_low_patches=int(2 * a["low"].min()),
        max_low_patches=int(2 * a["low"].max()),
        max_retained_residual=max(s["retained_residual"] for s in steps),
        max_full_basis_residual=max(s["full_basis_residual"] for s in steps),
        errors=summary,
    )
    print(results)
    results.update(error=e.tolist(), sampled=dict(steps=steps))
    Path("rank_metrics.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
