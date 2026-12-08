"""Compare coarser quasi-static paths at solved and interpolated load positions."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline

from benchmark import rel, validate
from sheet import Sheet, run, tri


def reconstruct(values, stride, mode):
    """Interpolate displacement only. No intermediate FEM fields are used."""
    n = len(values)
    t = np.arange((n-1)*stride+1)/stride
    if mode == "linear":
        lo = t.astype(int)
        a = (t-lo)[:, None, None, None]
        return values[lo]*(1-a)+values[np.minimum(lo+1, n-1)]*a
    # Form a small interpolation matrix, then apply it to all nodal histories.
    weights = CubicSpline(np.arange(n), np.eye(n))(t)
    return (weights @ values.reshape(n, -1)).reshape(len(t), *values.shape[1:])


def main():
    out = Path("runs")
    with np.load(out/"fit.npz") as z:
        basis, rule = z["T"], (z["ids"], z["weights"])
    meta = json.loads((out/"results.json").read_text())
    n, k = meta["n"], meta["edge_modes"]
    with np.load(out/"states.npz") as z:
        phases = z["phases"]
        assert len(phases) == 41, "Run benchmark.py with its default frame count first."
        original = z["full"]
    models = {"full": Sheet(n), "dd": Sheet(n, basis, k),
              "sampled": Sheet(n, basis, k, rule)}
    for model in models.values():
        run(model, [.25])
    jobs = [(name, stride) for name in models for stride in
            ([1] if name == "full" else [1, 2, 4])]
    data, rows = {}, {}
    for rep in range(3):
        for name, stride in jobs[rep*2:]+jobs[:rep*2]:
            key = f"{name}_{stride}"
            row = rows.setdefault(key, dict(seconds=[], solved_frames=len(phases[::stride])))
            values, rec, elapsed = run(models[name], phases[::stride])
            row["seconds"].append(elapsed)
            row["iterations"] = sum(it for it, _ in rec)
            row["max_residual"] = max(res for _, res in rec)
            assert row["max_residual"] < 1e-9
            values = np.asarray(values)
            if key in data:
                np.testing.assert_allclose(data[key], values, atol=1e-9, rtol=0)
            else:
                data[key] = values
            print(rep, key, round(elapsed, 4), flush=True)
            if stride == 1:
                continue
            for mode in ("cubic", "linear"):
                start = perf_counter()
                pred = reconstruct(values, stride, mode)
                dt = perf_counter()-start
                row.setdefault(mode, dict(total_seconds=[]))["total_seconds"].append(elapsed+dt)
                np.testing.assert_allclose(pred[::stride], values, atol=1e-11, rtol=0)
                del pred
    ref = data["full_1"]
    np.testing.assert_allclose(ref, original, atol=1e-9, rtol=0)
    strain, _, force = validate(ref, models["full"])
    weight = np.sqrt(np.bincount(tri.ravel()))[:, None]
    base = float(np.median(rows["full_1"]["seconds"]))

    def compare(pred, model, index):
        s, det, f = validate(pred, model)
        return dict(displacement=rel(ref[index]*weight, pred*weight),
                    fiber_strain=rel(strain[index], s), reaction=rel(force[index], f),
                    min_det=det)

    for name, stride in jobs:
        key = f"{name}_{stride}"
        row = rows[key]
        row["median"] = float(np.median(row["seconds"]))
        row["speedup"] = base/row["median"]
        if name == "full":
            continue
        model = models[name]
        row["solved"] = compare(data[key], model, slice(None, None, stride))
        if stride > 1:
            for mode in ("linear", "cubic"):
                sub = row[mode]
                sub["median"] = float(np.median(sub["total_seconds"]))
                sub["speedup"] = base/sub["median"]
                pred = reconstruct(data[key], stride, mode)
                sub.update(compare(pred, model, slice(None)))
                mask = np.arange(len(ref)) % stride != 0
                sub["skipped_only"] = compare(pred[mask], model, mask)
    result = dict(n=n, frames=len(ref), phases=phases.tolist(), models=rows)
    (out/"coarse_steps.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
