"""Export a small plot-only packet from the archived RMI development rollouts."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ARCHIVE = Path("runs/rmi_ddonly/overturning_gif")
TRAINING = Path("runs/rmi_dg_fine_20261225")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, what):
    if not condition:
        raise ValueError(what)


def quantize(y):
    require(np.isfinite(y).all() and y.min() > -1e-4 and y.max() < 1.0001, "Tracer bounds")
    return np.rint(255 * np.clip(y, 0, 1)).astype("u1")


def donor(root, arrays):
    base = root / TRAINING
    path = base / "donors" / "manifest.json"
    batch = read(path)["parents"]
    parent = batch[0]
    models = []
    for tag in ["t04-r068", "t04-r068-ae4-continued"]:
        p = base / "models" / tag
        info = read(p / "model.json")
        require(info["model_sha256"] == digest(p / "model.npz"), tag)
        require(info["manifest_sha256"] == digest(path), tag)
        require(info["parents"][0]["sha256"] == parent["trajectory_sha256"], tag)
        require(info["fit_split"] == parent["split"] == "train", tag)
        require(info["tile"] == 4 and info["learned_rank"] == 68 and info["analytic_rank"] == 3, tag)
        require(info["seed"] == 746235 and info["rows_per_parent_cap"] == 3200, tag)
        require(info["reconstruction"]["train"]["tiles"] == 25600, tag)
        models.append(dict(name=tag, sha256=info["model_sha256"],
                           training_source_sha256=info["source_sha256"]))
    sampling_source = root / "experiments/rmi_dg_2d/train_models.py"
    require(digest(sampling_source) == models[1]["training_source_sha256"], sampling_source)
    trans = root / ARCHIVE / "transverse.json"
    require(read(trans)["manifest_sha256"] == digest(path), trans)
    require(read(trans)["train"] == [b["id"] for b in batch if b["split"] == "train"], trans)
    p = path.parent / parent["path"]
    require(parent["id"] == "train-01" and parent["trajectory_sha256"] == digest(p), p)
    with np.load(p, allow_pickle=False) as a:
        q = a["states"]
        times = a["times"]
    nt, ny, nx, _ = q.shape
    require((nt, ny, nx) == (30, 192, 528), q.shape)
    # Same parent index, seed, stride and sample order as train_models.sample_parent.
    rng = np.random.default_rng(np.random.SeedSequence([746235, 0]))
    ys = np.arange(0, ny-3, 2)
    xs = np.arange(0, nx-3, 2)
    n = len(xs)*len(ys)
    t, pos = np.divmod(rng.choice((nt-1)*n, 3200, replace=False), n)
    yi, xi = np.divmod(pos, len(xs))
    t, y, x = t+1, ys[yi], xs[xi]
    col = x[:, None, None] + np.arange(4)[None, None, :]
    row = y[:, None, None] + np.arange(4)[None, :, None]
    samples = q[t[:, None, None], row, col]
    values = samples[..., 4] / samples[..., 0]
    # Reproduce the highest-contrast training example from the lower period.
    selected = int(np.argmax(np.where(y < 92, np.ptp(values, axis=(1, 2)), -1)))
    frame, y0, x0 = (int(v[selected]) for v in (t, y, x))
    tile = q[frame, y0:y0+4, x0:x0+4]
    require(np.array_equal(samples[selected], tile), "Training crop mismatch")
    arrays["donor"] = quantize(q[frame, ..., 4] / q[frame, ..., 0])
    return dict(parent=parent["id"], trajectory_sha256=digest(p), manifest_sha256=digest(path),
                seed=746235, parent_index=0, sample_index=selected, crop_lower_left_xy=[x0, y0],
                frame=frame, time=float(times[frame]), patch_shape=list(tile.shape),
                sampled_fields=["rho", "mx", "my", "E", "rhoY"], grid=[nx, ny],
                geometry=[parent["config"][k] for k in ("width", "height")],
                patch_sha256=hashlib.sha256(np.ascontiguousarray(tile)).hexdigest(),
                models=models, transverse_sha256=digest(trans))


def case_packet(root, legacy, item, arrays, i, training):
    p = root / item["case"]
    summary = read(p / "summary.json")
    physical = summary["config"].copy()
    nx, ny = physical.pop("nx"), physical.pop("ny")
    require([nx, ny] == item["grid"], p)
    if i == 0:
        source = p.parent / "fine_fp32.c"
        require(summary["sources"][source.name] == digest(source) and "SSPRK2" in source.read_text(), p)
    else:
        require(summary["integrator"] == "SSPRK2", p)
    require(digest(p / "trajectory.npz") == summary["trajectory_sha256"] == item["trajectory_sha256"], p)
    with np.load(p / "trajectory.npz", allow_pickle=False) as a:
        times, states = a["times"], a["states"]
    require(states.shape == (105, ny, nx, 5) and states.dtype == np.float32, p)
    require(hashlib.sha256(np.ascontiguousarray(states)).hexdigest() ==
            summary["states_float32_sha256"] == item["states_float32_sha256"], p)
    require(np.array_equal(times, np.linspace(0, 5.2, 105)) and np.array_equal(times, legacy["times"]), p)
    require(summary["translated_periods"] == 2 and summary["computed_ny"] == ny//2, p)
    require(np.array_equal(states[:, :ny//2], states[:, ny//2:]), "Period identity")
    require(np.min(states[..., 0]) > 0, "Positive density")
    y = states[:, :ny//2, :, 4] / states[:, :ny//2, :, 0]
    arrays[f"field{i}"] = quantize(y)
    # Use exact FP32 crossings before display quantization. The count spans both periods.
    check = read(p / "persistent-fold.json")
    check = check.get("native", check)
    rows = check["persistent_row_indices_by_time"]
    require(len(rows) == len(times) and len(rows[-1]) == item["terminal_persistent_rows"], p)
    marks = []
    for slab, ids in zip(y, rows, strict=True):
        points = []
        for row in ids:
            if row >= ny//2:
                continue
            r = slab[row].astype(float)
            j = np.flatnonzero((r[:-1] >= .5) & (r[1:] < .5))
            require(len(j) > 0, "No reverse crossing")
            for point in j+.5+(.5-r[j])/(r[j+1]-r[j]):
                points.append([4*point/nx, (row+.5)/ny])
        marks.append(points)
    record = {k: item[k] for k in ("row", "case", "grid", "trajectory_sha256", "states_float32_sha256")}
    require(check["persistent"]["first_time"] == item["persistent_onset"], p)
    record.update(fold_sha256=digest(p / "persistent-fold.json"), rows=[len(v) for v in rows],
                  marks=marks, persistent_onset=item["persistent_onset"])
    if i == 0:
        center = 4 * (1 - y.mean(axis=(1, 2), dtype=float)) - .045
        require(np.allclose(center, legacy["zoom_centers_x"], rtol=0, atol=1e-9), "Tracking window")
    if i >= 2:
        require(check["persistent_masks_identical"] and check["terminal_branch_cells_identical"], p)
        require(summary["stage_evidence_sha256"] == item["stage_evidence_sha256"] ==
                digest(p / "stage_evidence.npz"), p)
        require(summary["model_sha256"] == training["models"][i-2]["sha256"], p)
        require(summary["donor_manifest_sha256"] == training["manifest_sha256"] and
                summary["transverse_fit_sha256"] == training["transverse_sha256"], p)
        require(summary["transverse_rank"] == 5 and summary["transverse_samples"] == 6, p)
        record.update(model_sha256=summary["model_sha256"], stage_evidence_sha256=item["stage_evidence_sha256"])
        # Locate initially mixed 4-column groups, including two padding groups on each side.
        light = states[0, :ny//2, :, 0] - states[0, :ny//2, :, 4]
        heavy = states[0, :ny//2, :, 4]
        hot = (light.mean(axis=0) > 1e-6) & (heavy.mean(axis=0) > 1e-6)
        active = np.flatnonzero(hot.reshape(-1, 4).any(axis=1))
        start, end = 4*(active[0]-2), 4*(active[-1]+3)
        require(np.all(np.diff(active) == 1), "Disjoint initial groups")
        with np.load(p / "stage_evidence.npz", allow_pickle=False) as evidence:
            h = evidence["history"]
            require(h[0, 3] == 3 and 0 < h[1, 0] < 64, "Initial groups")
            require(2*h[1, 0]*(nx-(end-start)) == h[1, 1], "Initial rank split")
        record["initial_active_x_range"] = [int(start), int(end)]
    return physical, record


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Root of the development archive")
    parser.add_argument("--out", required=True, type=Path, help="Fresh packet directory")
    args = parser.parse_args()
    folder = args.archive / ARCHIVE
    legacy = read(folder / "rmi_overturning_comparison.json")
    original = folder / "rmi_overturning_comparison.gif"
    require(digest(original) == legacy["gif_sha256"], original)
    with Image.open(original) as gif:
        require(gif.n_frames == 105 and gif.info["loop"] == 0, original)
        for k in (0, 52, 104):
            gif.seek(k)
            gif.load()
            require(gif.info["duration"] == legacy["duration_ms"][k], original)
    arrays = {}
    training = donor(args.archive, arrays)
    cases, configs = [], []
    for i, item in enumerate(legacy["cases"]):
        config, record = case_packet(args.archive, legacy, item, arrays, i, training)
        cases.append(record)
        configs.append(config)
    require(len(cases) == 4 and all(c == configs[0] for c in configs), "Shared configuration")
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "tracer.npz"
    np.savez_compressed(path, **arrays)
    meta = dict(family="RMI development c10", exporter_sha256=digest(Path(__file__)),
                legacy_gif_sha256=digest(original),
                legacy_renderer_sha256=digest(folder / "render_gif.py"), cases=cases,
                tracer_sha256=digest(path), donor=training, config=configs[0], times=legacy["times"],
                zoom_centers_x=legacy["zoom_centers_x"], criteria=read(
                    args.archive / cases[0]["case"] / "persistent-fold.json")["criteria"])
    (args.out / "source.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{path}    {path.stat().st_size:,} bytes    {digest(path)}")


if __name__ == "__main__":
    main()
