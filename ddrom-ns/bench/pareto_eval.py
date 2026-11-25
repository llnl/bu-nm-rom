#!/usr/bin/env python3
"""
Pareto evaluation for ddrom-ns bench results.

- Matches cases by case_id (case_000000 etc.)
- Requires identical FOM/DDROM case-id sets for every model
- Compares snapshots by array index; index 0 is time dt and index S-1 is S*dt
- Computes relative L2 errors per snapshot (time) for fields: u, v, p, and an aggregated "all"
- Also computes spatio-temporal relative L2 and max global-normalized error
- Case-wise metrics:
    u_err_mean_k = mean_t relL2(u_rom - u_fom)
    u_err_max_k  = max_t  relL2(u_rom - u_fom)
  (same for v, p, all)
- Aggregate per model_tag:
    typical error = mean_k(err_mean_k)
    worst error   = max_k(err_max_k)
    typical speed = mean_k(speedup_k)
    worst speed   = min_k(speedup_k)
- Also records mean/min/max and the extremal case IDs for every case metric

Plotting:
- Pareto PNGs show case-mean error in percent versus case-mean speedup.
- Additional *_range.png plots show all paired case points and independent
  error/speedup min-max ranges around the mean point.
- Default field: "all" error only (more intuitive; speedup is shared).
- Optional: also plot u/v/p separately via --plot_fields u,v,p
- Optional: also plot relative error and RMSE over time via --plot_time_errors
  (time axis is canonical dt, 2*dt, ..., S*dt)
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np

# Safer for headless/HPC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines


EPS = 1e-12
ERROR_PERCENT_SCALE = 100.0
PARETO_FIGSIZE = (7.0, 7.0)


def parse_case_id(case_dir: Path) -> int:
    m = re.match(r"case_(\d+)$", case_dir.name)
    if not m:
        raise ValueError(f"Not a case dir: {case_dir}")
    return int(m.group(1))


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def load_npz(path: Path) -> Dict[str, Any]:
    required = ("velocity", "pressure", "saved_steps", "dt")
    optional = ("angles_deg",)
    with np.load(path, allow_pickle=False) as data:
        missing = [key for key in required if key not in data.files]
        if missing:
            raise KeyError(f"{path} missing required snapshot keys: {missing}")
        return {
            key: data[key]
            for key in (*required, *optional)
            if key in data.files
        }


def rel_l2(err: np.ndarray, ref: np.ndarray, eps: float = EPS) -> float:
    num = float(np.linalg.norm(err.ravel(), ord=2))
    den = float(np.linalg.norm(ref.ravel(), ord=2)) + eps
    return num / den


def rmse(err: np.ndarray) -> float:
    return float(np.sqrt(np.mean(err * err)))


def rel_l2_all(du: np.ndarray, dv: np.ndarray, dp: np.ndarray,
               u: np.ndarray, v: np.ndarray, p: np.ndarray,
               eps: float = EPS) -> float:
    # sqrt(||du||^2+||dv||^2+||dp||^2) / (sqrt(||u||^2+||v||^2+||p||^2) + eps)
    du_n = float(np.linalg.norm(du.ravel(), ord=2))
    dv_n = float(np.linalg.norm(dv.ravel(), ord=2))
    dp_n = float(np.linalg.norm(dp.ravel(), ord=2))
    num = (du_n * du_n + dv_n * dv_n + dp_n * dp_n) ** 0.5

    u_n = float(np.linalg.norm(u.ravel(), ord=2))
    v_n = float(np.linalg.norm(v.ravel(), ord=2))
    p_n = float(np.linalg.norm(p.ravel(), ord=2))
    den = (u_n * u_n + v_n * v_n + p_n * p_n) ** 0.5 + eps

    return num / den


def rmse_all(du: np.ndarray, dv: np.ndarray, dp: np.ndarray) -> float:
    total_sq = float(np.sum(du * du) + np.sum(dv * dv) + np.sum(dp * dp))
    total_dof = du.size + dv.size + dp.size
    return (total_sq / max(total_dof, 1)) ** 0.5


def ratio_from_sq(num_sq: float, den_sq: float, eps: float = EPS) -> float:
    return (num_sq ** 0.5) / (den_sq ** 0.5 + eps)


def scalar_value(data: Dict[str, Any], key: str, source: Path) -> float:
    values = np.asarray(data[key], dtype=float).reshape(-1)
    if values.size != 1:
        raise ValueError(f"Expected scalar '{key}' in {source}, got shape {np.asarray(data[key]).shape}")
    value = float(values[0])
    if not np.isfinite(value):
        raise ValueError(f"Non-finite '{key}' in {source}: {value}")
    return value


def canonical_time_values(dt: float, n_snapshots: int) -> np.ndarray:
    """
    Snapshot array index 0 represents time dt, and index S-1 represents S*dt.

    saved_steps is intentionally not used for alignment because legacy FOM files
    can contain zero-based labels even though their fields were saved after the
    first completed timestep.
    """
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"dt must be finite and positive, got {dt}")
    if n_snapshots <= 0:
        raise ValueError(f"n_snapshots must be positive, got {n_snapshots}")
    return np.arange(1, n_snapshots + 1, dtype=float) * dt


def summarize_case_values(case_ids: List[int], values: List[float], metric_name: str) -> Dict[str, Any]:
    if len(case_ids) != len(values):
        raise ValueError(
            f"case_ids/value length mismatch for {metric_name}: "
            f"{len(case_ids)} vs {len(values)}"
        )
    if not values:
        raise ValueError(f"No case values available for {metric_name}")

    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{metric_name} contains non-finite or non-scalar case values")

    min_index = int(np.argmin(arr))
    max_index = int(np.argmax(arr))
    return {
        "mean": float(arr.mean()),
        "min": float(arr[min_index]),
        "max": float(arr[max_index]),
        "min_case_id": int(case_ids[min_index]),
        "max_case_id": int(case_ids[max_index]),
    }


def gather_cases(test_root: Path) -> Dict[int, Path]:
    cases = {}
    for d in sorted(test_root.glob("case_*")):
        if d.is_dir():
            cases[parse_case_id(d)] = d
    return cases


def parse_model_tag(tag: str) -> Tuple[str, str]:
    """
    Returns:
      model_type: prefix before first underscore (pod/ae/cluster_pod/...)
      dim_str:    "(u=20,v=17,p=17)" parsed from *_u_r20 / *_u_z20 patterns
    """
    model_type = tag.split("_", 1)[0]

    def find_int(pattern: str) -> Optional[int]:
        m = re.search(pattern, tag)
        return int(m.group(1)) if m else None

    u = find_int(r"_u_[rz](\d+)")
    v = find_int(r"_v_[rz](\d+)")
    p = find_int(r"_p_[rz](\d+)")

    if u is None: u = find_int(r"u_[rz](\d+)")
    if v is None: v = find_int(r"v_[rz](\d+)")
    if p is None: p = find_int(r"p_[rz](\d+)")

    dim_str = f"(u={u if u is not None else '?'},v={v if v is not None else '?'},p={p if p is not None else '?'})"
    return model_type, dim_str


def dimension_sort_key(dim_str: str) -> Tuple[int, ...]:
    """Return latent dimensions as integers for natural numeric ordering."""
    return tuple(int(value) for value in re.findall(r"\d+", dim_str))


def model_legend_label(model_type: str) -> str:
    """Use the LS label only for POD; all other model types are nonlinear."""
    model_name = model_type.upper()
    prefix = "DD-LS-ROM" if model_type.lower() == "pod" else "DD-NM-ROM"
    return f"{prefix} ({model_name})"


def model_configuration_label(model_type: str, dim_str: str) -> str:
    """Return one external-legend label for a model and latent configuration."""
    compact_dims = (
        dim_str.replace("u=", "").replace("v=", "").replace("p=", "").replace(",", ", ")
    )
    return f"{model_legend_label(model_type)} {compact_dims}"


def compute_case_metrics(
    fom_case_dir: Path,
    rom_case_dir: Path,
    check_angles: bool = True,
    keep_time_series: bool = False,
) -> Dict[str, Any]:
    fom_summary_path = fom_case_dir / "summary.json"
    rom_summary_path = rom_case_dir / "summary.json"
    fom_snapshots_path = fom_case_dir / "snapshots.npz"
    rom_snapshots_path = rom_case_dir / "snapshots.npz"

    Fsum = load_json(fom_summary_path)
    Rsum = load_json(rom_summary_path)
    for label, summary, path in (
        ("FOM", Fsum, fom_summary_path),
        ("DDROM", Rsum, rom_summary_path),
    ):
        if summary.get("status") != "ok":
            raise ValueError(f"{label} summary status is not 'ok' in {path}: {summary.get('status')!r}")

    F = load_npz(fom_snapshots_path)
    R = load_npz(rom_snapshots_path)

    if check_angles:
        if "angles_deg" not in F or "angles_deg" not in R:
            raise KeyError(
                f"angles_deg is required when angle checking is enabled: "
                f"{fom_case_dir} vs {rom_case_dir}"
            )
        angles_f = np.asarray(F["angles_deg"], dtype=float)
        angles_r = np.asarray(R["angles_deg"], dtype=float)
        if angles_f.shape != angles_r.shape or not np.allclose(angles_f, angles_r):
            raise ValueError(f"angles_deg mismatch: {fom_case_dir} vs {rom_case_dir}")

    # Compare snapshots strictly by array index. saved_steps is retained only
    # for provenance because legacy FOM files can contain zero-based labels.
    fs = np.asarray(F["saved_steps"])
    rs = np.asarray(R["saved_steps"])
    vel_f = F["velocity"]   # (S, nx, ny, 2)
    vel_r = R["velocity"]
    pre_f = F["pressure"]   # (S, nx, ny)
    pre_r = R["pressure"]

    if vel_f.ndim != 4 or vel_f.shape[-1] != 2:
        raise ValueError(f"Unexpected velocity shape {vel_f.shape} in {fom_case_dir}")
    if vel_r.ndim != 4 or vel_r.shape[-1] != 2:
        raise ValueError(f"Unexpected velocity shape {vel_r.shape} in {rom_case_dir}")
    if pre_f.ndim != 3 or pre_r.ndim != 3:
        raise ValueError(
            f"Unexpected pressure shapes {pre_f.shape} and {pre_r.shape}: "
            f"{fom_case_dir} vs {rom_case_dir}"
        )
    if vel_f.shape != vel_r.shape or pre_f.shape != pre_r.shape:
        raise ValueError(
            f"snapshot shapes mismatch: {fom_case_dir} vs {rom_case_dir}; "
            f"velocity={vel_f.shape} vs {vel_r.shape}, "
            f"pressure={pre_f.shape} vs {pre_r.shape}"
        )
    if pre_f.shape != vel_f.shape[:-1]:
        raise ValueError(
            f"velocity/pressure shape mismatch in {fom_case_dir}: "
            f"{vel_f.shape} vs {pre_f.shape}"
        )

    S = vel_f.shape[0]
    if S <= 0:
        raise ValueError(f"No snapshots in {fom_case_dir}")
    if fs.ndim != 1 or rs.ndim != 1 or len(fs) != S or len(rs) != S:
        raise ValueError(
            f"saved_steps/snapshot count mismatch: {fom_case_dir} vs {rom_case_dir}; "
            f"S={S}, fom_saved_steps_shape={fs.shape}, rom_saved_steps_shape={rs.shape}"
        )

    dt_f = scalar_value(F, "dt", fom_snapshots_path)
    dt_r = scalar_value(R, "dt", rom_snapshots_path)
    if dt_f <= 0.0 or dt_r <= 0.0 or not np.isclose(dt_f, dt_r):
        raise ValueError(
            f"dt mismatch or non-positive dt: {fom_case_dir} ({dt_f}) "
            f"vs {rom_case_dir} ({dt_r})"
        )
    for label, summary, dt, path in (
        ("FOM", Fsum, dt_f, fom_summary_path),
        ("DDROM", Rsum, dt_r, rom_summary_path),
    ):
        if "num_snaps" in summary and int(summary["num_snaps"]) != S:
            raise ValueError(
                f"{label} summary num_snaps mismatch in {path}: "
                f"{summary['num_snaps']} vs array count {S}"
            )
        if "dt" in summary and not np.isclose(float(summary["dt"]), dt):
            raise ValueError(
                f"{label} summary dt mismatch in {path}: {summary['dt']} vs snapshot dt {dt}"
            )

    eu = np.empty(S, dtype=float)
    ev = np.empty(S, dtype=float)
    ep = np.empty(S, dtype=float)
    eall = np.empty(S, dtype=float)
    if keep_time_series:
        ru = np.empty(S, dtype=float)
        rv = np.empty(S, dtype=float)
        rp = np.empty(S, dtype=float)
        rall = np.empty(S, dtype=float)

    fields = ("u", "v", "p", "all")
    st_err_sq = {field: 0.0 for field in fields}
    st_ref_sq = {field: 0.0 for field in fields}
    max_err_sq = {field: 0.0 for field in fields}
    max_ref_sq = {field: 0.0 for field in fields}

    for s in range(S):
        u_f = vel_f[s, ..., 0]
        v_f = vel_f[s, ..., 1]
        u_r = vel_r[s, ..., 0]
        v_r = vel_r[s, ..., 1]

        du = u_r - u_f
        dv = v_r - v_f
        dp = pre_r[s] - pre_f[s]

        u_err_sq = float(np.sum(du * du))
        v_err_sq = float(np.sum(dv * dv))
        p_err_sq = float(np.sum(dp * dp))
        all_err_sq = u_err_sq + v_err_sq + p_err_sq

        u_ref_sq = float(np.sum(u_f * u_f))
        v_ref_sq = float(np.sum(v_f * v_f))
        p_ref_sq = float(np.sum(pre_f[s] * pre_f[s]))
        all_ref_sq = u_ref_sq + v_ref_sq + p_ref_sq

        for field, err_sq, ref_sq in (
            ("u", u_err_sq, u_ref_sq),
            ("v", v_err_sq, v_ref_sq),
            ("p", p_err_sq, p_ref_sq),
            ("all", all_err_sq, all_ref_sq),
        ):
            st_err_sq[field] += err_sq
            st_ref_sq[field] += ref_sq
            max_err_sq[field] = max(max_err_sq[field], err_sq)
            max_ref_sq[field] = max(max_ref_sq[field], ref_sq)

        eu[s] = rel_l2(du, u_f)
        ev[s] = rel_l2(dv, v_f)
        ep[s] = rel_l2(dp, pre_f[s])
        eall[s] = rel_l2_all(du, dv, dp, u_f, v_f, pre_f[s])
        if keep_time_series:
            ru[s] = rmse(du)
            rv[s] = rmse(dv)
            rp[s] = rmse(dp)
            rall[s] = rmse_all(du, dv, dp)

    wall_f = float(Fsum["wall_s"])
    wall_r = float(Rsum["wall_s"])
    if not np.isfinite(wall_f) or wall_f <= 0.0:
        raise ValueError(f"Invalid FOM wall_s in {fom_summary_path}: {wall_f}")
    if not np.isfinite(wall_r) or wall_r <= 0.0:
        raise ValueError(f"Invalid DDROM wall_s in {rom_summary_path}: {wall_r}")
    speedup = wall_f / wall_r

    metrics = {
        "u_err_mean": float(eu.mean()),
        "u_err_max":  float(eu.max()),
        "v_err_mean": float(ev.mean()),
        "v_err_max":  float(ev.max()),
        "p_err_mean": float(ep.mean()),
        "p_err_max":  float(ep.max()),
        "all_err_mean": float(eall.mean()),
        "all_err_max":  float(eall.max()),
        "u_err_st_rel_l2": ratio_from_sq(st_err_sq["u"], st_ref_sq["u"]),
        "v_err_st_rel_l2": ratio_from_sq(st_err_sq["v"], st_ref_sq["v"]),
        "p_err_st_rel_l2": ratio_from_sq(st_err_sq["p"], st_ref_sq["p"]),
        "all_err_st_rel_l2": ratio_from_sq(st_err_sq["all"], st_ref_sq["all"]),
        "u_err_max_gne": ratio_from_sq(max_err_sq["u"], max_ref_sq["u"]),
        "v_err_max_gne": ratio_from_sq(max_err_sq["v"], max_ref_sq["v"]),
        "p_err_max_gne": ratio_from_sq(max_err_sq["p"], max_ref_sq["p"]),
        "all_err_max_gne": ratio_from_sq(max_err_sq["all"], max_ref_sq["all"]),
        "fom_wall_s": float(wall_f),
        "rom_wall_s": float(wall_r),
        "speedup": float(speedup),
        "alignment": {
            "policy": "index_order",
            "n_snapshots": int(S),
            "dt": float(dt_f),
            "time_step_start": 1,
            "time_step_end": int(S),
            "fom_saved_steps": fs.tolist(),
            "rom_saved_steps": rs.tolist(),
        },
    }

    if keep_time_series:
        metrics["time_series"] = {
            "saved_steps": np.asarray(fs).tolist(),
            "rom_saved_steps": np.asarray(rs).tolist(),
            "canonical_steps": np.arange(1, S + 1, dtype=int).tolist(),
            "time": canonical_time_values(dt_f, S).tolist(),
            "u": eu.tolist(),
            "v": ev.tolist(),
            "p": ep.tolist(),
            "all": eall.tolist(),
            "rmse": {
                "u": ru.tolist(),
                "v": rv.tolist(),
                "p": rp.tolist(),
                "all": rall.tolist(),
            },
        }

    return metrics


def evaluate_model(
    root_nsub_xXnsub_y: Path,
    model_tag: str,
    check_angles: bool = True,
    keep_time_series: bool = False,
) -> Dict[str, Any]:
    fom_root = root_nsub_xXnsub_y / "fom" / "test"
    rom_root = root_nsub_xXnsub_y / "ddrom" / model_tag / "test"

    fom_cases = gather_cases(fom_root)
    rom_cases = gather_cases(rom_root)

    fom_case_ids = set(fom_cases)
    rom_case_ids = set(rom_cases)
    if not fom_case_ids or not rom_case_ids:
        raise RuntimeError(
            f"No cases for model_tag={model_tag}: "
            f"fom_case_ids={sorted(fom_case_ids)}, rom_case_ids={sorted(rom_case_ids)}"
        )

    missing_fom = sorted(rom_case_ids - fom_case_ids)
    missing_rom = sorted(fom_case_ids - rom_case_ids)
    if missing_fom or missing_rom:
        raise RuntimeError(
            f"FOM/DDROM case ID mismatch for model_tag={model_tag}: "
            f"missing_fom_case_ids={missing_fom}, missing_rom_case_ids={missing_rom}"
        )
    common = sorted(fom_case_ids)

    # per-case lists
    u_mean, u_max = [], []
    v_mean, v_max = [], []
    p_mean, p_max = [], []
    all_mean, all_max = [], []
    fom_wall, rom_wall = [], []
    spd = []
    alignment_cases = []
    metric_fields = ("u", "v", "p", "all")
    st_rel_l2 = {field: [] for field in metric_fields}
    max_gne = {field: [] for field in metric_fields}
    time_series = {
        "case_ids": [],
        "saved_steps": [],
        "rom_saved_steps": [],
        "canonical_steps": [],
        "time": [],
        "u": [],
        "v": [],
        "p": [],
        "all": [],
        "rmse": {
            "u": [],
            "v": [],
            "p": [],
            "all": [],
        },
    }

    for cid in common:
        m = compute_case_metrics(
            fom_cases[cid],
            rom_cases[cid],
            check_angles=check_angles,
            keep_time_series=keep_time_series,
        )
        u_mean.append(m["u_err_mean"]); u_max.append(m["u_err_max"])
        v_mean.append(m["v_err_mean"]); v_max.append(m["v_err_max"])
        p_mean.append(m["p_err_mean"]); p_max.append(m["p_err_max"])
        all_mean.append(m["all_err_mean"]); all_max.append(m["all_err_max"])
        fom_wall.append(m["fom_wall_s"])
        rom_wall.append(m["rom_wall_s"])
        spd.append(m["speedup"])
        alignment_cases.append({"case_id": cid, **m["alignment"]})
        for field in metric_fields:
            st_rel_l2[field].append(m[f"{field}_err_st_rel_l2"])
            max_gne[field].append(m[f"{field}_err_max_gne"])

        if keep_time_series:
            ts = m["time_series"]
            time_series["case_ids"].append(cid)
            for key in (
                "saved_steps",
                "rom_saved_steps",
                "canonical_steps",
                "time",
                "u",
                "v",
                "p",
                "all",
            ):
                time_series[key].append(ts[key])
            for key in ("u", "v", "p", "all"):
                time_series["rmse"][key].append(ts["rmse"][key])

    snapshot_counts = {case["n_snapshots"] for case in alignment_cases}
    if len(snapshot_counts) != 1:
        raise ValueError(
            f"snapshot count mismatch across cases for model_tag={model_tag}: "
            f"{sorted(snapshot_counts)}"
        )
    n_snapshots = int(next(iter(snapshot_counts)))
    dt = float(alignment_cases[0]["dt"])
    if any(not np.isclose(float(case["dt"]), dt) for case in alignment_cases[1:]):
        raise ValueError(f"dt mismatch across cases for model_tag={model_tag}")

    u_mean_a = np.asarray(u_mean); u_max_a = np.asarray(u_max)
    v_mean_a = np.asarray(v_mean); v_max_a = np.asarray(v_max)
    p_mean_a = np.asarray(p_mean); p_max_a = np.asarray(p_max)
    all_mean_a = np.asarray(all_mean); all_max_a = np.asarray(all_max)
    spd_a    = np.asarray(spd)
    st_rel_l2_a = {field: np.asarray(values) for field, values in st_rel_l2.items()}
    max_gne_a = {field: np.asarray(values) for field, values in max_gne.items()}

    case_metrics = {
        "u_err_mean": u_mean,
        "u_err_max": u_max,
        "v_err_mean": v_mean,
        "v_err_max": v_max,
        "p_err_mean": p_mean,
        "p_err_max": p_max,
        "all_err_mean": all_mean,
        "all_err_max": all_max,
        "u_err_st_rel_l2": st_rel_l2["u"],
        "v_err_st_rel_l2": st_rel_l2["v"],
        "p_err_st_rel_l2": st_rel_l2["p"],
        "all_err_st_rel_l2": st_rel_l2["all"],
        "u_err_max_gne": max_gne["u"],
        "v_err_max_gne": max_gne["v"],
        "p_err_max_gne": max_gne["p"],
        "all_err_max_gne": max_gne["all"],
        "fom_wall_s": fom_wall,
        "rom_wall_s": rom_wall,
        "speedup": spd,
    }
    case_stats = {
        metric_name: summarize_case_values(common, values, metric_name)
        for metric_name, values in case_metrics.items()
    }

    out = {
        "model_tag": model_tag,
        "n_cases": int(len(common)),
        "case_ids": common,
        "case_metrics": case_metrics,
        "case_stats": case_stats,
        "alignment": {
            "policy": "index_order",
            "time_definition": "time[snapshot_index] = (snapshot_index + 1) * dt",
            "n_snapshots": n_snapshots,
            "dt": dt,
            "time_step_start": 1,
            "time_step_end": n_snapshots,
            "cases": alignment_cases,
        },
        "summary": {
            # typical = mean of case-wise time-mean
            "u_typical": float(u_mean_a.mean()),
            "v_typical": float(v_mean_a.mean()),
            "p_typical": float(p_mean_a.mean()),
            "all_typical": float(all_mean_a.mean()),
            # worst = max of case-wise time-max
            "u_worst": float(u_max_a.max()),
            "v_worst": float(v_max_a.max()),
            "p_worst": float(p_max_a.max()),
            "all_worst": float(all_max_a.max()),
            # scalar metrics = mean of case-wise scalar metrics
            "u_st_rel_l2": float(st_rel_l2_a["u"].mean()),
            "v_st_rel_l2": float(st_rel_l2_a["v"].mean()),
            "p_st_rel_l2": float(st_rel_l2_a["p"].mean()),
            "all_st_rel_l2": float(st_rel_l2_a["all"].mean()),
            "u_max_gne": float(max_gne_a["u"].mean()),
            "v_max_gne": float(max_gne_a["v"].mean()),
            "p_max_gne": float(max_gne_a["p"].mean()),
            "all_max_gne": float(max_gne_a["all"].mean()),
            # speed typical/worst
            "speed_typical": float(spd_a.mean()),
            "speed_worst":   float(spd_a.min()),
        },
        "missing": {
            "missing_fom_case_ids": missing_fom,
            "missing_rom_case_ids": missing_rom,
        }
    }
    if keep_time_series:
        out["time_series"] = time_series

    return out


def discover_model_tags(root_nsub_xXnsub_y: Path,
                        exclude_prefix: str = "exclude_") -> List[str]:
    ddrom_root = root_nsub_xXnsub_y / "ddrom"
    if not ddrom_root.exists():
        return []

    tags = []
    for p in ddrom_root.iterdir():
        if not p.is_dir():
            continue
        if p.name.startswith(exclude_prefix):
            continue
        tags.append(p.name)

    return sorted(tags)


def plot_pareto(model_summaries: List[Dict[str, Any]], field: str, title: str, out_png: Path,
                include_worst: bool = False):
    """
    field in {"all","u","v","p"}

    - include_worst=False plots only the typical point.
    - include_worst=True plots only the worst point.
    - Color identifies the model type; marker identifies the latent dimensions.
    - The legend replaces per-point dimension annotations.
    """
    parsed = []
    for ms in model_summaries:
        model_tag = ms["model_tag"]
        model_type, dim_str = parse_model_tag(model_tag)
        parsed.append((model_type, dim_str, ms))
    parsed.sort(key=lambda x: (x[0], dimension_sort_key(x[1]), x[2]["model_tag"]))

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not color_cycle:
        color_cycle = ["C0","C1","C2","C3","C4","C5","C6","C7","C8","C9"]

    types_sorted = sorted({t for t, _, _ in parsed})
    type_to_color = {t: color_cycle[i % len(color_cycle)] for i, t in enumerate(types_sorted)}

    fig, ax = plt.subplots(figsize=PARETO_FIGSIZE)

    legend_handles = []
    seen_configurations = set()
    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
    dimensions_sorted = sorted(
        {dim_str for _, dim_str, _ in parsed},
        key=dimension_sort_key,
    )
    dimension_to_marker = {
        dim_str: marker_cycle[i % len(marker_cycle)]
        for i, dim_str in enumerate(dimensions_sorted)
    }

    for model_type, dim_str, ms in parsed:
        s = ms["summary"]
        c = type_to_color[model_type]
        marker = dimension_to_marker[dim_str]

        if include_worst:
            x = ERROR_PERCENT_SCALE * s[f"{field}_worst"]
            y = s["speed_worst"]
        else:
            x = ERROR_PERCENT_SCALE * s[f"{field}_typical"]
            y = s["speed_typical"]

        ax.scatter([x], [y], marker=marker, color=c)

        configuration = (model_type, dim_str)
        if configuration not in seen_configurations:
            seen_configurations.add(configuration)
            legend_handles.append(
                mlines.Line2D(
                    [], [], color=c, marker=marker, linestyle="None",
                    label=model_configuration_label(model_type, dim_str),
                )
            )

    xlabel = "All relative L2 error (%)" if field == "all" else f"{field} relative L2 error (%)"
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Speed-up")
    # ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5)
    if title:
        ax.set_title(title)

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            title="Model / latent dimensions (u, v, p)",
            loc="upper left",
            framealpha=0.92,
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_scalar_pareto(
    model_summaries: List[Dict[str, Any]],
    field: str,
    metric_key: str,
    metric_label: str,
    title: str,
    out_png: Path,
    xlabel: Optional[str] = None,
):
    """
    Plot one scalar error metric against typical speedup per model.

    Unlike plot_pareto(), this does not draw a worst point because metrics such
    as st_rel_l2 and max_gne are already single scalar values per model.
    """
    parsed = []
    for ms in model_summaries:
        model_tag = ms["model_tag"]
        model_type, dim_str = parse_model_tag(model_tag)
        parsed.append((model_type, dim_str, ms))
    parsed.sort(key=lambda x: (x[0], dimension_sort_key(x[1]), x[2]["model_tag"]))

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not color_cycle:
        color_cycle = ["C0","C1","C2","C3","C4","C5","C6","C7","C8","C9"]

    types_sorted = sorted({t for t, _, _ in parsed})
    type_to_color = {t: color_cycle[i % len(color_cycle)] for i, t in enumerate(types_sorted)}

    fig, ax = plt.subplots(figsize=PARETO_FIGSIZE)

    legend_handles = []
    seen_configurations = set()
    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
    dimensions_sorted = sorted(
        {dim_str for _, dim_str, _ in parsed},
        key=dimension_sort_key,
    )
    dimension_to_marker = {
        dim_str: marker_cycle[i % len(marker_cycle)]
        for i, dim_str in enumerate(dimensions_sorted)
    }

    for model_type, dim_str, ms in parsed:
        s = ms["summary"]
        x = ERROR_PERCENT_SCALE * s[metric_key]
        y = s["speed_typical"]
        c = type_to_color[model_type]
        marker = dimension_to_marker[dim_str]

        ax.scatter([x], [y], marker=marker, color=c)

        configuration = (model_type, dim_str)
        if configuration not in seen_configurations:
            seen_configurations.add(configuration)
            legend_handles.append(
                mlines.Line2D(
                    [], [], color=c, marker=marker, linestyle="None",
                    label=model_configuration_label(model_type, dim_str),
                )
            )

    ax.set_xlabel(xlabel if xlabel is not None else f"{field} {metric_label} (%)")
    ax.set_ylabel("Speed-up")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5)
    if title:
        ax.set_title(title)

    if legend_handles:
        ax.legend(
            handles=legend_handles,
            title="Model / latent dimensions (u, v, p)",
            loc="upper left",
            framealpha=0.92,
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_pareto_range(
    model_summaries: List[Dict[str, Any]],
    field: str,
    case_metric_key: str,
    metric_label: str,
    title: str,
    out_png: Path,
    xlabel: Optional[str] = None,
):
    """
    Plot all paired case points plus the case mean and independent min/max ranges.

    The horizontal and vertical range bars are marginal ranges; their endpoints
    need not come from the same case. The faint scatter points preserve the
    actual error/speedup pairing for every case.
    """
    parsed = []
    for ms in model_summaries:
        model_tag = ms["model_tag"]
        model_type, dim_str = parse_model_tag(model_tag)
        parsed.append((model_type, dim_str, ms))
    parsed.sort(key=lambda x: (x[0], dimension_sort_key(x[1]), x[2]["model_tag"]))

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not color_cycle:
        color_cycle = ["C0","C1","C2","C3","C4","C5","C6","C7","C8","C9"]

    types_sorted = sorted({t for t, _, _ in parsed})
    type_to_color = {t: color_cycle[i % len(color_cycle)] for i, t in enumerate(types_sorted)}
    marker_cycle = ["o", "s", "^", "D", "v", "P", "X", "<", ">", "*"]
    dimensions_sorted = sorted(
        {dim_str for _, dim_str, _ in parsed},
        key=dimension_sort_key,
    )
    dimension_to_marker = {
        dim_str: marker_cycle[i % len(marker_cycle)]
        for i, dim_str in enumerate(dimensions_sorted)
    }

    fig, ax = plt.subplots(figsize=PARETO_FIGSIZE)
    legend_handles = []
    seen_configurations = set()

    for model_type, dim_str, ms in parsed:
        case_ids = [int(cid) for cid in ms["case_ids"]]
        error_values = np.asarray(ms["case_metrics"][case_metric_key], dtype=float)
        speedup_values = np.asarray(ms["case_metrics"]["speedup"], dtype=float)
        error_percent_values = ERROR_PERCENT_SCALE * error_values

        error_stats = summarize_case_values(
            case_ids,
            error_percent_values.tolist(),
            f"{case_metric_key}_percent",
        )
        speedup_stats = summarize_case_values(case_ids, speedup_values.tolist(), "speedup")

        x = error_percent_values
        y = speedup_values
        if np.any(y <= 0.0):
            raise ValueError(f"Non-positive speedup for model_tag={ms['model_tag']}")

        c = type_to_color[model_type]
        marker = dimension_to_marker[dim_str]

        ax.scatter(
            x,
            y,
            marker=marker,
            s=24,
            color=c,
            alpha=0.28,
            linewidths=0.7,
            zorder=1,
        )

        x_mean = error_stats["mean"]
        y_mean = speedup_stats["mean"]
        xerr = np.asarray([
            [max(0.0, x_mean - error_stats["min"])],
            [max(0.0, error_stats["max"] - x_mean)],
        ])
        yerr = np.asarray([
            [max(0.0, y_mean - speedup_stats["min"])],
            [max(0.0, speedup_stats["max"] - y_mean)],
        ])
        ax.errorbar(
            [x_mean],
            [y_mean],
            xerr=xerr,
            yerr=yerr,
            fmt="none",
            ecolor=c,
            elinewidth=1.4,
            capsize=4,
            capthick=1.2,
            alpha=0.9,
            zorder=2,
        )
        ax.scatter(
            [x_mean],
            [y_mean],
            marker=marker,
            s=68,
            color=c,
            edgecolors="black",
            linewidths=0.6,
            zorder=3,
        )
        configuration = (model_type, dim_str)
        if configuration not in seen_configurations:
            seen_configurations.add(configuration)
            legend_handles.append(
                mlines.Line2D(
                    [], [], color=c, marker=marker, linestyle="None",
                    label=model_configuration_label(model_type, dim_str),
                )
            )

    ax.set_xlabel(xlabel if xlabel is not None else f"{field} {metric_label} (%)")
    ax.set_ylabel("Speed-up")
    ax.grid(True, which="both", linestyle="--", linewidth=0.5)
    if title:
        ax.set_title(title)
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            title="Model / latent dimensions (u, v, p)",
            loc="upper left",
            framealpha=0.92,
        )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def plot_time_errors(
    model_summaries: List[Dict[str, Any]],
    field: str,
    title: str,
    out_png: Path,
    metric: str = "relative_l2",
):
    """
    Plot case-wise mean error over time per model.

    If a model has multiple cases, the line is the case mean and the shaded
    region spans case-wise min/max at each time.
    """
    if metric not in {"relative_l2", "rmse"}:
        raise ValueError(f"Unknown time-series metric '{metric}'")

    parsed = []
    for ms in model_summaries:
        if "time_series" not in ms:
            raise ValueError("plot_time_errors requires model summaries with time_series")
        model_tag = ms["model_tag"]
        model_type, dim_str = parse_model_tag(model_tag)
        parsed.append((model_type, dim_str, model_tag, ms))
    parsed.sort(key=lambda x: (x[0], dimension_sort_key(x[1]), x[2]))

    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    if not color_cycle:
        color_cycle = ["C0","C1","C2","C3","C4","C5","C6","C7","C8","C9"]

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ylabel = f"{field} relative L2 error (%)" if metric == "relative_l2" else f"{field} RMSE"

    for i, (model_type, dim_str, model_tag, ms) in enumerate(parsed):
        ts = ms["time_series"]
        times = [np.asarray(t, dtype=float) for t in ts["time"]]
        if metric == "relative_l2":
            errors_raw = ts[field]
        else:
            errors_raw = ts["rmse"][field]
        errors = [np.asarray(e, dtype=float) for e in errors_raw]

        if not times:
            continue
        if len(times) != len(errors) or len(times) != len(ts["case_ids"]):
            raise ValueError(
                f"time/error/case count mismatch for model_tag={model_tag}: "
                f"times={len(times)}, errors={len(errors)}, case_ids={len(ts['case_ids'])}"
            )

        ref_time = times[0]
        for case_index, (time, error) in enumerate(zip(times, errors)):
            if not np.all(np.isfinite(time)) or not np.all(np.isfinite(error)):
                cid = ts["case_ids"][case_index]
                raise ValueError(
                    f"non-finite time/error values for model_tag={model_tag}, case_id={cid}"
                )
            if time.shape != ref_time.shape or not np.allclose(time, ref_time):
                cid = ts["case_ids"][case_index]
                raise ValueError(
                    f"time vector mismatch across cases for model_tag={model_tag}, "
                    f"case_id={cid}; cannot aggregate time-series errors"
                )
            if error.shape != ref_time.shape:
                cid = ts["case_ids"][case_index]
                raise ValueError(
                    f"{field} error length mismatch for model_tag={model_tag}, "
                    f"case_id={cid}: len(time)={len(ref_time)}, len(error)={len(error)}"
                )

        values = np.vstack(errors)
        if metric == "relative_l2":
            values = ERROR_PERCENT_SCALE * values
        mean_values = values.mean(axis=0)
        color = color_cycle[i % len(color_cycle)]
        label = f"{model_type} {dim_str}"

        ax.plot(ref_time, mean_values, color=color, linewidth=1.8, label=label)
        if values.shape[0] > 1:
            ax.fill_between(
                ref_time,
                values.min(axis=0),
                values.max(axis=0),
                color=color,
                alpha=0.15,
                linewidth=0,
            )

    ax.set_xlabel("t")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="best")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root_nsub_xXnsub_y", type=str, required=True,
                    help="e.g. bench/bench_results/03x03 or bench/bench_results/15x15")
    ap.add_argument("--check_angles", action=argparse.BooleanOptionalAction, default=True,
                    help="assert angles_deg match between FOM and ROM for each case (default: enabled)")
    ap.add_argument("--out_dir", type=str, default="",
                    help="save json + plots here (default: <root>/eval)")
    ap.add_argument("--only_tags", type=str, default="",
                    help="comma-separated model tags to evaluate; default: auto-discover ddrom/*")
    ap.add_argument("--plot_fields", type=str, default="all",
                    help="comma-separated fields to plot: all,u,v,p (default: all)")
    ap.add_argument("--include_worst", action="store_true",
                    help="if set, also create a worst-only Pareto plot")
    ap.add_argument("--plot_time_errors", action="store_true",
                    help="if set, also plot relative L2 error and RMSE over time for each requested plot field")
    args = ap.parse_args()

    root = Path(args.root_nsub_xXnsub_y)
    if not root.exists():
        raise FileNotFoundError(root)

    out_dir = Path(args.out_dir) if args.out_dir else (root / "eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.only_tags.strip():
        tags = [t.strip() for t in args.only_tags.split(",") if t.strip()]
    else:
        tags = discover_model_tags(root)

    if not tags:
        raise RuntimeError(f"No model tags found under: {root / 'ddrom'}")

    model_summaries = []
    for tag in tags:
        ms = evaluate_model(
            root,
            tag,
            check_angles=args.check_angles,
            keep_time_series=args.plot_time_errors,
        )
        model_summaries.append(ms)

    case_id_sets = {tuple(ms["case_ids"]) for ms in model_summaries}
    if len(case_id_sets) != 1:
        raise RuntimeError(f"Inconsistent case IDs across models: {sorted(case_id_sets)}")
    common_case_ids = next(iter(case_id_sets))
    n_cases = len(common_case_ids)

    for ms in model_summaries:
        with open(out_dir / f"metrics_{ms['model_tag']}.json", "w") as f:
            json.dump(ms, f, indent=2)
    with open(out_dir / "metrics_all_models.json", "w") as f:
        json.dump(model_summaries, f, indent=2)

    # plots
    fields = [x.strip() for x in args.plot_fields.split(",") if x.strip()]
    valid = {"all", "u", "v", "p"}
    for fld in fields:
        if fld not in valid:
            raise ValueError(f"Unknown field '{fld}'. Use one of {sorted(valid)}")

    for fld in fields:
        # 1) typical-only always
        plot_pareto(
            model_summaries,
            fld,
            title="",
            out_png=out_dir / f"pareto_{fld}_typical.png",
            include_worst=False,
        )
        plot_pareto_range(
            model_summaries,
            fld,
            case_metric_key=f"{fld}_err_mean",
            metric_label="relative L2 error",
            title=f"Pareto ({fld}) - {root.name} [{n_cases}-case range]",
            out_png=out_dir / f"pareto_{fld}_range.png",
            xlabel="All relative L2 error (%)" if fld == "all" else f"{fld} relative L2 error (%)",
        )

        # 2) worst-only (only if requested)
        if args.include_worst:
            plot_pareto(
                model_summaries,
                fld,
                title="",
                out_png=out_dir / f"pareto_{fld}_worst.png",
                include_worst=True,
            )

        plot_scalar_pareto(
            model_summaries,
            fld,
            metric_key=f"{fld}_st_rel_l2",
            metric_label="spatio-temporal relative L2",
            title="" if fld == "all" else f"Pareto ({fld}) - {root.name} [st_rel_l2]",
            out_png=out_dir / f"pareto_{fld}_st_rel_l2.png",
            xlabel=r"$E_{\mathrm{all}}^{L_2}$ (%)" if fld == "all" else None,
        )
        plot_pareto_range(
            model_summaries,
            fld,
            case_metric_key=f"{fld}_err_st_rel_l2",
            metric_label="spatio-temporal relative L2",
            title="" if fld == "all" else f"Pareto ({fld}) - {root.name} [st_rel_l2 range]",
            out_png=out_dir / f"pareto_{fld}_st_rel_l2_range.png",
            xlabel=r"$E_{\mathrm{all}}^{L_2}$ (%)" if fld == "all" else None,
        )
        plot_scalar_pareto(
            model_summaries,
            fld,
            metric_key=f"{fld}_max_gne",
            metric_label="max global-normalized error",
            title="" if fld == "all" else f"Pareto ({fld}) - {root.name} [max_gne]",
            out_png=out_dir / f"pareto_{fld}_max_gne.png",
            xlabel=r"$E_{\mathrm{all}}^{\mathrm{Gmax}}$ (%)" if fld == "all" else None,
        )
        plot_pareto_range(
            model_summaries,
            fld,
            case_metric_key=f"{fld}_err_max_gne",
            metric_label="max global-normalized error",
            title="" if fld == "all" else f"Pareto ({fld}) - {root.name} [max_gne range]",
            out_png=out_dir / f"pareto_{fld}_max_gne_range.png",
            xlabel=r"$E_{\mathrm{all}}^{\mathrm{Gmax}}$ (%)" if fld == "all" else None,
        )

        if args.plot_time_errors:
            plot_time_errors(
                model_summaries,
                fld,
                title=f"Relative error over time ({fld}) - {root.name}",
                out_png=out_dir / f"time_error_{fld}.png",
                metric="relative_l2",
            )
            plot_time_errors(
                model_summaries,
                fld,
                title=f"RMSE over time ({fld}) - {root.name}",
                out_png=out_dir / f"time_rmse_{fld}.png",
                metric="rmse",
            )

    print(f"[OK] Wrote: {out_dir}")
    print(" - metrics_all_models.json")
    for fld in fields:
        print(f" - pareto_{fld}_typical.png")
        print(f" - pareto_{fld}_range.png")
        if args.include_worst:
            print(f" - pareto_{fld}_worst.png")
        print(f" - pareto_{fld}_st_rel_l2.png")
        print(f" - pareto_{fld}_st_rel_l2_range.png")
        print(f" - pareto_{fld}_max_gne.png")
        print(f" - pareto_{fld}_max_gne_range.png")
        if args.plot_time_errors:
            print(f" - time_error_{fld}.png")
            print(f" - time_rmse_{fld}.png")


if __name__ == "__main__":
    main()

'''
cd ddrom-ns
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results/03x03 --plot_fields all,u,v,p --include_worst --plot_time_errors
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_rel_r_tol/03x03 --plot_fields all,u,v,p --include_worst --plot_time_errors
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results/06x06  --check_angles --plot_fields all,u,v,p --include_worst
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results/15x15 --plot_fields all,u,v,p --include_worst --plot_time_errors
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_rel_r_tol/15x15 --plot_fields all,u,v,p --include_worst --plot_time_errors

python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_sparsity_jitter/03x03  --check_angles --plot_fields all,u,v,p --include_worst
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_sparsity_jitter/06x06  --check_angles --plot_fields all,u,v,p --include_worst
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_sparsity_jitter/15x15  --check_angles --plot_fields all,u,v,p --include_worst

python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_forces/03x03 --plot_fields all,u,v,p --include_worst
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_forces/15x15 --plot_fields all,u,v,p --include_worst

python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_mu/03x03 --plot_fields all,u,v,p --include_worst

python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_mu_test-1-a/03x03 --plot_fields all,u,v,p --include_worst
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_mu_test-1-b/03x03 --plot_fields all,u,v,p --include_worst
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_mu_test-2-a/03x03 --plot_fields all,u,v,p --include_worst
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_mu_test-2-b/03x03 --plot_fields all,u,v,p --include_worst

python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_ang_sp/03x03 --plot_fields all,u,v,p --include_worst
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_ang_sp_rel_r_tol/03x03 --plot_fields all,u,v,p --include_worst --plot_time_errors
python bench/pareto_eval.py --root_nsub_xXnsub_y bench/bench_results_ang_sp_rel_r_tol/15x15 --plot_fields all,u,v,p --include_worst --plot_time_errors
'''
