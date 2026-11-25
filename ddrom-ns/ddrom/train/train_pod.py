#!/usr/bin/env python3
# ddrom/train/train_pod.py
"""
Train POD (per-field) from FOM snapshots stored under:
  results_root/{train,test}/case_XXXXXX/snapshots.npz

snapshots.npz must contain keys (as in your generator):
  velocity: (T, nx, ny, 2)
  pressure: (T, nx, ny)
  saved_steps: (T,) optional for POD
  nx, ny, nsub_x, nsub_y, ... (meta)

This script:
  1) trains POD bases for selected fields using TRAIN split
  2) evaluates reconstruction error on TEST split (reconstruction error unified)
  3) saves POD models under:
     ddrom/models/nsub_XXxYY/pod/pod_{field}_r{r}.pkl
"""

import os
import re
import json
import argparse
import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import itertools

# -----------------------------
# Small utilities
# -----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def read_npz(path: str) -> np.lib.npyio.NpzFile:
    return np.load(path, allow_pickle=False)

def save_pickle(path: str, obj: dict) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def write_json(path: str, obj: dict) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def parse_case_id(case_dir: str) -> Optional[int]:
    m = re.search(r"case_(\d{6})$", case_dir)
    if not m:
        return None
    return int(m.group(1))

def find_duplicates(values: List[int]) -> List[int]:
    seen = set()
    dup = []
    for value in values:
        if value in seen and value not in dup:
            dup.append(value)
        seen.add(value)
    return dup

def list_case_dirs(
    results_root: str,
    split: str,
    case_start: Optional[int],
    case_end: Optional[int],
    case_ids: Optional[List[int]] = None,
) -> List[str]:
    """
    Lists existing case directories and filters by [case_start, case_end).
    If case_ids is provided, returns those case directories in the requested order.
    If no selector is provided, uses all found cases.
    """
    if case_ids is not None and (case_start is not None or case_end is not None):
        raise ValueError("case_ids cannot be used with case_start or case_end")

    split_dir = os.path.join(results_root, split)
    if not os.path.isdir(split_dir):
        if case_ids is not None:
            raise RuntimeError(f"Split directory not found for requested case ids: {split_dir}")
        return []

    all_dirs = []
    for name in os.listdir(split_dir):
        if name.startswith("case_") and os.path.isdir(os.path.join(split_dir, name)):
            all_dirs.append(os.path.join(split_dir, name))

    # sort by case_id
    all_dirs.sort(key=lambda d: parse_case_id(d) if parse_case_id(d) is not None else 10**18)

    if case_ids is not None:
        dup = find_duplicates(case_ids)
        if dup:
            raise ValueError(f"Duplicate case ids for split '{split}': {dup}")
        case_map = {}
        for d in all_dirs:
            cid = parse_case_id(d)
            if cid is not None:
                case_map[cid] = d
        missing = [cid for cid in case_ids if cid not in case_map]
        if missing:
            raise RuntimeError(f"Requested case ids not found in split '{split}': {missing}")
        return [case_map[cid] for cid in case_ids]

    if case_start is None and case_end is None:
        return all_dirs

    out = []
    for d in all_dirs:
        cid = parse_case_id(d)
        if cid is None:
            continue
        if case_start is not None and cid < case_start:
            continue
        if case_end is not None and cid >= case_end:
            continue
        out.append(d)
    return out

def validate_case_selector(
    name: str,
    case_start: Optional[int],
    case_end: Optional[int],
    case_ids: Optional[List[int]],
) -> None:
    if case_ids is not None and (case_start is not None or case_end is not None):
        raise ValueError(f"--{name}_case_ids cannot be used with --{name}_case_start or --{name}_case_end")

def format_case_selector(
    case_start: Optional[int],
    case_end: Optional[int],
    case_ids: Optional[List[int]],
) -> str:
    if case_ids is not None:
        return f"ids {case_ids}"
    return f"range {case_start}..{case_end}"


# -----------------------------
# Partitioning: uniform block rows per subdomain
# -----------------------------
@dataclass(frozen=True)
class GridConfig:
    nx: int
    ny: int
    nsub_x: int
    nsub_y: int

def build_rows_by_sid(cfg: GridConfig) -> List[np.ndarray]:
    """
    Uniform partition of (nx, ny) grid into (nsub_x, nsub_y) non-overlapping rectangles.

    sid ordering:
      sid = bx*nsub_y + by, with bx in [0..nsub_x-1], by in [0..nsub_y-1]
    """
    nx, ny = cfg.nx, cfg.ny
    bx_edges = np.linspace(0, nx, cfg.nsub_x + 1, dtype=int)
    by_edges = np.linspace(0, ny, cfg.nsub_y + 1, dtype=int)

    rows: List[np.ndarray] = []
    for bx in range(cfg.nsub_x):
        for by in range(cfg.nsub_y):
            i0, i1 = bx_edges[bx], bx_edges[bx + 1]
            j0, j1 = by_edges[by], by_edges[by + 1]
            ii, jj = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), indexing="ij")
            idx = (ii * ny + jj).ravel(order="C").astype(np.int64)
            rows.append(idx)
    return rows

def load_case_arrays(case_dir: str) -> Tuple[GridConfig, np.ndarray, np.ndarray]:
    """
    Returns:
      cfg
      vel: (T, nx, ny, 2) float
      pres: (T, nx, ny) float
    """
    npz_path = os.path.join(case_dir, "snapshots.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Missing snapshots.npz in {case_dir}")

    npz = read_npz(npz_path)

    # required arrays
    vel = np.asarray(npz["velocity"])
    pres = np.asarray(npz["pressure"])

    # required meta
    nx = int(npz["nx"])
    ny = int(npz["ny"])
    nsub_x = int(npz["nsub_x"])
    nsub_y = int(npz["nsub_y"])
    cfg = GridConfig(nx=nx, ny=ny, nsub_x=nsub_x, nsub_y=nsub_y)

    # basic sanity
    if vel.ndim != 4 or vel.shape[-1] != 2:
        raise ValueError(f"velocity must be (T,nx,ny,2); got {vel.shape}")
    if pres.ndim != 3:
        raise ValueError(f"pressure must be (T,nx,ny); got {pres.shape}")
    if vel.shape[1] != nx or vel.shape[2] != ny:
        raise ValueError(f"velocity shape {vel.shape} inconsistent with nx,ny=({nx},{ny})")
    if pres.shape[1] != nx or pres.shape[2] != ny:
        raise ValueError(f"pressure shape {pres.shape} inconsistent with nx,ny=({nx},{ny})")

    return cfg, vel, pres


def case_samples_by_field(case_dir: str, field: str, rows_by_sid: List[np.ndarray]) -> Tuple[GridConfig, np.ndarray]:
    """
    Build samples for a single case and a single field.

    Returns:
      cfg
      X: (Nr, M) where M = T * nsub (each (sid, t) is a sample)
    """
    cfg, vel, pres = load_case_arrays(case_dir)
    T = vel.shape[0]
    N = cfg.nx * cfg.ny

    # flatten to (T, N)
    if field == "u":
        arr = vel[..., 0].reshape(T, N)
    elif field == "v":
        arr = vel[..., 1].reshape(T, N)
    elif field == "p":
        arr = pres.reshape(T, N)
    elif field == "uv":
        arr1 = vel[..., 0].reshape(T, N)
        arr2 = vel[..., 1].reshape(T, N)
        arr = np.concatenate([arr1, arr2], axis=0) # (2T, N)
    else:
        raise ValueError(f"Unknown field={field}")

    # uniform Nr assumption across sids
    Nr = rows_by_sid[0].size
    blocks: List[np.ndarray] = []
    for rows in rows_by_sid:
        if rows.size != Nr:
            raise ValueError("Non-uniform partition detected; expected uniform blocks.")
        # (T, Nr) -> transpose to (Nr, T)
        blocks.append(arr[:, rows].T)

    X = np.concatenate(blocks, axis=1).astype(np.float64, copy=False)  # (Nr, T*nsub)
    return cfg, X


# -----------------------------
# POD training: covariance accumulation
# -----------------------------
def train_pod_cov(case_dirs: List[str], field: str) -> Tuple[GridConfig, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Train POD basis using covariance accumulation (memory safe).
    Returns:
      cfg, mu (Nr,), Phi_full (Nr,Nr), evals (Nr,), n_samples
    """
    if not case_dirs:
        raise RuntimeError("No case directories provided.")

    # Determine cfg from first case and build rows
    cfg0, _, _ = load_case_arrays(case_dirs[0])
    rows_by_sid = build_rows_by_sid(cfg0)
    Nr = rows_by_sid[0].size

    sum_x = np.zeros((Nr,), dtype=np.float64)
    sum_xxt = np.zeros((Nr, Nr), dtype=np.float64)
    n_samples = 0

    for cdir in case_dirs:
        cfg, X = case_samples_by_field(cdir, field, rows_by_sid)
        if cfg != cfg0:
            raise ValueError(f"GridConfig mismatch across cases. First={cfg0}, this={cfg} in {cdir}")

        # accumulate
        sum_x += X.sum(axis=1, dtype=np.float64)
        sum_xxt += (X @ X.T).astype(np.float64, copy=False)
        n_samples += X.shape[1]

    if n_samples <= 0:
        raise RuntimeError("No samples accumulated.")

    mu = (sum_x / n_samples).astype(np.float64)

    # C = E[xx^T] - mu mu^T
    ExxT = sum_xxt / n_samples
    C = ExxT - np.outer(mu.astype(np.float64), mu.astype(np.float64))

    # symmetrize for numerical stability
    C = 0.5 * (C + C.T)

    # eigendecomp (ascending -> sort descending)
    evals, evecs = np.linalg.eigh(C)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx].astype(np.float64)
    Phi_full = evecs[:, idx].astype(np.float64)

    return cfg0, mu, Phi_full, evals, n_samples


def choose_rank(evals: np.ndarray, energy_tol: float, r_fixed: Optional[int]) -> int:
    if r_fixed is not None:
        return max(1, int(r_fixed))

    s = np.maximum(evals, 0.0)
    tot = float(s.sum())
    if tot <= 0.0:
        return 1
    frac = np.cumsum(s) / tot
    r = int(np.searchsorted(frac, energy_tol) + 1)
    return max(1, r)


def pod_reconstruction_error(Phi: np.ndarray, mu: np.ndarray, X: np.ndarray) -> float:
    """
    Reconstruction error: mean over samples of ||x_hat - x|| / ||x||
    """
    Xc = X - mu[:, None]
    Y = Phi.T @ Xc            # (r,M)
    Xhat = mu[:, None] + Phi @ Y
    num = np.linalg.norm(Xhat - X, axis=0)
    den = np.linalg.norm(X, axis=0) + 1e-12
    rel = num / den
    return float(rel.mean())

def plot_cumsum_uvp(
    out_path: str,
    evals_by_field: Dict[str, np.ndarray],
    *,
    max_k: int = 300,
    energy_tol: Optional[float] = None,
    title: str = "POD cumulative energy",
) -> None:
    """
    One figure with cumulative energy curves for multiple fields (u/v/p).

    cumulative energy = cumsum(max(evals,0)) / sum(max(evals,0))
    """
    plt.figure()

    for field, evals in evals_by_field.items():
        s = np.maximum(evals.astype(np.float64), 0.0)
        tot = float(s.sum())
        if tot <= 0.0:
            continue

        k = min(int(max_k), int(s.size))
        frac = np.cumsum(s[:k]) / tot
        x = np.arange(1, k + 1)
        plt.plot(x, frac, label=field)

    if energy_tol is not None:
        plt.axhline(
            energy_tol,
            color="k",
            linestyle="--",
            linewidth=1.5,
            label=f"energy_tol = {energy_tol:.6f}",
        )

    plt.yscale("log")
    plt.xlabel("rank r")
    plt.ylabel("cumulative energy")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    ensure_dir(os.path.dirname(out_path))
    plt.savefig(out_path, dpi=200)
    plt.close()

def _fmt_float_tag(x: float, nd: int = 4) -> str:
    s = f"{float(x):.{nd}f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")

def _fmt_int_list_tag(vals) -> str:
    # vals: list[int]
    return "-".join([f"{int(v)}" for v in vals])

def make_eval_tag(args) -> str:
    fields_tag = "-".join(args.fields)

    if args.train_case_ids is not None:
        train_case_tag = f"train ids{len(args.train_case_ids)}"
    else:
        train_cs = "all" if args.train_case_start is None else f"{args.train_case_start:06d}"
        train_ce = "all" if args.train_case_end is None else f"{args.train_case_end-1:06d}"  # end is exclusive
        train_case_tag = f"train cases{train_cs}-{train_ce}"

    if args.test_case_ids is not None:
        test_case_tag = f"test ids{len(args.test_case_ids)}"
    else:
        test_cs = "all" if args.test_case_start is None else f"{args.test_case_start:06d}"
        test_ce = "all" if args.test_case_end is None else f"{args.test_case_end-1:06d}"  # end is exclusive
        test_case_tag = f"test cases{test_cs}-{test_ce}"

    if args.r_fixed_by_field:
        # example: ["u=16,24", "v=16,24", "p=8,12"]
        # keep it readable and deterministic order u/v/p
        rmap = parse_r_fixed_by_field(args.r_fixed_by_field)  # Dict[str, List[int]]
        parts = []
        for f in ["u", "v", "p"]:
            if f in rmap:
                parts.append(f"{f}{_fmt_int_list_tag(rmap[f])}")
        rank_tag = "rfbf_" + "_".join(parts)

    elif args.r_fixed is not None:
        # args.r_fixed is list[int]
        rank_tag = "rfix" + _fmt_int_list_tag(args.r_fixed)

    else:
        # args.energy_tol is list[float]
        et_list = [_fmt_float_tag(et, nd=4) for et in args.energy_tol]
        rank_tag = "etol" + "-".join(et_list)

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{train_case_tag}__{test_case_tag}__{fields_tag}__{rank_tag}__ts{ts}"

def parse_r_fixed_by_field(items: Optional[List[str]]) -> Dict[str, int]:
    """
    items example:
      ["u=20", "v=20", "p=12"] -> {"u":[20], "v":[20], "p":[12]}
      ["u=20,30", "v=20,30", "p=12,16"] -> {"u":[20,30], "v":[20,30], "p":[12,16]}
    """
    out: Dict[str, int] = {}
    if not items:
        return out
    for s in items:
        s = s.strip()
        if not s:
            continue
        if "=" not in s:
            raise ValueError(f"--r_fixed_by_field expects tokens like u=20. Got {s}")
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k not in ("u", "v", "p", "uv"):
            raise ValueError(f"Unknown field in --r_fixed_by_field: {k}")
        vals = [int(x) for x in v.split(",") if x.strip() != ""]
        if not vals:
            raise ValueError(f"Empty list in --r_fixed_by_field token: {s}")
        out[k] = vals
    return out

# -----------------------------
# Main CLI
# -----------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Train POD from results_*/{train,test}/case_*/snapshots.npz")
    ap.add_argument("--results_root", required=True, help="e.g., results_3x3")
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--test_split", default="test")
    ap.add_argument("--train_case_start", type=int, default=None, help="optional: inclusive train case id start")
    ap.add_argument("--train_case_end", type=int, default=None, help="optional: exclusive train case id end")
    ap.add_argument("--train_case_ids", nargs="+", type=int, default=None, help="optional: explicit train case ids")
    ap.add_argument("--test_case_start", type=int, default=None, help="optional: inclusive test case id start")
    ap.add_argument("--test_case_end", type=int, default=None, help="optional: exclusive test case id end")
    ap.add_argument("--test_case_ids", nargs="+", type=int, default=None, help="optional: explicit test case ids")
    ap.add_argument("--fields", nargs="+", default=["u", "v", "p", "uv"], choices=["u", "v", "p", "uv"])
    ap.add_argument("--energy_tol", type=float, nargs="+", default=[0.9999], help="one or more energy capture fractions if r_fixed not set")
    ap.add_argument("--r_fixed", type=int, nargs="+", default=None, help="one or more fixed POD ranks (overrides energy_tol)")
    ap.add_argument("--r_fixed_by_field", nargs="*", default=None, help="per-field fixed ranks; can be lists. e.g. u=24,32 v=24,32 p=12,16, uv=10,16")
    ap.add_argument("--model_root", default="ddrom/models", help="root directory to save models")
    ap.add_argument("--tag", default="pod", help="subfolder name under model_root/nsub_XXxYY/")
    ap.add_argument("--save_eval", action="store_true", help="also write eval JSON summary next to models")
    ap.add_argument("--plot_cumsum", action="store_true", help="save eigenvalue spectrum cumsum plots")
    ap.add_argument("--plot_max_k", type=int, default=300, help="plot up to this point")
    args = ap.parse_args()

    r_by_field_list = parse_r_fixed_by_field(args.r_fixed_by_field)

    try:
        validate_case_selector("train", args.train_case_start, args.train_case_end, args.train_case_ids)
        validate_case_selector("test", args.test_case_start, args.test_case_end, args.test_case_ids)
        train_cases = list_case_dirs(
            args.results_root,
            args.train_split,
            args.train_case_start,
            args.train_case_end,
            args.train_case_ids,
        )
        test_cases = list_case_dirs(
            args.results_root,
            args.test_split,
            args.test_case_start,
            args.test_case_end,
            args.test_case_ids,
        )
    except ValueError as exc:
        ap.error(str(exc))
    except RuntimeError as exc:
        ap.error(str(exc))

    if not train_cases:
        raise RuntimeError("No TRAIN cases found. Check --results_root/--train_split/--case selector.")

    # Determine nsub tag from first train case (npz meta)
    cfg0, _, _ = load_case_arrays(train_cases[0])
    nsub_tag = f"nsub_{cfg0.nsub_x:02d}x{cfg0.nsub_y:02d}"
    out_dir = os.path.join(args.model_root, nsub_tag, args.tag)
    ensure_dir(out_dir)

    # Precompute rows once for eval, using cfg0
    rows_by_sid = build_rows_by_sid(cfg0)

    train_selector = format_case_selector(args.train_case_start, args.train_case_end, args.train_case_ids)
    test_selector = format_case_selector(args.test_case_start, args.test_case_end, args.test_case_ids)
    print("======================================")
    print("[POD] Config")
    print(f"  results_root     : {args.results_root}")
    print(f"  train cases      : {len(train_cases)} ({train_selector})")
    print(f"  test cases       : {len(test_cases)} ({test_selector})")
    print(f"  fields           : {args.fields}")
    print(f"  out_dir          : {out_dir}")
    print("======================================")

    train_cache: Dict[str, dict] = {}
    evals_cache: Dict[str, np.ndarray] = {}

    for field in args.fields:
        print(f"\n[POD] Training field={field} from {len(train_cases)} cases...")
        cfg, mu, Phi_full, evals, n_samples = train_pod_cov(train_cases, field=field)
        if cfg != cfg0:
            raise RuntimeError("Unexpected config mismatch during training.")

        train_cache[field] = {
            "mu": mu,
            "Phi_full": Phi_full,
            "evals": evals,
            "n_samples": int(n_samples),
        }
        evals_cache[field] = evals

    specs = []
    if r_by_field_list:
        # cartesian over fields (must provide all requested fields)
        for f in args.fields:
            if f not in r_by_field_list:
                raise ValueError(f"Missing {f} in --r_fixed_by_field")
        lists = [r_by_field_list[f] for f in args.fields]
        # for combo in itertools.product(*lists):
        for combo in zip(*lists):
            specs.append(("by_field", dict(zip(args.fields, combo))))
    elif args.r_fixed is not None:
        for r in args.r_fixed:
            specs.append(("r_fixed", int(r)))
    else:
        for et in args.energy_tol:
            specs.append(("energy_tol", float(et)))

    print(f"\n[POD] Sweep specs = {len(specs)}")

    eval_summary = {
        "results_root": args.results_root,
        "train_split": args.train_split,
        "test_split": args.test_split,
        "train_case_start": args.train_case_start,
        "train_case_end": args.train_case_end,
        "train_case_ids": args.train_case_ids,
        "test_case_start": args.test_case_start,
        "test_case_end": args.test_case_end,
        "test_case_ids": args.test_case_ids,
        "nsub_x": cfg0.nsub_x,
        "nsub_y": cfg0.nsub_y,
        "nx": cfg0.nx,
        "ny": cfg0.ny,
        "fields": args.fields,
        "specs": [],
    }

    for mode, val in specs:
        spec_rec = {"mode": mode, "val": val, "per_field": {}}

        for field in args.fields:
            mu = train_cache[field]["mu"]
            Phi_full = train_cache[field]["Phi_full"]
            evals = train_cache[field]["evals"]
            n_samples = train_cache[field]["n_samples"]

            if mode == "by_field":
                r = int(val[field])
                energy_tol_used = None
                r_fixed_used = r
            elif mode == "r_fixed":
                r = int(val)
                energy_tol_used = None
                r_fixed_used = r
            else:  # energy_tol
                energy_tol_used = float(val)
                r = choose_rank(evals, energy_tol_used, None)
                r_fixed_used = None

            Phi = Phi_full[:, :r].copy()
            out_path = os.path.join(out_dir, f"pod_{field}_r{r}.pkl")

            model = {
                "model": "pod",
                "field": field,
                "mu": mu,
                "Phi": Phi,
                "r": int(r),
                "energy_tol": None if energy_tol_used is None else float(energy_tol_used),
                "r_fixed": None if r_fixed_used is None else int(r_fixed_used),
                "evals_r": evals[:r],
                "n_samples": int(n_samples),
                "grid": {"nx": cfg0.nx, "ny": cfg0.ny, "nsub_x": cfg0.nsub_x, "nsub_y": cfg0.nsub_y},
            }
            save_pickle(out_path, model)
            print(f"[POD] Saved -> {out_path}")

            # Eval on train/test cases (mean over cases)
            if field == 'uv':
                for sep_field in ['u','v']:
                    train_errs = []
                    for cdir in train_cases:
                        cfg_t, X = case_samples_by_field(cdir, sep_field, rows_by_sid)
                        if cfg_t != cfg0:
                            raise ValueError(f"TRAIN config mismatch vs TRAIN. train={cfg0}, train_case={cfg_t} in {cdir}")
                        train_errs.append(pod_reconstruction_error(Phi, mu, X))
                    train_mean = float(np.mean(train_errs)) if train_errs else None
                    print(f"[POD] TRAIN reconstruction error (mean over cases) (field={sep_field}, r={r}): {train_mean:.4e}")

                    test_mean = None
                    if test_cases:
                        errs = []
                        for cdir in test_cases:
                            cfg_t, X = case_samples_by_field(cdir, sep_field, rows_by_sid)
                            if cfg_t != cfg0:
                                raise ValueError(f"TEST config mismatch vs TRAIN. train={cfg0}, test={cfg_t} in {cdir}")
                            errs.append(pod_reconstruction_error(Phi, mu, X))
                        test_mean = float(np.mean(errs)) if errs else None
                        print(f"[POD] TEST reconstruction error (mean over cases) (field={sep_field}, r={r}): {test_mean:.4e}")

                    spec_rec["per_field"][sep_field] = {
                        "r": int(r),
                        "n_samples_train": int(n_samples),
                        "train_recon_err_mean": train_mean,
                        "test_recon_err_mean": test_mean,
                        "model_path": out_path,
                    }
            else:
                train_errs = []
                for cdir in train_cases:
                    cfg_t, X = case_samples_by_field(cdir, field, rows_by_sid)
                    if cfg_t != cfg0:
                        raise ValueError(f"TRAIN config mismatch vs TRAIN. train={cfg0}, train_case={cfg_t} in {cdir}")
                    train_errs.append(pod_reconstruction_error(Phi, mu, X))
                train_mean = float(np.mean(train_errs)) if train_errs else None
                print(f"[POD] TRAIN reconstruction error (mean over cases) (field={field}, r={r}): {train_mean:.4e}")

                test_mean = None
                if test_cases:
                    errs = []
                    for cdir in test_cases:
                        cfg_t, X = case_samples_by_field(cdir, field, rows_by_sid)
                        if cfg_t != cfg0:
                            raise ValueError(f"TEST config mismatch vs TRAIN. train={cfg0}, test={cfg_t} in {cdir}")
                        errs.append(pod_reconstruction_error(Phi, mu, X))
                    test_mean = float(np.mean(errs)) if errs else None
                    print(f"[POD] TEST reconstruction error (mean over cases) (field={field}, r={r}): {test_mean:.4e}")

                spec_rec["per_field"][field] = {
                    "r": int(r),
                    "n_samples_train": int(n_samples),
                    "train_recon_err_mean": train_mean,
                    "test_recon_err_mean": test_mean,
                    "model_path": out_path,
                }

        eval_summary["specs"].append(spec_rec)

    if args.plot_cumsum:
        fields_tag = "-".join(args.fields)
        fig_path = os.path.join(out_dir, f"cumsum_{fields_tag}.png")
        plot_cumsum_uvp(
            fig_path,
            evals_cache,
            max_k=int(args.plot_max_k),
            title=(
                f"POD cumulative energy | "
                f"{cfg0.nsub_x}x{cfg0.nsub_y} | "
                f"nx={cfg0.nx}, ny={cfg0.ny}"
            ),
        )
        print("\n")
        print(f"[POD] Saved cumsum plot -> {fig_path}")

    if args.save_eval:
        # 1) latest (overwrite)
        latest_path = os.path.join(out_dir, "eval_pod_latest.json")
        write_json(latest_path, eval_summary)
        print(f"\n[POD] Wrote eval summary (latest) -> {latest_path}")

        # 2) unique (never overwrite)
        tag = make_eval_tag(args)
        unique_path = os.path.join(out_dir, f"eval_pod__{tag}.json")
        write_json(unique_path, eval_summary)
        print(f"[POD] Wrote eval summary (unique) -> {unique_path}")


    print("\n[POD] Done.")


if __name__ == "__main__":
    main()

'''
python ddrom/train/train_pod.py \
    --model_root ddrom/models_mu \
    --results_root results_3x3_mu \
    --tag pod \
    --fields u v p --energy_tol 0.99 0.999 \
    --save_eval --plot_cumsum --plot_max_k 100

python ddrom/train/train_pod.py \
    --model_root ddrom/models_mu_test-mag \
    --results_root results_3x3_mu_test-mag \
    --tag pod_tr8_10 \
    --train_case_start 8 --train_case_end 10 \
    --test_case_ids 0 \
    --fields u v p --r_fixed_by_field u=25 v=25 p=25 \
    --save_eval --plot_cumsum --plot_max_k 70 

python ddrom/train/train_pod.py \
    --model_root ddrom/models_mu_test-mag \
    --results_root results_3x3_mu_test-mag \
    --tag pod_tr6_8 \
    --train_case_start 6 --train_case_end 8 \
    --test_case_ids 0 \
    --fields u v p --r_fixed_by_field u=25 v=25 p=25 \
    --save_eval --plot_cumsum --plot_max_k 70

python ddrom/train/train_pod.py \
    --model_root ddrom/models_mu_test-mag \
    --results_root results_3x3_mu_test-mag \
    --tag pod_tr4_6 \
    --train_case_start 4 --train_case_end 6 \
    --test_case_ids 0 \
    --fields u v p --r_fixed_by_field u=25 v=25 p=25 \
    --save_eval --plot_cumsum --plot_max_k 70

python ddrom/train/train_pod.py \
    --model_root ddrom/models_mu_test-mag \
    --results_root results_3x3_mu_test-mag \
    --tag pod_tr2_4 \
    --train_case_start 2 --train_case_end 4 \
    --test_case_ids 0 \
    --fields u v p --r_fixed_by_field u=25 v=25 p=25 \
    --save_eval --plot_cumsum --plot_max_k 70

python ddrom/train/train_pod.py \
    --model_root ddrom/models_mu_test-mag \
    --results_root results_3x3_mu_test-mag \
    --tag pod_tr0_2 \
    --train_case_start 0 --train_case_end 2 \
    --test_case_ids 0 \
    --fields u v p --r_fixed_by_field u=25 v=25 p=25 \
    --save_eval --plot_cumsum --plot_max_k 70

python ddrom/train/train_pod.py \
    --model_root ddrom/models_mu_test-mag \
    --results_root results_3x3_mu_test-mag \
    --tag pod_trids0_1_4_5_8_9_teids0_2_3_6_7 \
    --train_case_ids 0 1 4 5 8 9 \
    --test_case_ids 0 2 3 6 7 \
    --fields u v p --r_fixed_by_field u=25 v=25 p=25 \
    --save_eval --plot_cumsum --plot_max_k 70

python ddrom/train/train_pod.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag pod \
    --fields u v p --energy_tol 0.99 0.995 0.999 0.9995 0.9999 \
    --save_eval --plot_cumsum --plot_max_k 100

python ddrom/train/train_pod.py \
    --model_root ddrom/models_ang \
    --results_root results_03x03_ang \
    --tag pod \
    --fields u v p --energy_tol 0.99 0.995 0.999 0.9995 0.9999 \
    --save_eval --plot_cumsum --plot_max_k 100

python ddrom/train/train_pod.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag pod \
    --fields u  --r_fixed 60 65 70 75 80 85 90 \
    --save_eval --plot_cumsum --plot_max_k 100

python ddrom/train/train_pod.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag pod \
    --fields v  --r_fixed 55 60 65 70 75 80 85 90 \
    --save_eval --plot_cumsum --plot_max_k 100

python ddrom/train/train_pod.py \
    --model_root ddrom/models_ang_sp \
    --results_root results_03x03_ang_sp \
    --tag pod \
    --fields p  --r_fixed 30 35 40 45 50 \
    --save_eval --plot_cumsum --plot_max_k 100
'''
