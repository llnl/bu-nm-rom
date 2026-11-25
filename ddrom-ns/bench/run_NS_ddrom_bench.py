# ddrom-NS/bench/run_NS_ddrom_bench.py
from __future__ import annotations

import pickle
import argparse
import json
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import re
from pathlib import Path
from typing import Dict, Tuple
import numpy as np

from ddrom.NS_ddrom_core import run_ddrom_case
from ddrom.NS_ddrom_core import DDPartition, VarSeparatedManifoldPack
from ddrom.NS_ddrom_core import (
    make_linear_manifold_with_dir_subnets, 
    build_np_sp_AE_with_dir_subnets, 
    build_np_dense_AE_with_dir_subnets,
    build_np_MoE_with_dir_subnets,
)


def _bench_root() -> Path:
    return Path(__file__).resolve().parent


def build_common_config(*, nsub_x: int, nsub_y: int, solver) -> dict:
    """
    Use the same config convention as FOM bench: nx=nsub_x*40, etc.
    DDROM should use same config for fair comparison.
    """
    nx = int(nsub_x * 40)
    ny = int(nsub_y * 40)
    Lx = float(1.0 * nsub_x)
    Ly = float(1.0 * nsub_y)

    nu = 1e-4
    tau = nu * (float(nsub_x) / float(nx - 1)) ** 2

    config = {
        "nx": nx,
        "ny": ny,
        "Lx": Lx,
        "Ly": Ly,
        "nt": 50,
        "dt": 1e-1,
        "solver": solver,
        "save_every": 1,
        "nu": nu,
        "tau": tau,
        "nsub_x": int(nsub_x),
        "nsub_y": int(nsub_y),
        "center_box": (0.4, 0.6, 0.4, 0.6),
        "smooth": ("gaussian", 0.06),
        # "center_box": (0.0, 1.0, 0.0, 1.0),
        # "smooth": ("sin2", 0.0),
        "apply_time_decay": True,
        "make_animation": True,
        # pressure mean weak constraint
        "pmean_penalty": 1.0,
        "pmean_target": 0.0,
    }
    return config


# ---------- parsing model file paths -> (kind, field, dim) ----------
_POD_RE = re.compile(r"^pod_([uvp])_r(\d+)\.pkl$")
# Example: ae_p_dense-prune_actsilu_h400_z5_b100_db10_k5_AE_scaled.pkl
_AE_RE = re.compile(r"^ae_([uvp])_.*_z(\d+)_.*_AE_scaled\.pkl$")
# Example: aeDense_v_z14_h2800-2800-2800_actsilu_AE_scaled.pkl
_AE_DENSE_RE = re.compile(r"^aeDense_([uvp]).*?_z(\d+)_.*_AE_scaled\.pkl$")
# Example: kcluster_u_K10_r20__final.pkl or kcluster_u_K10_r20__sweep.pkl
_KCLUS_RE = re.compile(r"^kcluster_([uvp])_K(\d+)_r(\d+)__(final|sweep)\.pkl$")
# Example: kcluster_p_K1_e0.99__final.pkl or kcluster_p_K1_e0.99__sweep.pkl
_KCLUS_E_RE = re.compile(r"^kcluster_([uvp])_K(\d+)_e(0\.\d+)__(final|sweep)\.pkl$")
# e.g., "kclus2x", "kclus10x", "pod2x", "ae10x"
# _MOE_RE = re.compile(r"^moe_([uvp])_z(\d+)_k(\d+)_h([0-9-]+)_act([A-Za-z0-9_]+)\.pkl$")
_MOE_RE = re.compile(r"^moe_([uvp])_z(\d+)_k(\d+)_h([0-9-]+)_act([A-Za-z0-9]+)(?:_[A-Za-z0-9_.-]+)?\.pkl$")
_SCALE_DIR_RE = re.compile(r"^(pod|ae|aeDense|kclus|moe)(\d+)x$")

def _override_kind_by_scale_dir(base_kind: str, p: Path) -> str:
    """
    If any parent directory matches '<kind><N>x' (e.g. kclus2x, pod10x),
    override base_kind accordingly. Otherwise return base_kind unchanged.

    Rules:
      - For base_kind in {"pod","ae","aeDense","moe"}: look for "podNx" / "aeNx" / "aeDenseNx" / "moeNx"
      - For base_kind in {"kclus","kclusEn"}: look for "kclusNx" and return
            - "kclusNx" for base_kind=="kclus"
            - "kclusEnNx" for base_kind=="kclusEn"
    """
    parents = list(p.parents)

    if base_kind in ("pod", "ae", "aeDense", "moe"):
        wanted = base_kind
        for pp in parents:
            m = _SCALE_DIR_RE.match(pp.name)
            if m and m.group(1) == wanted:
                n = m.group(2)
                return f"{wanted}{n}x"
        return base_kind

    if base_kind in ("kclus", "kclusEn"):
        # Assume energy-based models are also typically stored under kclusNx;
        # when kclusNx is found, append Nx to both kclus and kclusEn before returning.
        for pp in parents:
            m = _SCALE_DIR_RE.match(pp.name)
            if m and m.group(1) == "kclus":
                n = m.group(2)
                return f"kclus{('En' if base_kind=='kclusEn' else '')}{n}x"
        return base_kind

    return base_kind

def parse_model_file(path: str) -> Tuple[str, str, int]:
    """
    Return (kind, field, dim).

    kind:
      - 'pod' or 'pod{N}x'
      - 'ae'  or 'ae{N}x'
      - 'aeDense' or 'aeDense{N}x'
      - 'kclus' or 'kclus{N}x'
      - 'kclusEn' or 'kclusEn{N}x'
      - 'moe' or 'moe{N}x'
    """
    p = Path(path)
    fname = p.name

    m = _POD_RE.match(fname)
    if m is not None:
        field = m.group(1)
        r = int(m.group(2))

        kind = _override_kind_by_scale_dir("pod", p)
        return kind, field, r

    m = _AE_RE.match(fname)
    if m is not None:
        field = m.group(1)
        z = int(m.group(2))

        kind = _override_kind_by_scale_dir("ae", p)
        return kind, field, z
    
    m = _AE_DENSE_RE.match(fname)
    if m is not None:
        field = m.group(1)
        z = int(m.group(2))

        kind = _override_kind_by_scale_dir("aeDense", p)
        return kind, field, z

    m = _KCLUS_RE.match(fname)
    if m is not None:
        field = m.group(1)
        r = int(m.group(3))

        kind = _override_kind_by_scale_dir("kclus", p)
        return kind, field, r
    
    # --- KCLUS (energy-based) ---
    m = _KCLUS_E_RE.match(fname)
    if m is not None:
        field = m.group(1)
        with open(path, "rb") as fp:
            d = pickle.load(fp)
        Phis = d["Phis"]  # list of arrays
        rs = [Phi.shape[1] for Phi in Phis]
        avg_r = int(np.mean(rs))

        kind = _override_kind_by_scale_dir("kclusEn", p)
        return kind, field, avg_r
    
    #--- MoE ---
    m = _MOE_RE.match(fname)
    if m is not None:
        field = m.group(1)
        z = int(m.group(2))

        kind = _override_kind_by_scale_dir("moe", p)
        return kind, field, z

    raise ValueError(
        "Unrecognized model filename pattern.\n"
        f"  path: {path}\n"
        f"  expected POD: pod_<field>_r<int>.pkl\n"
        f"  expected AE : ae_<field>_..._z<int>_..._AE_scaled.pkl\n"
        f"  expected AEDENSE : aeDense_<field>_..._z<int>_..._AE_scaled.pkl\n"
        f"  expected KCLUS: kcluster_<field>_K<int>_r<int>__(final|sweep).pkl\n"
        f"  expected KCLUS energy: kcluster_<field>_K<int>_e0.<d+>__(final|sweep).pkl\n"
        f"  expected MoE: moe_<field>_z<int>_k<int>_h<int>_act<str>.pkl\n"
    )


def make_model_tag_from_paths(u_model: str, v_model: str, p_model: str) -> str:
    ku, fu, du = parse_model_file(u_model)
    kv, fv, dv = parse_model_file(v_model)
    kp, fp, dp = parse_model_file(p_model)

    # Strong sanity: ensure each corresponds to the intended field
    if fu != "u":
        raise ValueError(f"--u-model must be a u-field model file, got field='{fu}' from {u_model}")
    if fv != "v":
        raise ValueError(f"--v-model must be a v-field model file, got field='{fv}' from {v_model}")
    if fp != "p":
        raise ValueError(f"--p-model must be a p-field model file, got field='{fp}' from {p_model}")

    def tok(kind: str, field: str, dim: int) -> str:
        if kind.startswith("ae") or kind.startswith("moe"):
            return f"{kind}_{field}_z{dim}"
        else:  # pod, kclus, kclusEn, pod2x, kclus10x ...
            return f"{kind}_{field}_r{dim}"

    return f"{tok(ku,'u',du)}_{tok(kv,'v',dv)}_{tok(kp,'p',dp)}"


_MODEL_TAG_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

def validate_model_tag(model_tag: str) -> str:
    if model_tag == "":
        raise ValueError("--model_tag must not be empty")
    if model_tag in {".", ".."} or ".." in model_tag:
        raise ValueError("--model_tag must not be '.', '..', or contain '..'")
    if _MODEL_TAG_RE.fullmatch(model_tag) is None:
        raise ValueError("--model_tag may contain only A-Z, a-z, 0-9, '_', '-', and '.'")
    return model_tag

# ---------- manifold builder stub ----------
def _load_pod_from_file(*, part: DDPartition, pod_file: str, field: str, r_expected: int | None):
    rows_by_dir = part.lidx_template_by_dir
    pod_file = str(Path(pod_file).expanduser().resolve())

    with open(pod_file, "rb") as fp:
        d = pickle.load(fp)

    Phi = np.asarray(d["Phi"])
    mu = np.asarray(d.get("mu", np.zeros(Phi.shape[0])))
    r = int(d.get("r", Phi.shape[1] if Phi.ndim == 2 else (r_expected or 0)))

    if r_expected is not None and int(r) != int(r_expected):
        print(f"[WARN] POD file r={r} != expected r={r_expected}: {pod_file}")

    mani = make_linear_manifold_with_dir_subnets(Phi, mu, rows_by_dir)
    return mani, int(r)

def _load_ae_from_file(*, part: DDPartition, ae_file: str, field: str, z_expected: int | None):
    rows_by_dir = part.lidx_template_by_dir
    ae_file = str(Path(ae_file).expanduser().resolve())

    kind, field, r = parse_model_file(ae_file)

    if kind.startswith("aeDense"):
        mani, r = build_np_dense_AE_with_dir_subnets(ae_file, rows_by_dir)
    elif kind.startswith("ae"):
        mani, r = build_np_sp_AE_with_dir_subnets(ae_file, rows_by_dir)

    if z_expected is not None and int(r) != int(z_expected):
        print(f"[WARN] AE returned r={r} != expected z={z_expected}: {ae_file}")

    return mani, int(r)

def _load_kclus_from_file(*, kclus_file: str, expected_field: str, r_expected: int | None):
    kclus_file = str(Path(kclus_file).expanduser().resolve())

    kind, field, r = parse_model_file(kclus_file)
    
    if not kind.startswith("kclus"):
        raise ValueError(f"Not a kclus final file: {kclus_file}")
    if field != expected_field:
        raise ValueError(f"Expected field '{expected_field}', got '{field}': {kclus_file}")
    if r_expected is not None and int(r) != int(r_expected):
        print(f"[WARN] kclus file r={r} != expected r={r_expected}: {kclus_file}")

    with open(kclus_file, "rb") as fp:
        d = pickle.load(fp)

    model = {"mus_feat": d["mus_feat"], "mu_next": d["mu_next"], "Phis": d["Phis"]}
    return model, int(r)

def _load_moe_from_file(*, part: DDPartition, moe_file: str, field: str, z_expected: int | None):
    rows_by_dir = part.lidx_template_by_dir
    moe_file = str(Path(moe_file).expanduser().resolve())

    mani, r = build_np_MoE_with_dir_subnets(moe_file, rows_by_dir)

    if z_expected is not None and int(r) != int(z_expected):
        print(f"[WARN] MoE returned r={r} != expected z={z_expected}: {moe_file}")

    return mani, int(r)

def _load_one_field(*, part: DDPartition, model_file: str, expected_field: str):
    """
    model_file: exact path to a model file for the field.
    Uses parse_model_file(model_file) already defined in this bench script.
    """
    model_file = str(Path(model_file).expanduser().resolve())
    kind, field, dim = parse_model_file(model_file)

    if field != expected_field:
        raise ValueError(
            f"Expected a '{expected_field}' model file, but parse_model_file got field='{field}': {model_file}"
        )

    if kind.startswith("pod"):
        return _load_pod_from_file(part=part, pod_file=model_file, field=expected_field, r_expected=dim)
    if kind.startswith("ae"):
        return _load_ae_from_file(part=part, ae_file=model_file, field=expected_field, z_expected=dim)
    if kind.startswith("kclus"):
        return _load_kclus_from_file(kclus_file=model_file, expected_field=expected_field, r_expected=dim)
    if kind.startswith("moe"):
        return _load_moe_from_file(part=part, moe_file=model_file, field=expected_field, z_expected=dim)

    raise ValueError(f"Unknown kind='{kind}' from parse_model_file for: {model_file}")

def load_manifold_fieldwise(*, nsub_x: int, nsub_y: int, u_model: str, v_model: str, p_model: str):
    """
    Build VarSeparatedManifoldPack from EXACT model file paths (u/v/p).
    Bench grid convention: nx=nsub_x*40, ny=nsub_y*40.
    """
    nx, ny = int(nsub_x) * 40, int(nsub_y) * 40
    part = DDPartition(nx, ny, int(nsub_x), int(nsub_y))

    mani_u, r_u = _load_one_field(part=part, model_file=u_model, expected_field="u")
    mani_v, r_v = _load_one_field(part=part, model_file=v_model, expected_field="v")
    mani_p, r_p = _load_one_field(part=part, model_file=p_model, expected_field="p")

    kind_u, _, _ = parse_model_file(u_model)
    kind_v, _, _ = parse_model_file(v_model)
    kind_p, _, _ = parse_model_file(p_model)

    # # if kind_u == "kclus" or kind_v == "kclus" or kind_p == "kclus":
    # if kind_u in {"kclus", "kclusEn"} or kind_v in {"kclus", "kclusEn"} or kind_p in {"kclus", "kclusEn"}:
    #     return VarSeparatedManifoldPack(u=None, v=None, p=None, r_u=r_u, r_v=r_v, r_p=r_p, kclus_models={"u": mani_u, "v": mani_v, "p": mani_p})

    # return VarSeparatedManifoldPack(u=mani_u, v=mani_v, p=mani_p, r_u=r_u, r_v=r_v, r_p=r_p)
    u = None
    v = None
    p = None
    kclus_models = {}
    if kind_u.startswith("kclus"):
        kclus_models["u"] = mani_u
    else:
        u = mani_u
    if kind_v.startswith("kclus"):
        kclus_models["v"] = mani_v
    else:
        v = mani_v
    if kind_p.startswith("kclus"):
        kclus_models["p"] = mani_p
    else:
        p = mani_p

    return VarSeparatedManifoldPack(u=u, v=v, p=p, r_u=r_u, r_v=r_v, r_p=r_p, kclus_models=kclus_models)

def parse_args():
    ap = argparse.ArgumentParser(description="Run DDROM benchmark cases and save snapshots + summary.")
    ap.add_argument("--nsub_x", type=int, required=True)
    ap.add_argument("--nsub_y", type=int, required=True)
    ap.add_argument("--solver", type=str, required=True, help="DDROM solver to use (e.g., dense, sparse, pcg)")

    ap.add_argument("--case_start", type=int, default=None)
    ap.add_argument("--case_end", type=int, default=None, help="exclusive end index")

    ap.add_argument("--angles_path", type=str, default=None)
    ap.add_argument("--sparsity_path", type=str, default=None)
    ap.add_argument("--jitter_path", type=str, default=None)
    ap.add_argument("--forces_path", type=str, default=None)

    # output
    ap.add_argument(
        "--out_root",
        type=str,
        default=None,
        help="Defaults to bench/bench_results under this repo.",
    )
    ap.add_argument(
        "--model_tag",
        type=str,
        default=None,
        help="Optional output directory tag override. Defaults to a tag parsed from model paths.",
    )

    # field-wise model FILE paths
    ap.add_argument("--u_model", type=str, required=True, help="Path to model file for u field")
    ap.add_argument("--v_model", type=str, required=True, help="Path to model file for v field")
    ap.add_argument("--p_model", type=str, required=True, help="Path to model file for p field")

    return ap.parse_args()


def main():
    args = parse_args()

    nsub_x, nsub_y = args.nsub_x, args.nsub_y
    solver = args.solver
    bench_root = _bench_root()
    out_root = Path(args.out_root).resolve() if args.out_root else (bench_root / "bench_results")

    config = build_common_config(nsub_x=nsub_x, nsub_y=nsub_y, solver=solver)

    if args.angles_path is not None:
        angles_list = np.load(Path(args.angles_path).expanduser().resolve())
        resolved_angles_path = str(Path(args.angles_path).expanduser().resolve())
        N = int(angles_list.shape[0])
    else:
        resolved_angles_path = None
    if args.sparsity_path is not None:
        sparsity_list = np.load(Path(args.sparsity_path).expanduser().resolve())
        resolved_sparsity_path = str(Path(args.sparsity_path).expanduser().resolve())
    else:
        resolved_sparsity_path = None
    if args.jitter_path is not None:
        jitter_list = np.load(Path(args.jitter_path).expanduser().resolve())
        resolved_jitter_path = str(Path(args.jitter_path).expanduser().resolve())
    else:
        resolved_jitter_path = None
    if args.forces_path is not None:
        forces_list = np.load(Path(args.forces_path).expanduser().resolve())
        resolved_forces_path = str(Path(args.forces_path).expanduser().resolve())
        N = int(forces_list.shape[0])
    else:        
        resolved_forces_path = None

    cs = 0 if args.case_start is None else int(args.case_start)
    ce = N if args.case_end is None else int(args.case_end)
    if not (0 <= cs <= ce <= N):
        raise ValueError(f"Invalid case range: start={cs}, end={ce}, N={N}")

    # By default, infer the tag from file paths. Allow a full override to avoid
    # output collisions between models with identical filenames in different dirs.
    auto_model_tag = make_model_tag_from_paths(args.u_model, args.v_model, args.p_model)
    input_model_tag = args.model_tag
    if input_model_tag is None:
        model_tag = auto_model_tag
        model_tag_source = "auto"
    else:
        model_tag = validate_model_tag(input_model_tag)
        model_tag_source = "input"

    # Build manifold (stub for now)
    manifold = load_manifold_fieldwise(
        nsub_x=nsub_x, 
        nsub_y=nsub_y,
        u_model=args.u_model,
        v_model=args.v_model,
        p_model=args.p_model,
    )

    for case_id in range(cs, ce):
        if resolved_angles_path is not None:
            angles_deg = angles_list[case_id]
        else:
            angles_deg = None

        if resolved_sparsity_path is not None:
            sparsity = sparsity_list[case_id]
        else:
            sparsity=None

        if resolved_jitter_path is not None:
            jitter = jitter_list[case_id]
        else:
            jitter=None
            
        if resolved_forces_path is not None:
            forces = forces_list[case_id]
        else:
            forces=None

        out_dir = out_root / f"{nsub_x:02d}x{nsub_y:02d}" / "ddrom" / model_tag / "test" / f"case_{case_id:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        summary = run_ddrom_case(
            angles_deg=angles_deg,
            sparsity=sparsity,
            jitter=jitter,
            forces=forces,
            out_dir=str(out_dir),
            config=config,
            manifold=manifold,
        )

        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        meta = {
            "case_id": int(case_id),
            "angles_path": str(resolved_angles_path) if resolved_angles_path else None,
            "angles_deg": np.asarray(angles_deg).tolist() if angles_deg is not None else None,
            "sparsity_path": str(resolved_sparsity_path) if resolved_sparsity_path else None,
            "sparsity": np.asarray(sparsity).tolist() if sparsity is not None else None,
            "jitter_path": str(resolved_jitter_path) if resolved_jitter_path else None,
            "jitter": np.asarray(jitter).tolist() if jitter is not None else None,
            "forces_path": str(resolved_forces_path) if resolved_forces_path else None,
            "forces": np.asarray(forces).tolist() if forces is not None else None,
            "nsub_x": int(nsub_x),
            "nsub_y": int(nsub_y),
            "bench_out_root": str(out_root),
            "model_files": {
                "u": str(Path(args.u_model).resolve()),
                "v": str(Path(args.v_model).resolve()),
                "p": str(Path(args.p_model).resolve()),
            },
            "model_tag": model_tag,
            "model_tag_source": model_tag_source,
            "auto_model_tag": auto_model_tag,
            "input_model_tag": input_model_tag,
        }
        with open(out_dir / "bench_meta.json", "w") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    # tests = [
    #     "../ddrom/models_sparsity_jitter/nsub_03x03/kcluster/kcluster_u_K32_r75__final.pkl",
    #     "../ddrom/models_sparsity_jitter/nsub_03x03/kclus2x/kcluster_u_K32_r75__final.pkl",
    #     "../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_u_r75.pkl",
    #     "../ddrom/models_sparsity_jitter/nsub_03x03/pod2x/pod_u_r75.pkl",
    #     "../ddrom/models_sparsity_jitter/nsub_03x03/pod10x/pod_u_r75.pkl",
    #     "../ddrom/models_sparsity_jitter/nsub_03x03/ae/ae_p_dense-prune_actsilu_h560_z7_b140_db14_k5_AE_scaled.pkl",
    # ]

    # for t in tests:
    #     try:
    #         print(t, " -> ", parse_model_file(t))
    #     except Exception as e:
    #         print(t, " -> ERROR:", e)

    main()

'''
cd bench
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py --nsub_x 3 --nsub_y 3 --solver dense \
--u_model ../ddrom/models/nsub_03x03/pod/pod_u_r20.pkl \
--v_model ../ddrom/models/nsub_03x03/pod/pod_v_r17.pkl \
--p_model ../ddrom/models/nsub_03x03/pod/pod_p_r17.pkl \
--angles_path cases/angles_test_03x03_y90_pm10_sobol.npy --case_start 0 --case_end 2

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py --nsub_x 3 --nsub_y 3 --solver dense \
--u_model ../ddrom/models/nsub_03x03/pod/pod_u_r31.pkl \
--v_model ../ddrom/models/nsub_03x03/pod/pod_v_r26.pkl \
--p_model ../ddrom/models/nsub_03x03/pod/pod_p_r27.pkl \
--angles_path cases/angles_test_03x03_y90_pm10_sobol.npy --case_start 0 --case_end 2

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py --nsub_x 3 --nsub_y 3 --solver dense \
--u_model ../ddrom/models/nsub_03x03/pod/pod_u_r46.pkl \
--v_model ../ddrom/models/nsub_03x03/pod/pod_v_r42.pkl \
--p_model ../ddrom/models/nsub_03x03/pod/pod_p_r37.pkl \
--angles_path cases/angles_test_03x03_y90_pm10_sobol.npy --case_start 0 --case_end 2

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py --nsub_x 3 --nsub_y 3 --solver dense \
--u_model ../ddrom/models/nsub_03x03/pod/pod_u_r87.pkl \
--v_model ../ddrom/models/nsub_03x03/pod/pod_v_r79.pkl \
--p_model ../ddrom/models/nsub_03x03/pod/pod_p_r67.pkl \
--angles_path cases/angles_test_03x03_y90_pm10_sobol.npy --case_start 0 --case_end 2

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py --nsub_x 3 --nsub_y 3 --solver dense \
--u_model ../ddrom/models/nsub_03x03/pod/pod_u_r148.pkl \
--v_model ../ddrom/models/nsub_03x03/pod/pod_v_r130.pkl \
--p_model ../ddrom/models/nsub_03x03/pod/pod_p_r109.pkl \
--angles_path cases/angles_test_03x03_y90_pm10_sobol.npy --case_start 0 --case_end 2

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py --nsub_x 3 --nsub_y 3 --solver dense \
--u_model ../ddrom/models/nsub_03x03/kcluster/kcluster_u_K12_r8__final.pkl \
--v_model ../ddrom/models/nsub_03x03/kcluster/kcluster_v_K12_r8__final.pkl \
--p_model ../ddrom/models/nsub_03x03/kcluster/kcluster_p_K12_r8__final.pkl \
--angles_path cases/angles_test_03x03_y90_pm10_sobol.npy --case_start 0 --case_end 2


OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py --out_root bench_results_sparsity_jitter --nsub_x 3 --nsub_y 3 --solver dense \
--u_model ../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_u_r75.pkl \
--v_model ../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_v_r75.pkl \
--p_model ../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_p_r72.pkl \
--angles_path cases/angles_test_03x03_y90_pm180_sobol.npy \
--sparsity_path cases/sparsity_test_03x03_p075_sig1.npy \
--jitter_path cases/jitter_test_03x03_u02_sobol.npy \
--case_start 0 --case_end 1

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py --out_root bench_results_sparsity_jitter --nsub_x 6 --nsub_y 6 --solver dense \
--u_model ../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_u_r75.pkl \
--v_model ../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_v_r75.pkl \
--p_model ../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_p_r72.pkl \
--angles_path cases/angles_test_06x06_y90_pm180_sobol.npy \
--sparsity_path cases/sparsity_test_06x06_p075_sig1.npy \
--jitter_path cases/jitter_test_06x06_u02_sobol.npy \
--case_start 0 --case_end 1

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py --out_root bench_results_sparsity_jitter --nsub_x 15 --nsub_y 15 --solver dense \
--u_model ../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_u_r75.pkl \
--v_model ../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_v_r75.pkl \
--p_model ../ddrom/models_sparsity_jitter/nsub_03x03/pod/pod_p_r72.pkl \
--angles_path cases/angles_test_15x15_y90_pm180_sobol.npy \
--sparsity_path cases/sparsity_test_15x15_p075_sig1.npy \
--jitter_path cases/jitter_test_15x15_u02_sobol.npy \
--case_start 0 --case_end 1

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py \
--out_root bench_results_forces \
--nsub_x 3 --nsub_y 3 \
--solver dense \
--u_model ../ddrom/models_forces/nsub_03x03/pod/pod_u_r61.pkl \
--v_model ../ddrom/models_forces/nsub_03x03/pod/pod_v_r61.pkl \
--p_model ../ddrom/models_forces/nsub_03x03/pod/pod_p_r68.pkl \
--forces_path cases/forces_test_03x03.npy \
--case_start 0 --case_end 1

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_ddrom_bench.py \
--out_root bench_results_forces \
--nsub_x 15 --nsub_y 15 \
--solver pcg \
--u_model ../ddrom/models_forces/nsub_03x03/pod/pod_u_r61.pkl \
--v_model ../ddrom/models_forces/nsub_03x03/pod/pod_v_r61.pkl \
--p_model ../ddrom/models_forces/nsub_03x03/pod/pod_p_r68.pkl \
--forces_path cases/forces_test_15x15.npy \
--case_start 0 --case_end 1
'''
