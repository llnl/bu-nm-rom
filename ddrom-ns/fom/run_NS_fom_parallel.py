#!/usr/bin/env python3 #tmp.py
from NS_fom_core import run_fom_case

import os
import json
import time
import traceback
import argparse
from typing import Dict, Any, Tuple, Optional, Callable
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.stats import qmc

# =========================================================
# Thread limiting (do this INSIDE worker)
# =========================================================
def limit_threads(n: int = 1) -> None:
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["NUMEXPR_NUM_THREADS"] = str(n)

# =========================================================
# Filesystem helpers
# =========================================================
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def file_exists(path: str) -> bool:
    return os.path.exists(path)

def write_json(path: str, obj: Dict[str, Any]) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def touch(path: str) -> None:
    with open(path, "w") as f:
        f.write("")

def atomic_save_npy(path: str, arr: np.ndarray) -> None:
    """
    Atomic save for .npy without extension surprises from np.save.
    Writes to path + ".tmp" then os.replace().
    """
    tmp = path + ".tmp"
    ensure_dir(os.path.dirname(path) or ".")

    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)

# # =========================================================
# # Constants: disjoint index ranges (NO overlap) per split
# # =========================================================
# TRAIN_BASE_INDEX = 0
# TEST_BASE_INDEX  = 10_000_000  # big enough so train expansion never reaches it

# # =========================================================
# # Sobol generators (angles, jitter)
# # =========================================================
# def _generate_sobol_block(
#     n: int,
#     *,
#     dim: int,
#     low: float,
#     high: float,
#     seed: int,
#     start_index: int,
# ) -> np.ndarray:
#     """
#     Generate n Sobol samples in [low, high]^dim, starting at Sobol index start_index.
#     """
#     sampler = qmc.Sobol(d=dim, scramble=False, seed=seed)
#     if start_index > 0:
#         sampler.fast_forward(start_index)
#     x01 = sampler.random(n)  # (n, dim)
#     return low + (high - low) * x01


# # =========================================================
# # Sparsity generator (deterministic per-row PRNG + +/-1 sigma band)
# # =========================================================
# def _sparsity_band_limits(nsub: int, p) -> Tuple[int, int]:
#     """
#       p, alpha=1 (±1σ band) on number of ONs.
#       mu = p*nsub
#       sigma = sqrt(nsub*p*(1-p))
#       K in [ceil(mu-sigma), floor(mu+sigma)]
#     """
#     mu = p * nsub
#     sigma = np.sqrt(nsub * p * (1-p))
#     kmin = int(np.ceil(mu - sigma))
#     kmax = int(np.floor(mu + sigma))
#     # safety clamp to [0,nsub]
#     kmin = max(0, min(nsub, kmin))
#     kmax = max(0, min(nsub, kmax))
#     if kmin > kmax:
#         kmin, kmax = kmax, kmin
#     return kmin, kmax

# def _rng_for_row(*, seed: int, split_base_index: int, row_index: int) -> np.random.Generator:
#     """
#     Deterministic RNG per row; using split_base_index ensures train/test disjointness in RNG streams.
#     """
#     # 64-bit mix
#     x = np.uint64(seed)
#     x ^= np.uint64(split_base_index + row_index) * np.uint64(0x9E3779B97F4A7C15)
#     x ^= (x >> np.uint64(30))
#     x *= np.uint64(0xBF58476D1CE4E5B9)
#     x ^= (x >> np.uint64(27))
#     x *= np.uint64(0x94D049BB133111EB)
#     x ^= (x >> np.uint64(31))
#     return np.random.default_rng(int(x))

# def _generate_sparsity_rows(
#     n: int,
#     p,
#     *,
#     nsub: int,
#     seed: int,
#     split_base_index: int,
#     start_row: int,
# ) -> np.ndarray:
#     """
#     Generate n rows of sparsity vectors (nsub,), values {0,1} (int8),
#     with K(#ON) constrained to +/-1 sigma band around 0.5*nsub.
#     Deterministic per (split_base_index + row_index).
#     """
#     kmin, kmax = _sparsity_band_limits(nsub, p)
#     out = np.zeros((n, nsub), dtype=np.int8)

#     for i in range(n):
#         row_index = start_row + i
#         rng = _rng_for_row(seed=seed, split_base_index=split_base_index, row_index=row_index)

#         # sample K from Binomial(nsub, 0.5), truncated to [kmin,kmax]
#         # (rejection is cheap for typical nsub)
#         while True:
#             K = int(rng.binomial(nsub, p))
#             if kmin <= K <= kmax:
#                 break

#         # choose K ON positions uniformly
#         if K > 0:
#             on_idx = rng.choice(nsub, size=K, replace=False)
#             out[i, on_idx] = 1

#     return out


# # =========================================================
# # Append-only dataset ensure (angles, sparsity, jitter)
# # =========================================================
# def ensure_angles_dataset_size(
#     dataset_path: str,
#     *,
#     required_N: int,
#     base_index: int,
#     dim: int,
#     center_deg: float,
#     half_range_deg: float,
#     seed: int,
#     nsub_x: int,
#     nsub_y: int,
# ) -> Dict[str, Any]:
#     low = center_deg - half_range_deg
#     high = center_deg + half_range_deg

#     created = False
#     if file_exists(dataset_path):
#         arr = np.load(dataset_path, mmap_mode="r")
#         if arr.ndim != 2 or arr.shape[1] != dim:
#             raise ValueError(f"Angles dataset must be (N,{dim}); got {arr.shape}")
#         N_old = int(arr.shape[0])
#     else:
#         N_old = 0
#         created = True

#     if required_N <= N_old:
#         return {"N": N_old, "created": created, "extended_by": 0, "seed": seed, "base_index": base_index}

#     extended_by = required_N - N_old
#     start_index = base_index + N_old

#     new_block = _generate_sobol_block(
#         extended_by, dim=dim, low=low, high=high, seed=seed, start_index=start_index
#     )

#     if N_old == 0:
#         arr_new = new_block
#     else:
#         old = np.load(dataset_path)
#         arr_new = np.vstack([old, new_block])

#     atomic_save_npy(dataset_path, arr_new)

#     spec_path = dataset_path + ".spec.json"
#     if not file_exists(spec_path):
#         write_json(spec_path, {
#             "kind": "angles",
#             "dim": dim,
#             "nsub_x": int(nsub_x),
#             "nsub_y": int(nsub_y),
#             "center_deg": float(center_deg),
#             "half_range_deg": float(half_range_deg),
#             "range_deg": [float(low), float(high)],
#             "sampler": "sobol",
#             "scramble": False,
#             "seed": int(seed),
#             "base_index": int(base_index),
#             "append_only": True,
#             "created_at_unix": time.time(),
#         })

#     return {"N": required_N, "created": created, "extended_by": extended_by, "seed": seed, "base_index": base_index}


# def ensure_jitter_dataset_size(
#     dataset_path: str,
#     *,
#     required_N: int,
#     base_index: int,
#     nsub: int,
#     jitter_max: float,
#     seed: int,
#     nsub_x: int,
#     nsub_y: int,
# ) -> Dict[str, Any]:
#     """
#     jitter: Sobol in [-jitter_max, +jitter_max], shape (N, nsub, 2)
#     Implemented as Sobol dim = 2*nsub, then reshape.
#     """
#     dim = 2 * nsub
#     low = -float(jitter_max)
#     high = float(jitter_max)

#     created = False
#     if file_exists(dataset_path):
#         arr = np.load(dataset_path, mmap_mode="r")
#         if arr.ndim != 3 or arr.shape[1] != nsub or arr.shape[2] != 2:
#             raise ValueError(f"Jitter dataset must be (N,{nsub},2); got {arr.shape}")
#         N_old = int(arr.shape[0])
#     else:
#         N_old = 0
#         created = True

#     if required_N <= N_old:
#         return {"N": N_old, "created": created, "extended_by": 0, "seed": seed, "base_index": base_index}

#     extended_by = required_N - N_old
#     start_index = base_index + N_old

#     new_flat = _generate_sobol_block(
#         extended_by, dim=dim, low=low, high=high, seed=seed, start_index=start_index
#     )  # (extended_by, 2*nsub)
#     new_block = new_flat.reshape(extended_by, nsub, 2)

#     if N_old == 0:
#         arr_new = new_block
#     else:
#         old = np.load(dataset_path)
#         arr_new = np.concatenate([old, new_block], axis=0)

#     atomic_save_npy(dataset_path, arr_new)

#     spec_path = dataset_path + ".spec.json"
#     if not file_exists(spec_path):
#         write_json(spec_path, {
#             "kind": "jitter",
#             "shape_per_case": [int(nsub), 2],
#             "nsub_x": int(nsub_x),
#             "nsub_y": int(nsub_y),
#             "jitter_range": [-float(jitter_max), float(jitter_max)],
#             "sampler": "sobol",
#             "scramble": False,
#             "seed": int(seed),
#             "base_index": int(base_index),
#             "append_only": True,
#             "created_at_unix": time.time(),
#         })

#     return {"N": required_N, "created": created, "extended_by": extended_by, "seed": seed, "base_index": base_index}


# def ensure_sparsity_dataset_size(
#     dataset_path: str,
#     *,
#     required_N: int,
#     base_index: int,
#     nsub: int,
#     seed: int,
#     p,
#     nsub_x: int,
#     nsub_y: int,
# ) -> Dict[str, Any]:
#     """
#     sparsity: deterministic PRNG per row; shape (N, nsub), entries {0,1}
#     K(#ON) constrained to +/-1 sigma band around 0.5*nsub.
#     base_index is used to separate train/test RNG streams.
#     """
#     created = False
#     if file_exists(dataset_path):
#         arr = np.load(dataset_path, mmap_mode="r")
#         if arr.ndim != 2 or arr.shape[1] != nsub:
#             raise ValueError(f"Sparsity dataset must be (N,{nsub}); got {arr.shape}")
#         N_old = int(arr.shape[0])
#     else:
#         N_old = 0
#         created = True

#     if required_N <= N_old:
#         return {"N": N_old, "created": created, "extended_by": 0, "seed": seed, "base_index": base_index}

#     extended_by = required_N - N_old

#     new_block = _generate_sparsity_rows(
#         extended_by,
#         p,
#         nsub=nsub,
#         seed=seed,
    #     split_base_index=base_index,
    #     start_row=N_old,
    # )

    # if N_old == 0:
    #     arr_new = new_block
    # else:
    #     old = np.load(dataset_path)
    #     arr_new = np.vstack([old, new_block])

    # atomic_save_npy(dataset_path, arr_new)

    # spec_path = dataset_path + ".spec.json"
    # if not file_exists(spec_path):
    #     kmin, kmax = _sparsity_band_limits(nsub, p)
    #     write_json(spec_path, {
    #         "kind": "sparsity",
    #         "shape_per_case": [int(nsub)],
    #         "nsub_x": int(nsub_x),
    #         "nsub_y": int(nsub_y),
    #         "p": p,
    #         "alpha": 1.0,
    #         "K_on_band": [int(kmin), int(kmax)],
    #         "sampler": "prng_trunc_binomial_band",
    #         "seed": int(seed),
    #         "base_index": int(base_index),
    #         "append_only": True,
    #         "created_at_unix": time.time(),
    #     })

    # return {"N": required_N, "created": created, "extended_by": extended_by, "seed": seed, "base_index": base_index}


# =========================================================
# Paths
# =========================================================
def case_dir(results_root: str, split: str, case_id: int) -> str:
    return os.path.join(results_root, split, f"case_{case_id:06d}")

def done_path(results_root: str, split: str, case_id: int) -> str:
    return os.path.join(case_dir(results_root, split, case_id), "DONE")

# =========================================================
# Worker
# =========================================================
def _worker_run_one_case(args: Tuple[str, str, str, str, str, str, int, bool, int, int, int, int]) -> Dict[str, Any]:
    """
    args:
      angles_path, sparsity_path, jitter_path, forces_path, results_root, split, case_id, force, thread_limit, save_every, nsub_x, nsub_y, solver
    """
    angles_path, sparsity_path, jitter_path, forces_path, results_root, split, case_id, force, thread_limit, save_every, nsub_x, nsub_y, solver = args

    # Limit threads INSIDE worker process
    limit_threads(thread_limit)

    pid = os.getpid()
    out_dir = case_dir(results_root, split, case_id)
    done = done_path(results_root, split, case_id)

    if file_exists(done) and (not force):
        return {"case_id": case_id, "status": "skipped", "pid": pid, "reason": "DONE exists"}

    try:
        ensure_dir(out_dir)

        # Load datasets read-only (memmap)
        angles_all = np.load(angles_path, mmap_mode="r") if angles_path else None
        spars_all = np.load(sparsity_path, mmap_mode="r") if sparsity_path else None
        jitter_all = np.load(jitter_path, mmap_mode="r") if jitter_path else None
        forces_all = np.load(forces_path, mmap_mode="r") if forces_path else None

        # N = int(angles_all.shape[0]) if angles_all is not None else 0
        # if case_id < 0 or case_id >= N:
        #     raise IndexError(f"case_id={case_id} out of range for dataset size {N}")

        angles = np.array(angles_all[case_id], dtype=float) if angles_all is not None else None  # (nsub,)
        sparsity = np.array(spars_all[case_id], dtype=np.int8) if spars_all is not None else None  # (nsub,)
        jitter = np.array(jitter_all[case_id], dtype=float) if jitter_all is not None else None  # (nsub,2)
        forces = np.array(forces_all[case_id], dtype=float) if forces_all is not None else None  # (nsub,2)

        # Compact print to verify concurrency + parameter passing
        if angles is not None and sparsity is not None and jitter is not None:
            print(f"[WORKER pid={pid}] split={split} case={case_id:06d} angles[:3]={angles[:3].tolist()} K_on={int(sparsity.sum())} jitter0={jitter[0].tolist()}")
        elif forces is not None:
            print(f"[WORKER pid={pid}] split={split} case={case_id:06d} forces[:3]={forces[:3].tolist()}")

        meta = {
            "split": split,
            "case_id": int(case_id),
            "pid": int(pid),
            "angles_deg": [float(v) for v in angles] if angles is not None else None,
            "sparsity": [int(v) for v in sparsity] if sparsity is not None else None,
            "jitter_first": [float(jitter[0,0]), float(jitter[0,1])] if jitter is not None else None,
            "forces": [(v[0], v[1]) for v in forces] if forces is not None else None,
            "datasets": {
                "angles_path": angles_path,
                "sparsity_path": sparsity_path,
                "jitter_path": jitter_path,
                "forces_path": forces_path,
            },
            "started_at_unix": time.time(),
            "thread_limit": int(thread_limit),
        }
        write_json(os.path.join(out_dir, "meta.json"), meta)

        nx=int(40*nsub_x)
        ny=int(40*nsub_y)
        Lx=1.0*nsub_x
        Ly=1.0*nsub_y

        fom_config = {
            "nx": nx, 
            "ny": ny,
            "Lx": Lx, 
            "Ly": Ly,
            "nt": 50,
            "dt": 0.1,
            "nu": 1e-4,
            "tau": 1e-4*(Lx/(nx-1))**2,
            "nsub_x": int(nsub_x), 
            "nsub_y": int(nsub_y),
            "save_every": int(save_every),
            "center_box": (0.4, 0.6, 0.4, 0.6),
            "smooth": ("gauss", 0.06),
            "apply_time_decay": True,
            "make_animation": True,
            "solver": solver,
        }

        t0 = time.time()
        summary = run_fom_case(
            angles_deg=angles,
            sparsity=sparsity,
            jitter=jitter,
            forces=forces,
            out_dir=out_dir,
            config=fom_config,
        )
        t1 = time.time()

        write_json(os.path.join(out_dir, "summary.json"), {
            "status": "ok",
            "wall_s": t1 - t0,
            "fom_config": fom_config,
            **summary,
        })

        touch(done)
        return {"case_id": case_id, "status": "done", "pid": pid, "wall_s": t1 - t0}

    except Exception as e:
        err = {
            "split": split,
            "case_id": case_id,
            "status": "error",
            "pid": pid,
            "error": repr(e),
            "traceback": traceback.format_exc(),
        }
        ensure_dir(out_dir)
        write_json(os.path.join(out_dir, "ERROR.json"), err)
        return err


# =========================================================
# Driver
# =========================================================
def run_parallel_verify(
    *,
    split: str,
    angles_path: str,
    sparsity_path: str,
    jitter_path: str,
    forces_path: str,
    results_root: str,
    case_start: int,
    case_end: int,
    max_workers: int,
    thread_limit: int,
    force: bool,
    dry_run: bool,
    dataset_seed_angles: int,
    dataset_seed_sparsity: int,
    dataset_seed_jitter: int,
    center_deg: float,
    half_range_deg: float,
    p: float,
    jitter_max: float,
    save_every: int,
    nsub_x: int,
    nsub_y: int,
    solver: str,
) -> None:
    if case_end <= case_start:
        raise ValueError("case_end must be > case_start")

    case_ids = list(range(int(case_start), int(case_end)))
    # required_N = max(case_ids) + 1

    # base_index = TRAIN_BASE_INDEX if split == "train" else TEST_BASE_INDEX
    # nsub = int(nsub_x) * int(nsub_y)
    # dim_angles = nsub

    # if dry_run:
    #     # Ensure all datasets (append-only)
    #     ds_angles = ensure_angles_dataset_size(
    #         angles_path,
    #         required_N=required_N,
    #         base_index=base_index,
    #         dim=dim_angles,
    #         center_deg=center_deg,
    #         half_range_deg=half_range_deg,
    #         seed=dataset_seed_angles,
    #         nsub_x=nsub_x,
    #         nsub_y=nsub_y,
    #     )
    #     ds_spars = ensure_sparsity_dataset_size(
    #         sparsity_path,
    #         required_N=required_N,
    #         base_index=base_index,
    #         nsub=nsub,
    #         seed=dataset_seed_sparsity,
    #         p=p,
    #         nsub_x=nsub_x,
    #         nsub_y=nsub_y,
    #     )
    #     ds_jitter = ensure_jitter_dataset_size(
    #         jitter_path,
    #         required_N=required_N,
    #         base_index=base_index,
    #         nsub=nsub,
    #         jitter_max=jitter_max,
    #         seed=dataset_seed_jitter,
    #         nsub_x=nsub_x,
    #         nsub_y=nsub_y,
    #     )

        # print(f"[DATASET] split={split} ensured angles_N={ds_angles['N']} (ext={ds_angles['extended_by']}, base={ds_angles['base_index']}, seed={ds_angles['seed']})")
        # print(f"[DATASET] split={split} ensured sparsity_N={ds_spars['N']} (ext={ds_spars['extended_by']}, base={ds_spars['base_index']}, seed={ds_spars['seed']})")
        # print(f"[DATASET] split={split} ensured jitter_N={ds_jitter['N']} (ext={ds_jitter['extended_by']}, base={ds_jitter['base_index']}, seed={ds_jitter['seed']})")

    # pre-filter by DONE
    to_run, skipped = [], []
    for cid in case_ids:
        if file_exists(done_path(results_root, split, cid)) and (not force):
            skipped.append(cid)
        else:
            to_run.append(cid)

    print(f"[PLAN] split={split} requested={len(case_ids)} skipped={len(skipped)} to_run={len(to_run)} workers={max_workers} thread_limit={thread_limit} force={force}")
    print(f"[PLAN] angles_path={angles_path}")
    print(f"[PLAN] sparsity_path={sparsity_path}")
    print(f"[PLAN] jitter_path={jitter_path}")
    print(f"[PLAN] forces_path={forces_path}")
    print(f"[PLAN] solver={solver}")

    if dry_run:
        print(f"[DRY-RUN] first to_run: {to_run[:10]}")
        return
    if not to_run:
        print("[INFO] Nothing to run.")
        return

    worker_args = [
        (angles_path, sparsity_path, jitter_path, forces_path, results_root, split, cid, force, thread_limit, save_every, nsub_x, nsub_y, solver)
        for cid in to_run
    ]

    done_ct = 0
    err_ct = 0
    skip_ct = len(skipped)

    t_start = time.time()
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(_worker_run_one_case, a) for a in worker_args]
        for fut in as_completed(futures):
            res = fut.result()
            st = res.get("status", "unknown")
            if st == "done":
                done_ct += 1
            elif st == "skipped":
                skip_ct += 1
            else:
                err_ct += 1
                cid = res.get("case_id", -1)
                print(f"[ERR] split={split} case={cid:06d} pid={res.get('pid')} -> {res.get('error')}")

    print("======================================")
    print(f"[SUMMARY] split={split} done={done_ct} skipped={skip_ct} errors={err_ct}")
    print(f"[SUMMARY] split={split} total_wall_s={time.time()-t_start:.2f}")
    print("======================================")


# =========================================================
# CLI
# =========================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run FOM cases in parallel with append-only datasets: angles + sparsity + jitter (train/test disjoint by construction).")
    p.add_argument("--split", choices=["train", "test", "val"], required=True)

    p.add_argument("--angles_path", default=None, help="Path to angles .npy (N,nsub)")
    p.add_argument("--sparsity_path", default=None, help="Path to sparsity .npy (N,nsub) entries 0/1")
    p.add_argument("--jitter_path", default=None, help="Path to jitter .npy (N,nsub,2) in [-jitter_max, jitter_max]")
    p.add_argument("--forces_path", default=None, help="Path to forces .npy (N,nsub,2)")

    p.add_argument("--results_root", required=True)
    p.add_argument("--case_start", type=int, required=True)
    p.add_argument("--case_end", type=int, required=True)

    p.add_argument("--max_workers", type=int, default=120)
    p.add_argument("--thread_limit", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry_run", action="store_true")

    p.add_argument("--dataset_seed_angles", type=int, default=20260114)
    p.add_argument("--dataset_seed_sparsity", type=int, default=20260115)
    p.add_argument("--dataset_seed_jitter", type=int, default=20260116)

    p.add_argument("--center_deg", type=float, default=90.0)
    p.add_argument("--half_range_deg", type=float, default=10.0)

    p.add_argument("--p", type=float, default=0.75)
    p.add_argument("--jitter_max", type=float, default=0.0)

    p.add_argument("--save_every", type=int, default=10)

    p.add_argument("--nsub_x", type=int, default=3)
    p.add_argument("--nsub_y", type=int, default=3)

    p.add_argument("--solver", type=str, default="direct", choices=["direct", "gmres"])

    return p.parse_args()

def main() -> None:
    args = parse_args()
    run_parallel_verify(
        split=args.split,
        angles_path=args.angles_path,
        sparsity_path=args.sparsity_path,
        jitter_path=args.jitter_path,
        forces_path=args.forces_path,
        results_root=args.results_root,
        case_start=args.case_start,
        case_end=args.case_end,
        max_workers=args.max_workers,
        thread_limit=args.thread_limit,
        force=args.force,
        dry_run=args.dry_run,
        dataset_seed_angles=args.dataset_seed_angles,
        dataset_seed_sparsity=args.dataset_seed_sparsity,
        dataset_seed_jitter=args.dataset_seed_jitter,
        center_deg=args.center_deg,
        half_range_deg=args.half_range_deg,
        p=args.p,
        jitter_max=args.jitter_max,
        save_every=args.save_every,
        nsub_x=args.nsub_x,
        nsub_y=args.nsub_y,
        solver=args.solver,
    )

if __name__ == "__main__":
    main()
