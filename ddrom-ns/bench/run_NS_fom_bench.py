# ddrom-NS/bench/run_NS_fom_bench.py
from __future__ import annotations

import argparse
import json
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from pathlib import Path

import numpy as np

from fom.NS_fom_core import run_fom_case

def _bench_root() -> Path:
    # This file: ddrom-NS/bench/run_NS_fom_bench.py
    return Path(__file__).resolve().parent

def build_fom_config(*, nsub_x: int, nsub_y: int, solver) -> dict:
    # Derived sizes
    nx = int(nsub_x * 40)
    ny = int(nsub_y * 40)
    Lx = float(1.0 * nsub_x)
    Ly = float(1.0 * nsub_y)

    # Match your 3x3 example: tau = 1e-4*(3/119)^2 where 119 = nx-1 when nx=120
    nu = 1e-4
    tau = nu * (float(nsub_x) / float(nx - 1)) ** 2

    config = {
        "nx": nx,
        "ny": ny,
        "Lx": Lx,
        "Ly": Ly,
        "nt": 50,
        "dt": 1e-1,
        "save_every": 1,
        "solver":solver,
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
        "verbose": True,
    }
    return config


def parse_args():
    ap = argparse.ArgumentParser(description="Run FOM benchmark cases and save snapshots + summary.")
    ap.add_argument("--nsub_x", type=int, required=True)
    ap.add_argument("--nsub_y", type=int, required=True)
    ap.add_argument("--solver", type=str, default="direct", choices=["direct", "gmres"])

    ap.add_argument("--case_start", type=int, default=None)
    ap.add_argument("--case_end", type=int, default=None, help="exclusive end index")

    # angles set
    ap.add_argument("--angles_path", type=str, default=None)
    # sparsity and jitter
    ap.add_argument("--sparsity_path", type=str, default=None)
    ap.add_argument("--jitter_path", type=str, default=None)
    # forces path
    ap.add_argument("--forces_path", type=str, default=None)

    # output
    ap.add_argument(
        "--out_root",
        type=str,
        default=None,
        help="Defaults to bench/bench_results under this repo.",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    nsub_x, nsub_y = args.nsub_x, args.nsub_y
    solver = args.solver
    bench_root = _bench_root()
    out_root = Path(args.out_root).resolve() if args.out_root else (bench_root / "bench_results")

    config = build_fom_config(nsub_x=nsub_x, nsub_y=nsub_y, solver=solver)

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

    # Results go under bench/bench_results to avoid clobbering ddnm-rom/results_3x3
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
            
        out_dir = out_root / f"{nsub_x:02d}x{nsub_y:02d}" / "fom" / "test" / f"case_{case_id:06d}"
        out_dir.mkdir(parents=True, exist_ok=True)

        summary = run_fom_case(angles_deg=angles_deg, sparsity=sparsity, jitter=jitter, forces=forces, out_dir=str(out_dir), config=config)

        # Save summary (contains wall_s)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # Save some provenance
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
        }
        with open(out_dir / "bench_meta.json", "w") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()

'''
cd bench

python run_NS_fom_bench.py --nsub_x 3 --nsub_y 3 --angles_path cases/angles_test_03x03_y90_pm10_sobol.npy
python run_NS_fom_bench.py --nsub_x 3 --nsub_y 3 --angles_path cases/angles_test_03x03_y90_pm10_sobol.npy --case_start 0 --case_end 2

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_fom_bench.py \
--out_root bench_results_sparsity_jitter \
--nsub_x 15 --nsub_y 15 \
--solver gmres \
--angles_path cases/angles_test_15x15_y90_pm180_sobol.npy \
--sparsity_path cases/sparsity_test_15x15_p075_sig1.npy \
--jitter_path cases/jitter_test_15x15_u02_sobol.npy \
--case_start 0 --case_end 1

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_fom_bench.py \
--out_root bench_results_forces \
--nsub_x 3 --nsub_y 3 \
--solver direct \
--forces_path cases/forces_test_03x03.npy \
--case_start 0 --case_end 1

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 \
python run_NS_fom_bench.py \
--out_root bench_results_forces \
--nsub_x 15 --nsub_y 15 \
--solver gmres \
--forces_path cases/forces_test_15x15.npy \
--case_start 0 --case_end 1
'''