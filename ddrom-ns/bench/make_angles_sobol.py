# ddrom-NS/bench/make_angles_sobol.py
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import qmc


def _generate_sobol_angles(n: int, *, dim: int, low: float, high: float, seed: int, start_index: int) -> np.ndarray:
    sampler = qmc.Sobol(d=dim, scramble=False, seed=seed)
    if start_index > 0:
        sampler.fast_forward(start_index)
    x01 = sampler.random(n)
    return low + (high - low) * x01


def parse_args():
    ap = argparse.ArgumentParser("Generate Sobol angles .npy for bench")
    ap.add_argument("--nsub-x", type=int, required=True)
    ap.add_argument("--nsub-y", type=int, required=True)
    ap.add_argument("--num-cases", type=int, required=True)

    ap.add_argument("--low", type=float, default=80.0)
    ap.add_argument("--high", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=20260114)
    ap.add_argument("--start-index-base", type=int, default=10_000_000)

    ap.add_argument("--out", type=str, required=True, help="Output .npy path (will NOT overwrite unless --force).")
    ap.add_argument("--force", action="store_true", help="Overwrite if exists.")
    return ap.parse_args()


def main():
    args = parse_args()
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not args.force:
        raise FileExistsError(f"Refusing to overwrite existing file (use --force): {out_path}")

    dim = int(args.nsub_x) * int(args.nsub_y)
    angles = _generate_sobol_angles(
        int(args.num_cases),
        dim=dim,
        low=float(args.low),
        high=float(args.high),
        seed=int(args.seed),
        start_index=int(args.start_index_base),
    )
    np.save(out_path, angles)
    print(f"[OK] Saved angles: {angles.shape} -> {out_path}")


if __name__ == "__main__":
    main()

'''
python make_angles_sobol.py --nsub-x 3 --nsub-y 3 --num-cases 200 --out cases/angles_test_03x03_y90_pm10_sobol.npy
python make_angles_sobol.py --nsub-x 15 --nsub-y 15 --num-cases 10 --out cases/angles_test_15x15_y90_pm10_sobol.npy
python make_angles_sobol.py --nsub-x 3 --nsub-y 3 --num-cases 10 --low -180 --high 180 --out cases/angles_test_03x03_y90_pm180_sobol.npy --force
python make_angles_sobol.py --nsub-x 6 --nsub-y 6 --num-cases 10 --low -180 --high 180 --out cases/angles_test_06x06_y90_pm180_sobol.npy --force
python make_angles_sobol.py --nsub-x 15 --nsub-y 15 --num-cases 10 --low -180 --high 180 --out cases/angles_test_15x15_y90_pm180_sobol.npy --force

python make_angles_sobol.py --nsub-x 3 --nsub-y 3 --num-cases 1600 --start-index-base 0 --low 80 --high 100 --out cases/ang_sp_angles_train_03x03_y90_pm10_sobol.npy --force
python make_angles_sobol.py --nsub-x 3 --nsub-y 3 --num-cases 400 --start-index-base 1600 --low 80 --high 100 --out cases/ang_sp_angles_val_03x03_y90_pm10_sobol.npy --force
python make_angles_sobol.py --nsub-x 3 --nsub-y 3 --num-cases 200 --start-index-base 2000 --low 80 --high 100 --out cases/ang_sp_angles_test_03x03_y90_pm10_sobol.npy --force
python make_angles_sobol.py --nsub-x 15 --nsub-y 15 --num-cases 10 --start-index-base 0 --low 80 --high 100 --out cases/ang_sp_angles_test_15x15_y90_pm10_sobol.npy --force
'''