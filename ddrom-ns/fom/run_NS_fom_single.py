# run_NS_fom_single.py
from NS_fom_core import run_fom_case
import numpy as np
import json
import os

def main():
    nsub_x=15
    nsub_y=15

    # solver="direct"
    solver="gmres"

    a=np.load(f"../bench/cases/angles_test_{nsub_x:02d}x{nsub_y:02d}_y90_pm10_sobol.npy")
    # b=np.load(f"../bench/cases/sparsity_test_{nsub_x:02d}x{nsub_y:02d}_p075_sig1.npy")
    # c=np.load(f"../bench/cases/jitter_test_{nsub_x:02d}x{nsub_y:02d}_u02_sobol.npy")
    # d=np.load(f"../bench/cases/forces_test_{nsub_x:02d}x{nsub_y:02d}.npy")
    # d=np.load(f"mu_{nsub_x:d}by{nsub_y:d}_data_v1/mu_test.npy")
    # angels_test = np.load(f"../bench/cases/angles_test_{nsub_x:02d}x{nsub_y:02d}_y90_pm10_sobol.npy")
    # sparsity_test = np.load(f"../bench/cases/sparsity_test_{nsub_x:02d}x{nsub_y:02d}_p075_sig1.npy")
    angles_deg=a[0]
    sparsity=None
    jitter=None
    forces=None

    # out_dir=f"../results_fom_sparsity_jitter_longer_horizon_{int(nsub_x)}x{int(nsub_y)}_{solver}_single_threading"
    out_dir=f"../results_fom_test_{int(nsub_x)}x{int(nsub_y)}_{solver}_single_threading"

    config = {
        "nx": 40*nsub_x,
        "ny": 40*nsub_y,
        "Lx": 1.0*nsub_x,
        "Ly": 1.0*nsub_y,
        "nt": 2,
        "dt": 1e-1,
        "save_every": 1, 
        "solver": solver,  # "direct" or "iterative" or "iterative_gmres"
        "verbose": True,
        "nu": 1e-4,
        "tau": 1e-4 * (1.0*nsub_x/(40*nsub_x-1)) ** 2,
        "nsub_x": nsub_x,
        "nsub_y": nsub_y,
        "center_box": (0.4, 0.6, 0.4, 0.6),
        "smooth": ("gauss", 0.06),
        # "smooth": ("sin2", 0.0),
        "apply_time_decay": True,
        "make_animation": True,
        "check_point_path": out_dir
    }

    print(
        f"[RUN] FOM single case | "
        f"nsub=({config['nsub_x']},{config['nsub_y']})"
    )

    summary = run_fom_case(
        angles_deg=angles_deg,
        sparsity=sparsity,
        jitter=jitter,
        forces=forces,
        out_dir=out_dir,
        config=config,
    )

    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[SAVE] summary written to {summary_path}")

if __name__ == "__main__":
    main()

'''
cd fom
python run_NS_fom_single.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 python run_NS_fom_single.py
nohup python -u run_NS_fom_single.py > fom_forces_test_3x3.out 2>&1 &
'''