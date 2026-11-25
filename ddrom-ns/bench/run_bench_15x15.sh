#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1

# Run from ddrom-ns/bench:
#   cd ddrom-ns/bench

echo "[INFO] Host  : $(hostname)"
echo "[INFO] PWD   : $(pwd)"
echo "[INFO] Python: $(which python)"
echo

# ==========================
# FOM (Ground Truth)
# ==========================
# echo "========================================"
# echo "[RUN] FOM bench 15x15"
# echo "========================================"

# python run_NS_fom_bench.py \
#   --out_root bench_results_rel_r_tol  \
#   --nsub_x 15 --nsub_y 15 \
#   --solver gmres \
#   --angles_path cases/angles_test_15x15_y90_pm10_sobol.npy \
#   --case_start 7 --case_end 10

# ==========================
# DDROM - POD
# ==========================
# echo
# echo "========================================"
# echo "[RUN] DDROM bench 15x15 (POD sweeps)"
# echo "========================================"

# python run_NS_ddrom_bench.py \
#   --out_root bench_results_rel_r_tol \
#   --nsub_x 15 --nsub_y 15 \
#   --solver pcg \
#   --model_tag pod_u_r20_v_r17_p_r17 \
#   --u_model ../ddrom/models/nsub_03x03/pod/pod_u_r20.pkl \
#   --v_model ../ddrom/models/nsub_03x03/pod/pod_v_r17.pkl \
#   --p_model ../ddrom/models/nsub_03x03/pod/pod_p_r17.pkl \
#   --angles_path cases/angles_test_15x15_y90_pm10_sobol.npy \
#   --case_start 1 --case_end 10

# python run_NS_ddrom_bench.py \
#   --out_root bench_results_rel_r_tol \
#   --nsub_x 15 --nsub_y 15 \
#   --solver pcg \
#   --model_tag pod_u_r46_v_r42_p_r37 \
#   --u_model ../ddrom/models/nsub_03x03/pod/pod_u_r46.pkl \
#   --v_model ../ddrom/models/nsub_03x03/pod/pod_v_r42.pkl \
#   --p_model ../ddrom/models/nsub_03x03/pod/pod_p_r37.pkl \
#   --angles_path cases/angles_test_15x15_y90_pm10_sobol.npy \
#   --case_start 1 --case_end 10

# python run_NS_ddrom_bench.py \
#   --out_root bench_results_rel_r_tol \
#   --nsub_x 15 --nsub_y 15 \
#   --solver pcg \
#   --model_tag pod_u_r87_v_r79_p_r67 \
#   --u_model ../ddrom/models/nsub_03x03/pod/pod_u_r87.pkl \
#   --v_model ../ddrom/models/nsub_03x03/pod/pod_v_r79.pkl \
#   --p_model ../ddrom/models/nsub_03x03/pod/pod_p_r67.pkl \
#   --angles_path cases/angles_test_15x15_y90_pm10_sobol.npy \
#   --case_start 1 --case_end 10

# ==========================
# DDROM - AE
# ==========================
# echo
# echo "========================================"
# echo "[RUN] DDROM bench 15x15 (AE sweeps)"
# echo "========================================"

# python run_NS_ddrom_bench.py \
#   --out_root bench_results_rel_r_tol \
#   --nsub_x 15 --nsub_y 15 \
#   --solver pcg \
#   --model_tag ae_u_z5_ae_v_z5_ae_p_z5 \
#   --u_model ../ddrom/models/nsub_03x03/ae/ae_u_dense-prune_actsilu_h400_z5_b100_db10_k5_AE_scaled.pkl \
#   --v_model ../ddrom/models/nsub_03x03/ae/ae_v_dense-prune_actsilu_h400_z5_b100_db10_k5_AE_scaled.pkl \
#   --p_model ../ddrom/models/nsub_03x03/ae/ae_p_dense-prune_actsilu_h400_z5_b100_db10_k5_AE_scaled.pkl \
#   --angles_path cases/angles_test_15x15_y90_pm10_sobol.npy \
#   --case_start 1 --case_end 10

# python run_NS_ddrom_bench.py \
#   --out_root bench_results_rel_r_tol \
#   --nsub_x 15 --nsub_y 15 \
#   --solver pcg \
#   --model_tag ae_u_z7_ae_v_z7_ae_p_z7 \
#   --u_model ../ddrom/models/nsub_03x03/ae/ae_u_dense-prune_actsilu_h560_z7_b140_db14_k5_AE_scaled.pkl \
#   --v_model ../ddrom/models/nsub_03x03/ae/ae_v_dense-prune_actsilu_h560_z7_b140_db14_k5_AE_scaled.pkl \
#   --p_model ../ddrom/models/nsub_03x03/ae/ae_p_dense-prune_actsilu_h560_z7_b140_db14_k5_AE_scaled.pkl \
#   --angles_path cases/angles_test_15x15_y90_pm10_sobol.npy \
#   --case_start 1 --case_end 10
  
# python run_NS_ddrom_bench.py \
#   --out_root bench_results_rel_r_tol \
#   --nsub_x 15 --nsub_y 15 \
#   --solver pcg \
#   --model_tag ae_u_z10_ae_v_z10_ae_p_z10 \
#   --u_model ../ddrom/models/nsub_03x03/ae/ae_u_dense-prune_actsilu_h800_z10_b200_db20_k5_AE_scaled.pkl \
#   --v_model ../ddrom/models/nsub_03x03/ae/ae_v_dense-prune_actsilu_h800_z10_b200_db20_k5_AE_scaled.pkl \
#   --p_model ../ddrom/models/nsub_03x03/ae/ae_p_dense-prune_actsilu_h800_z10_b200_db20_k5_AE_scaled.pkl \
#   --angles_path cases/angles_test_15x15_y90_pm10_sobol.npy \
#   --case_start 1 --case_end 10

echo
echo "========================================"
echo "[DONE] All commands finished."
echo "========================================"