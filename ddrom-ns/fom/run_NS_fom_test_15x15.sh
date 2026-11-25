#!/usr/bin/env bash
set -euo pipefail

# ---------- user config ----------
SPLIT="test"

ANGLES_PATH="../bench/cases/angles_test_15x15_y90_pm10_sobol.npy"
# SPARSITY_PATH="../bench/cases/ang_sp_sparsity_test_15x15_p075_sig1.npy"
# JITTER_PATH="jitter_test_03x03_u02_sobol.npy"
# FORCE_PATH="forces_test_03x03_8_base_directions.npy"
# FORCE_PATH="mu_15by15_data_v1/mu_test.npy"

RESULTS_ROOT="../bench/bench_results_rel_r_tol/15x15/fom"

MAX_WORKERS=9
THREAD_LIMIT=1

DATASET_SEED_ANGLES=20260114
DATASET_SEED_SPARSITY=20260115
DATASET_SEED_JITTER=20260116

# CENTER_DEG=90.0
# HALF_RANGE_DEG=180.0

# JITTER_MAX=0.2

CASE_START=1
CASE_END=10   # exclusive

SAVE_EVERY=1

NSUB_X=15
NSUB_Y=15

SOLVER="gmres"

# P=0.75
# -------------------------------

export PYTHONUNBUFFERED=1

# Optional but safe: also limit threads from shell
export OMP_NUM_THREADS=${THREAD_LIMIT}
export MKL_NUM_THREADS=${THREAD_LIMIT}
export OPENBLAS_NUM_THREADS=${THREAD_LIMIT}
export NUMEXPR_NUM_THREADS=${THREAD_LIMIT}

echo "=================================================="
echo "[INFO] ${SPLIT} run"
echo "  cases       : ${CASE_START} .. $((CASE_END-1))"
echo "  workers     : ${MAX_WORKERS}"
echo "  angles      : ${ANGLES_PATH}"
# echo "  sparsity    : ${SPARSITY_PATH}"
# echo "  jitter      : ${JITTER_PATH}"
# echo "  forces      : ${FORCE_PATH}"
echo "  results_dir : ${RESULTS_ROOT}/${SPLIT}/"
echo "=================================================="

python run_NS_fom_parallel.py \
  --split "${SPLIT}" \
  --angles_path "${ANGLES_PATH}" \
  --results_root "${RESULTS_ROOT}" \
  --case_start "${CASE_START}" \
  --case_end "${CASE_END}" \
  --max_workers "${MAX_WORKERS}" \
  --thread_limit "${THREAD_LIMIT}" \
  --dataset_seed_angles "${DATASET_SEED_ANGLES}" \
  --dataset_seed_sparsity "${DATASET_SEED_SPARSITY}" \
  --dataset_seed_jitter "${DATASET_SEED_JITTER}" \
  --save_every "${SAVE_EVERY}" \
  --nsub_x "${NSUB_X}" \
  --nsub_y "${NSUB_Y}" \
  --solver "${SOLVER}" \
  --force

echo "[INFO] Done."