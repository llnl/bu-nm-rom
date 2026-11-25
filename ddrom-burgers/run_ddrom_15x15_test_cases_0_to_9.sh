#!/usr/bin/env bash

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate myenv

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/pod_u_r16_v_r16/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/pod_u_r49_v_r49/case_${padded_number}/ddrom.json"
# done

for case_number in {0..9}; do
    printf -v padded_number '%06d' "$case_number"
    python run_ddrom.py \
        "configs/benchmarks/burgers_15x15_v2/pod_u_r53_v_r53/case_${padded_number}/ddrom.json"
done

for case_number in {0..9}; do
    printf -v padded_number '%06d' "$case_number"
    python run_ddrom.py \
        "configs/benchmarks/burgers_15x15_v2/pod_u_r61_v_r61/case_${padded_number}/ddrom.json"
done

for case_number in {0..9}; do
    printf -v padded_number '%06d' "$case_number"
    python run_ddrom.py \
        "configs/benchmarks/burgers_15x15_v2/pod_u_r65_v_r65/case_${padded_number}/ddrom.json"
done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/pod_u_r70_v_r70/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/pod_u_r80_v_r80/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/pod_u_r90_v_r90/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/pod_u_r120_v_r120/case_${padded_number}/ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_spch_v2/pod_u_r16_v_r16/case_${padded_number}/ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_spch_v2/pod_u_r49_v_r49/case_${padded_number}/ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_spch_v2/pod_u_r120_v_r120/case_${padded_number}/ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_periodic_v2/pod_u_r16_v_r16/case_${padded_number}/ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_periodic_v2/pod_u_r49_v_r49/case_${padded_number}/ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_periodic_v2/pod_u_r120_v_r120/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z5_v_z5/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z10_v_z10/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z10_v_z10_h300-200-100_maskknn_b75_db2/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_maskknn_b75_db2/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_maskknn_b75_db2/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z10_v_z10_h300-200-100_maskknn_b40_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_maskknn_b40_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_maskknn_b40_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_maskknn_b40_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_maskknn_b40_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z10_v_z10_h300-200-100_mask1band_b100_db2500/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_mask1band_b100_db2500/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_mask1band_b100_db2500/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_mask1band_b100_db2500/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_mask1band_b100_db2500/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_maskknn_b20_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_maskknn_b20_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_maskknn_b20_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_maskknn_b20_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_mask1band_b50_db1000/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_mask1band_b50_db1000/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_mask1band_b50_db1000/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_mask1band_b50_db1000/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_maskknn_b30_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_maskknn_b30_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_maskknn_b30_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_maskknn_b30_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z25_v_z25_h300-200-100_maskknn_b20_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z35_v_z35_h300-200-100_maskknn_b20_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z45_v_z45_h300-200-100_maskknn_b20_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_maskknn_b10_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z25_v_z25_h300-200-100_maskknn_b10_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_maskknn_b10_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z35_v_z35_h300-200-100_maskknn_b10_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_maskknn_b10_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z45_v_z45_h300-200-100_maskknn_b10_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_maskknn_b10_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_maskknn_b15_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z25_v_z25_h300-200-100_maskknn_b15_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_maskknn_b15_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z35_v_z35_h300-200-100_maskknn_b15_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_maskknn_b15_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z45_v_z45_h300-200-100_maskknn_b15_db1/case_${padded_number}/ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_maskknn_b15_db1/case_${padded_number}/ddrom.json"
# done