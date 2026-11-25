#!/usr/bin/env bash

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate myenv


# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/pod_u_r16_v_r16/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/pod_u_r49_v_r49/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/pod_u_r120_v_r120/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_spch_v2/pod_u_r16_v_r16/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_spch_v2/pod_u_r49_v_r49/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_spch_v2/pod_u_r120_v_r120/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_periodic_v2/pod_u_r16_v_r16/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_periodic_v2/pod_u_r49_v_r49/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_periodic_v2/pod_u_r120_v_r120/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z5_v_z5/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z10_v_z10/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z10_v_z10_h300-200-100_maskknn_b75_db2/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_maskknn_b75_db2/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_maskknn_b75_db2/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z10_v_z10_h300-200-100_maskknn_b40_db1/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_maskknn_b40_db1/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_maskknn_b40_db1/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_maskknn_b40_db1/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_maskknn_b40_db1/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z10_v_z10_h300-200-100_mask1band_b100_db2500/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_mask1band_b100_db2500/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_mask1band_b100_db2500/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_mask1band_b100_db2500/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_mask1band_b100_db2500/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_maskknn_b20_db1/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_maskknn_b20_db1/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_maskknn_b20_db1/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_maskknn_b20_db1/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z20_v_z20_h300-200-100_mask1band_b50_db1000/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z30_v_z30_h300-200-100_mask1band_b50_db1000/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z40_v_z40_h300-200-100_mask1band_b50_db1000/case_${padded_number}/compare_fom_ddrom.json"
# done

# for case_number in {0..9}; do
#     printf -v padded_number '%06d' "$case_number"
#     python compare_fom_ddrom.py \
#         "configs/benchmarks/burgers_15x15_v2/ae_u_z50_v_z50_h300-200-100_mask1band_b50_db1000/case_${padded_number}/compare_fom_ddrom.json"
# done