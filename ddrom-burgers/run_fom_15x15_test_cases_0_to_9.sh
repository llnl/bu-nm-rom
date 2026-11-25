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
#     python run_fom.py \
#         "datasets/burgers_15x15_v2/test/case_${padded_number}/config.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_fom.py \
#         "datasets/burgers_15x15_spdi_v2/test/case_${padded_number}/config.json"
# done

# for case_number in 0; do
#     printf -v padded_number '%06d' "$case_number"
#     python run_fom.py \
#         "datasets/burgers_15x15_periodic_v2/test/case_${padded_number}/config.json"
# done