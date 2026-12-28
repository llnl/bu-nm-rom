#!/bin/bash
set -euo pipefail
export PYTHONPATH=experiments/rmi_dg_2d:runs/rmi_dg_fine_20261225:runs/rmi_dg_eqp_20261225:runs/rmi_dg_eqp2:runs/rmi_dg_eqp3
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
r=runs/rmi_pr_preflight/heldout
exec .venv/bin/python -Bu "$r/$1.py" "${@:2}"
