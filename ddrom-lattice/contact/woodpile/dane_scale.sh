#!/usr/bin/env bash
# Start under one srun task in the user's interactive Slurm allocation.
set -eo pipefail
cd "$(dirname "$0")"
if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_STEP_ID:-}" || "${SLURM_STEP_NUM_TASKS:-1}" != 1 ]]; then
    echo "Use one srun task on a compute node. See DANE.md." >&2
    exit 2
fi
if [[ "$(hostname -s)" =~ ^dane(1|2|3|4|5|6|7|16)$ ]]; then
    echo "Refusing to benchmark on a login node." >&2
    exit 2
fi
module load mkl/2022.1.0
source ../../../.venv/bin/activate
set -u
export OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MKL_DYNAMIC=FALSE MKL_INTERFACE_LAYER=LP64 WOODPILE_SOLVER=pardiso
export WOODPILE_GRID=uniform2 PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/woodpile-mpl-${USER}-${SLURM_JOB_ID}"
umask 077
pitches="${1:-4}"
case "$pitches" in 2|4|8) ;; *) echo "Use 2, 4 or 8 pitches"; exit 2;; esac
limit="${SLURM_CPUS_PER_TASK:?Request cores with srun -c}"
if (( limit < 2 )); then echo "At least two cores required"; exit 2; fi
out="runs/dane-${SLURM_JOB_ID}-${SLURM_STEP_ID}-p$pitches"
mkdir -p runs
mkdir "$out"
exec > >(tee "$out/console.log") 2>&1
echo "Output in $PWD/$out"
echo "Node $(hostname -s), ${limit} CPUs, bank ${SLURM_JOB_ACCOUNT:-unknown}"
counts=(1)
case "${2:-all}" in
    all)
        for n in 2 4 8 16 32; do
            if ((n<limit)); then counts+=("$n"); fi
        done ;;
    quick) ;;
    *) echo "Choose all or quick"; exit 2 ;;
esac
counts+=("$limit")
for n in "${counts[@]}"; do
    export WOODPILE_THREADS="$n"
    for solver in fem ddfem; do
        python scaling.py "$solver" "$out" --pitches "$pitches"
    done
done
python scaling.py compare "$out"
