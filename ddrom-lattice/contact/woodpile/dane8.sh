#!/usr/bin/env bash
# Run as the single srun task of a user-created salloc command.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_STEP_ID:-}" || "${SLURM_CPUS_PER_TASK:-0}" != 32 ]]; then
    echo "Use one Slurm step with 32 CPUs. See DANE.md." >&2
    exit 2
fi
bash dane_scale.sh 8 all
exec /bin/bash dane_full8.sh "dane-${SLURM_JOB_ID}-${SLURM_STEP_ID}-p8"
