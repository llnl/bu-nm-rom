#!/usr/bin/env bash
# Run both 8 x 8 histories back-to-back using a completed scaling sweep.
set -eo pipefail
cd "$(dirname "$0")"
if [[ -z "${SLURM_JOB_ID:-}" || -z "${SLURM_STEP_ID:-}" || "${SLURM_STEP_NUM_TASKS:-1}" != 1 ]]; then
    echo "Run this script as a single srun task in the allocation." >&2
    exit 2
fi
if [[ "$(hostname -s)" =~ ^dane(1|2|3|4|5|6|7|16)$ ]]; then
    echo "Refusing to run on a login node." >&2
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
sweep="${1:?Pass the sweep directory under runs}"
[[ "$sweep" =~ ^dane-[0-9]+-[0-9]+-p8$ ]] || { echo "Invalid sweep name"; exit 2; }
measurements="runs/$sweep/scaling.json"
workers=$(python select_workers.py "$measurements" --output "runs/$sweep/scaling.csv")
if (( workers > SLURM_CPUS_PER_TASK )); then echo "Insufficient CPUs"; exit 2; fi
export WOODPILE_THREADS="$workers"
case_name="full8-${SLURM_JOB_ID}-${SLURM_STEP_ID}"
out="runs/$case_name"
[[ ! -e "$out" ]] || { echo "Case exists"; exit 2; }
log="runs/$case_name.log"
exec > >(tee "$log") 2>&1
echo "Starting $out on $(hostname -s) at $(date -Is), bank ${SLURM_JOB_ACCOUNT:-unknown}"
echo "Same core count for both paths: $workers from $sweep"
trap 'echo "Exit code $? at $(date -Is)"' EXIT
echo "Restoring pretrained components"
WOODPILE_CASE="$case_name" python pretrained.py restore pretrained
cp "$measurements" "$out/scaling.json"
cp "runs/$sweep/scaling.csv" "$out/scaling.csv"
sha256sum *.py *.sh *.c *.h ../self_contact/solid.py ../self_contact/hex.c schedule.json pretrained/* >"$out/inputs.sha256"
printf '%s\n' "job=$SLURM_JOB_ID" "step=$SLURM_STEP_ID" "host=$(hostname -s)" "workers=$workers" "sweep=$sweep" "backend=$WOODPILE_SOLVER" >"$out/run.txt"
echo "Adaptive DD-FEM through 50% at $(date -Is)"
bash run.sh predict "$case_name"
echo "Full FEM through 50% at $(date -Is)"
bash run.sh reference "$case_name"
echo "Reassemble contact states at $(date -Is)"
bash run.sh verify "$case_name"
echo "Check independent fields and reactions at $(date -Is)"
python validate_fields.py "$case_name"
test -s "$out/validation.json"
echo "Validated $out at $(date -Is)"
