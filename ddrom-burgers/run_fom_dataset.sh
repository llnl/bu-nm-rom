#!/usr/bin/env bash

set -e

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate myenv

set -u
set -o pipefail

script_directory=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$script_directory"

max_jobs=${MAX_JOBS:-1}
if ! [[ $max_jobs =~ ^[1-9][0-9]*$ ]]; then
    echo "MAX_JOBS must be a positive integer, got: $max_jobs" >&2
    exit 2
fi

# Keep each FOM process single-threaded. Parallelism is across independent
# dataset cases, with at most MAX_JOBS processes running at once.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1

python_bin=$(command -v python) || {
    echo "python was not found after activating conda environment myenv" >&2
    exit 2
}
runner="$script_directory/run_fom.py"
if [ ! -f "$runner" ]; then
    echo "FOM runner was not found: $runner" >&2
    exit 2
fi

configs=()
for split in train validation test; do
    for config in "datasets/burgers_v2/$split"/case_*/config.json; do
        [ -f "$config" ] || continue
        configs+=("$config")
    done
done

if [ "${#configs[@]}" -eq 0 ]; then
    echo "No FOM configs found under datasets/burgers_v2" >&2
    exit 2
fi

echo "Running ${#configs[@]} FOM cases with up to $max_jobs concurrent jobs"

if printf '%s\0' "${configs[@]}" | xargs -0 -n 1 -P "$max_jobs" \
    "$BASH" -c '
        python_bin=$1
        runner=$2
        config=$3
        log_file=${config%/config.json}/run_fom.log

        printf "[START] %s\n" "$config"
        if "$python_bin" -u "$runner" "$config" >"$log_file" 2>&1; then
            printf "[OK] %s\n" "$config"
        else
            status=$?
            printf "[FAIL] %s (exit %d; log: %s)\n" \
                "$config" "$status" "$log_file" >&2
            # Exit 255 has special meaning to xargs and may stop the queue.
            # Normalize failures so every remaining case is still attempted.
            exit 1
        fi
    ' _ "$python_bin" "$runner"; then
    echo "All ${#configs[@]} FOM cases completed successfully"
else
    echo "One or more FOM cases failed; inspect the case run_fom.log files" >&2
    exit 1
fi
