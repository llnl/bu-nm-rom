#!/usr/bin/env bash
# Both solvers start from zero. The adaptive path reads only its own base states.
set -euo pipefail
cd "$(dirname "$0")"
export WOODPILE_GRID=uniform2 WOODPILE_CASE="${2:-demo16}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ ! "$WOODPILE_CASE" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Use letters, digits, dashes or underscores in the case name." >&2
    exit 2
fi
v="runs/$WOODPILE_CASE/volume"
predict() {
    python transfer16.py base
    python adaptive16.py
    python transfer16.py base --onset
}
reference() {
    python transfer16.py fem
    python transfer16.py fem --onset
}
figures() {
    python show_adaptive16.py --root "$v/adaptive16_run" --extract
}
case "${1:-check}" in
    check) python check16.py ;;
    archive) python show_adaptive16.py --output "$v/figures16" ;;
    pretrained) python pretrained.py restore pretrained; predict ;;
    train) bash run.sh train "$WOODPILE_CASE" ;;
    predict) predict ;;
    reference) reference ;;
    verify) python check_adaptive16.py ;;
    figures) figures ;;
    all)
        bash run.sh train "$WOODPILE_CASE"
        predict
        reference
        python check_adaptive16.py
        figures
        ;;
    *) echo "Usage: bash run16.sh [check|archive|pretrained|train|predict|reference|verify|figures|all] [case_name]" >&2; exit 2 ;;
esac
