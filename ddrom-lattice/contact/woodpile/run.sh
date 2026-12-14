#!/usr/bin/env bash
# Set up independent paths for training, testing and full FEM verification.
set -euo pipefail
cd "$(dirname "$0")"
export WOODPILE_GRID=uniform2 WOODPILE_CASE="${2:-demo}"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
if [[ ! "$WOODPILE_CASE" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Use a case name with letters, digits, dashes or underscores." >&2
    exit 2
fi
root="runs/$WOODPILE_CASE"
v="$root/volume"
train() {
    if [[ -e "$root" ]]; then
        echo "Choose a new case name. $root already exists." >&2
        exit 2
    fi
    python refined_fem.py 2
    python refined_fem.py 4 --stop 0.45
    python refined_fem.py 4 --guard
    python refined_fem.py 6 --stop 0.3375
    python refined_fem.py 6 --resume --long-snap --stop 0.375
    python refined_fem.py 6 --guard --long-snap --stop 0.45
    python volume_pod.py --specific --guarded-sizes 4 6 --six-stop 0.45 --output "$v/all.npz"
    python volume_rule.py --basis "$v/all.npz" --output "$v/eqp_all.npz"
    python contact_coupon.py
}
reference() {
    python refined_fem.py 8 --stop 0.35
    python refined_fem.py 8 --guard --onset
}
predict() {
    python prefix.py
    python contact_pod.py --output "$v/guided" --late-coupon --probe-tol 0.0015 --rank 4 --budget 570 --sweeps 64
}
audit() {
    python check_contact_pod.py "$v/guided"
}
visualize() {
    python walkthrough.py --case "$root" --output "$root/figures"
}
case "${1:-all}" in
    pretrained) python pretrained.py restore pretrained; predict ;;
    train) train ;;
    predict) predict ;;
    reference) reference ;;
    verify) audit ;;
    figures) visualize ;;
    all) train; predict; reference; audit; visualize ;;
    *) echo "Usage: bash run.sh [pretrained|train|predict|reference|verify|figures|all] [case_name]" >&2; exit 2 ;;
esac
