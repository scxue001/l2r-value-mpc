#!/usr/bin/env bash
#SBATCH --job-name=rloc-place-refined
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Refined continuation from round 40 (checkpoints/value_place.resume.pt):
#   - keeps the 40k replay buffer (preserves early grasp coverage)
#   - lowers lr to 3e-4 (reduces round-to-round oscillation)
#   - mixes 37.5% phase-stratified demo starts (lift/carry/lower/release) + 62.5% home starts
#   - trains rounds 41-48 (eval_every=1) and evaluates r42/r44/r46/r48 against r35 on seed=900.
# Usage: sbatch -A <account> -p n2c48m24 hpc/train_place_refined.sbatch [all|train|eval|confirm]
set -euo pipefail
source hpc/common.sh

stage=${1:-all}
root=${RLOC_REFINED_OUT:-results/place_refined}
case "$stage" in
  all|train|eval|confirm) ;;
  *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
mkdir -p "$root"

ckpt="$root/checkpoints/value_place.pt"
resume="$root/checkpoints/value_place.resume.pt"

if [[ "$stage" == all || "$stage" == train ]]; then
  if [[ -f "$resume" ]]; then
    resume_args=(--resume)
  else
    resume_args=(--resume-from checkpoints/value_place.resume.pt)
  fi
  "$PY" scripts/train_value_place.py \
    --ckpt "$ckpt" \
    --out "$root" \
    --iterations 48 \
    --demo-start-frac 0.375 \
    --demo-start-phases lift carry lower release \
    --set eval_every=1 lr=0.0003 \
    "${resume_args[@]}"
fi

if [[ "$stage" == all || "$stage" == eval ]]; then
  "$PY" scripts/eval_place_snapshots.py \
    checkpoints/value_place_r35.pt \
    "$root/checkpoints/value_place_r42.pt" \
    "$root/checkpoints/value_place_r44.pt" \
    "$root/checkpoints/value_place_r46.pt" \
    "$root/checkpoints/value_place_r48.pt" \
    --controllers 'V + goal only,V + L2R' --horizons 10 \
    --episodes 32 --max-steps 300 --seed 900 --controller-seed 1 \
    --out "$root/selection_seed900.csv"
fi

if [[ "$stage" == confirm ]]; then
  "$PY" scripts/eval_place_snapshots.py \
    checkpoints/value_place_r35.pt \
    "$root/checkpoints/value_place_r46.pt" \
    "$root/checkpoints/value_place_r48.pt" \
    --controllers 'V + goal only,V + L2R' --horizons 10 \
    --episodes 32 --max-steps 300 --seed 700 --controller-seed 1 \
    --out "$root/confirm_seed700.csv"
fi

echo "Completed $stage in $root"
