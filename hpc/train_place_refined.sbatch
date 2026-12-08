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
#   - trains rounds 41-48 and evaluates r42/r44/r46/r48 against r35 on seed=900.
#
# Single-node all-in-one:
#   sbatch -A <account> -p n2c48m24 hpc/train_place_refined.sbatch all
# Faster parallel eval after `train` (e.g. with RLOC_EVAL_EVERY=2):
#   J_TR=$(sbatch --parsable -A <account> -p n2c48m24 --export=ALL,RLOC_EVAL_EVERY=2 hpc/train_place_refined.sbatch train)
#   sbatch --dependency=afterok:$J_TR --array=0-3 -A <account> -p n2c48m24 hpc/train_place_refined.sbatch eval_array
set -euo pipefail
source hpc/common.sh

stage=${1:-all}
root=${RLOC_REFINED_OUT:-results/place_refined}
eval_every=${RLOC_EVAL_EVERY:-1}
case "$stage" in
  all|train|eval|eval_array|confirm) ;;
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
    --set "eval_every=$eval_every" lr=0.0003 \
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

if [[ "$stage" == eval_array ]]; then
  ROUNDS=(42 44 46 48)
  r=${ROUNDS[${SLURM_ARRAY_TASK_ID:-0}]}
  "$PY" scripts/eval_place_snapshots.py \
    "$root/checkpoints/value_place_r${r}.pt" \
    --controllers 'V + goal only,V + L2R' --horizons 10 \
    --episodes 32 --max-steps 300 --seed 900 --controller-seed 1 \
    --out "$root/selection_seed900_r${r}.csv"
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
