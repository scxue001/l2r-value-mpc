#!/usr/bin/env bash
#SBATCH --job-name=rloc-place-mid-demo
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Controlled 3-arm continuation from round 40 (checkpoints/value_place.resume.pt)
# for rounds 41-45 (eval_every=1):
#   control       normal home starts, keep inherited rollout replay buffer
#   reset_control normal home starts, reset rollout replay buffer
#   phase_starts  50% home starts + 50% stratified (lift/carry/lower/release), reset buffer
# Then evaluates r43/r45 of each arm against r35 on seed=900 (and optionally seed=700).
# Usage: sbatch -A <account> -p n2c48m24 hpc/train_place_mid_demo.sbatch [all|train|train_control|train_reset_control|train_phase_starts|eval|confirm]
set -euo pipefail
source hpc/common.sh

stage=${1:-all}
root=${RLOC_MID_DEMO_OUT:-results/place_mid_demo}
case "$stage" in
  all|train|train_control|train_reset_control|train_phase_starts|eval|confirm) ;;
  *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
mkdir -p "$root"

run_arm() {
  local arm=$1
  shift
  local dir="$root/$arm"
  local ckpt="$dir/checkpoints/value_place.pt"
  local resume="$dir/checkpoints/value_place.resume.pt"
  local -a extra=()
  mkdir -p "$dir"
  if [[ -f "$resume" ]]; then
    resume_args=(--resume)
    for arg in "$@"; do
      [[ "$arg" == "--reset-rollout-buffer" ]] || extra+=("$arg")
    done
  else
    resume_args=(--resume-from checkpoints/value_place.resume.pt)
    extra=("$@")
  fi
  "$PY" scripts/train_value_place.py \
    --ckpt "$ckpt" \
    --out "$dir" \
    --iterations 45 \
    --set eval_every=1 \
    "${resume_args[@]}" \
    "${extra[@]}"
}

if [[ "$stage" == all || "$stage" == train || "$stage" == train_control ]]; then
  run_arm control
fi

if [[ "$stage" == all || "$stage" == train || "$stage" == train_reset_control ]]; then
  run_arm reset_control --reset-rollout-buffer
fi

if [[ "$stage" == all || "$stage" == train || "$stage" == train_phase_starts ]]; then
  run_arm phase_starts --reset-rollout-buffer \
    --demo-start-frac 0.5 --demo-start-phases lift carry lower release
fi

if [[ "$stage" == all || "$stage" == eval ]]; then
  "$PY" scripts/eval_place_snapshots.py \
    checkpoints/value_place_r35.pt \
    "$root/control/checkpoints/value_place_r43.pt" \
    "$root/control/checkpoints/value_place_r45.pt" \
    "$root/reset_control/checkpoints/value_place_r43.pt" \
    "$root/reset_control/checkpoints/value_place_r45.pt" \
    "$root/phase_starts/checkpoints/value_place_r43.pt" \
    "$root/phase_starts/checkpoints/value_place_r45.pt" \
    --controllers 'V + goal only,V + L2R' --horizons 10 \
    --episodes 32 --max-steps 300 --seed 900 --controller-seed 1 \
    --out "$root/selection_seed900.csv"
fi

if [[ "$stage" == confirm ]]; then
  "$PY" scripts/eval_place_snapshots.py \
    checkpoints/value_place_r35.pt \
    "$root/control/checkpoints/value_place_r45.pt" \
    "$root/reset_control/checkpoints/value_place_r45.pt" \
    "$root/phase_starts/checkpoints/value_place_r45.pt" \
    --controllers 'V + goal only,V + L2R' --horizons 10 \
    --episodes 32 --max-steps 300 --seed 700 --controller-seed 1 \
    --out "$root/confirm_seed700.csv"
fi

echo "Completed $stage in $root"
