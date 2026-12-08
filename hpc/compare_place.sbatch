#!/usr/bin/env bash
#SBATCH --job-name=rloc-compare-place
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Official held-out controller comparison for task C on seed=500 (real model).
# Resumable: re-run with the same output directory to finish remaining runs.
#
# Single-node (all 5 controllers into results/place_compare):
#   sbatch -A <account> -p n2c48m24 hpc/compare_place.sbatch
# Fast 5-node array (1 controller per node into results/place_compare/parts/<0..4>):
#   sbatch --array=0-4 -A <account> -p n2c48m24 hpc/compare_place.sbatch
set -euo pipefail
source hpc/common.sh

ckpt=${RLOC_COMPARE_CKPT:-checkpoints/value_place_r35.pt}
out=${RLOC_COMPARE_OUT:-results/place_compare}
controllers=${RLOC_COMPARE_CONTROLLERS:-'scripted,goal only,L2R,V + goal only,V + L2R'}

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  ALL_CONTROLLERS=("scripted" "goal only" "L2R" "V + goal only" "V + L2R")
  controllers=${ALL_CONTROLLERS[$SLURM_ARRAY_TASK_ID]}
  out="$out/parts/$SLURM_ARRAY_TASK_ID"
fi

# RLOC_COMPARE_REG (e.g. "hand_tilt=5"): fixed planner regularizer for every MPC controller, as
# used to train a *_tilt arm of hpc/train_place_v2.sbatch (baselines get it too, for a fair table).
reg=()
[[ -n "${RLOC_COMPARE_REG:-}" ]] && reg=(--regularizer ${RLOC_COMPARE_REG})

"$PY" scripts/compare_place.py \
  --ckpt "$ckpt" \
  --controllers "$controllers" \
  ${reg[@]+"${reg[@]}"} \
  --horizons ${RLOC_COMPARE_HORIZONS:-5,10} \
  --episodes 32 \
  --max-steps 300 \
  --seed 500 \
  --controller-seed 1 \
  --out "$out"

echo "Completed compare_place ($controllers) in $out"
