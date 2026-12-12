#!/usr/bin/env bash
#SBATCH --job-name=rloc-train-push
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Fitted value iteration for task A.  Submit from the repo root:  sbatch hpc/train_value_push.sbatch
# Resumable: rerunning (or chaining with --dependency=afterany:<jobid>) continues from the last round.
# Extra arguments are passed to the script, e.g.  sbatch hpc/train_value_push.sbatch --iterations 60
#
# RLOC_TRAIN_SEED=<s> trains with value.seed = s instead of the config's 0 (network weights, sampled
# states, rollouts, psi and the monitor episodes; the demonstrations in checkpoints/push_demos.pt stay
# the same) into results/push_value_s<s>/ (checkpoints/value_push_ens.pt, value_push_ens_r<k>.pt,
# history.csv, learning_curve.png).  Seed 0 is the README's value, checkpoints/value_push_ens*.pt.
# One job per seed; seeds share nothing and can run at the same time:
#   sbatch --export=ALL,RLOC_TRAIN_SEED=1 hpc/train_value_push.sbatch
#   sbatch --export=ALL,RLOC_TRAIN_SEED=2 hpc/train_value_push.sbatch
set -euo pipefail
source hpc/common.sh

args=()
if [[ -n "${RLOC_TRAIN_SEED:-}" ]]; then
  [[ "$RLOC_TRAIN_SEED" =~ ^[0-9]+$ ]] || { echo "RLOC_TRAIN_SEED must be a non-negative integer" >&2; exit 2; }
  root="results/push_value_s${RLOC_TRAIN_SEED}"
  mkdir -p "$root/checkpoints"
  args=(--set "seed=$RLOC_TRAIN_SEED" --ckpt "$root/checkpoints/value_push_ens.pt" --out "$root")
  echo "training seed $RLOC_TRAIN_SEED into $root"
fi
"$PY" scripts/train_value_push.py --resume ${args[@]+"${args[@]}"} "$@"
