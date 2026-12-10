#!/usr/bin/env bash
#SBATCH --job-name=rloc-train-open
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Fitted value iteration for task B.  Submit from the repo root:  sbatch hpc/train_value_open.sbatch
# Resumable: rerunning (or chaining with --dependency=afterany:<jobid>) continues from the last round,
# also from a checkpoints/value_open.resume.pt copied over from another machine.
#
# RLOC_TRAIN_SEED=<s> trains with value.seed = s instead of the config's 0 (network weights, sampled
# states, rollouts, psi and the monitor episodes; the demonstrations in checkpoints/open_demos.pt stay
# the same) into results/open_value_s<s>/ (checkpoints/value_open.pt, value_open_r<k>.pt, history.csv,
# learning_curve.png).  Without it, the job writes checkpoints/value_open.pt as before.  One job per seed;
# seeds share nothing and can run at the same time:
#   sbatch --export=ALL,RLOC_TRAIN_SEED=1 hpc/train_value_open.sbatch
#   sbatch --export=ALL,RLOC_TRAIN_SEED=2 hpc/train_value_open.sbatch
set -euo pipefail
source hpc/common.sh

args=()
if [[ -n "${RLOC_TRAIN_SEED:-}" ]]; then
  [[ "$RLOC_TRAIN_SEED" =~ ^[0-9]+$ ]] || { echo "RLOC_TRAIN_SEED must be a non-negative integer" >&2; exit 2; }
  root="results/open_value_s${RLOC_TRAIN_SEED}"
  mkdir -p "$root/checkpoints"
  args=(--set "seed=$RLOC_TRAIN_SEED" --ckpt "$root/checkpoints/value_open.pt" --out "$root")
  echo "training seed $RLOC_TRAIN_SEED into $root"
fi
"$PY" scripts/train_value_open.py --resume ${args[@]+"${args[@]}"} "$@"
