#!/usr/bin/env bash
#SBATCH --job-name=rloc-train-push
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Fitted value iteration for task A.  Submit from the repo root:  sbatch hpc/train_value_push.sbatch
# Resumable: rerunning (or chaining with --dependency=afterany:<jobid>) continues from the last round.
# Extra arguments are passed to the script, e.g.  sbatch hpc/train_value_push.sbatch --iterations 60
set -euo pipefail
source hpc/common.sh
"$PY" scripts/train_value_push.py --resume "$@"
