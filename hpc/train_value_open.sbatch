#!/usr/bin/env bash
#SBATCH --job-name=rloc-train-open
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Fitted value iteration for task B.  Submit from the repo root:  sbatch hpc/train_value_open.sbatch
# Resumable: rerunning (or chaining with --dependency=afterany:<jobid>) continues from the last round,
# also from a checkpoints/value_open.resume.pt copied over from another machine.
set -euo pipefail
source hpc/common.sh
"$PY" scripts/train_value_open.py --resume "$@"
