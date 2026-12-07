#!/usr/bin/env bash
#SBATCH --job-name=rloc-open-demos
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
# Scripted grasp-and-pull demonstrations for task-B value iteration (checkpoints/open_demos.pt, ~10 s).
# Run before hpc/train_value_open.sbatch.  Resumable: rerunning skips finished chunks.
set -euo pipefail
source hpc/common.sh
"$PY" scripts/collect_open_demos.py --resume "$@"
