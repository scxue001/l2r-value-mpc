#!/usr/bin/env bash
#SBATCH --job-name=rloc-push-demos
#SBATCH --cpus-per-task=24
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Long-horizon demonstrations for task-A value iteration (checkpoints/push_demos.pt).
# Run before hpc/train_value_push.sbatch.  Resumable: rerunning skips finished chunks.
# Without sbatch:  nohup bash hpc/collect_push_demos.sbatch >> logs/push_demos.log 2>&1 &
set -euo pipefail
source hpc/common.sh
"$PY" scripts/collect_push_demos.py --resume "$@"
