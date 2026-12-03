#!/usr/bin/env bash
#SBATCH --job-name=rloc-push-snapshots
#SBATCH --cpus-per-task=24
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# Score every value snapshot of a training run on a separate episode set (pick the one to report).
# Arguments go to scripts/eval_push_snapshots.py, e.g.
#   sbatch hpc/eval_push_snapshots.sbatch checkpoints/value_push_ens_r*.pt --out results/push_snapshots_ens.csv
# Without sbatch:
#   nohup bash hpc/eval_push_snapshots.sbatch checkpoints/value_push_ens_r*.pt >> logs/push_snapshots.log 2>&1 &
# Resumable: snapshots already in the output CSV are skipped.
set -euo pipefail
source hpc/common.sh
"$PY" scripts/eval_push_snapshots.py "$@"
