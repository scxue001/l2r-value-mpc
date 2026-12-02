#!/usr/bin/env bash
#SBATCH --job-name=rloc-compare-push
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x-%A_%a.out
# Controller comparison, one controller per array task (results/push_compare/parts/<i>).
# Use hpc/submit_compare.sh to also merge the parts when all tasks are done.
# Extra arguments are passed to the script, e.g.  --horizons 1,3,5
set -euo pipefail
source hpc/common.sh
CONTROLLERS=("goal only" "L2R" "push-point" "V + goal only" "V + L2R")
i=${SLURM_ARRAY_TASK_ID:-0}
"$PY" scripts/compare_push.py --controllers "${CONTROLLERS[$i]}" --out "results/push_compare/parts/$i" "$@"
