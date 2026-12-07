#!/usr/bin/env bash
#SBATCH --job-name=rloc-compare-open
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x-%A_%a.out
# Task-B controller comparison, one controller per array task (results/open_compare/parts/<i>).
# Merge afterwards:  .venv/bin/python scripts/compare_open.py --merge results/open_compare/parts/* --out results/open_compare
# The baselines (tasks 0-2) need no value:  sbatch --array=0-2 hpc/compare_open.sbatch
set -euo pipefail
source hpc/common.sh
CONTROLLERS=("goal only" "L2R" "staged shaping" "V + goal only" "V + L2R")
i=${SLURM_ARRAY_TASK_ID:-0}
"$PY" scripts/compare_open.py --controllers "${CONTROLLERS[$i]}" --out "results/open_compare/parts/$i" "$@"
