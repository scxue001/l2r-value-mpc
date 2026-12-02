#!/usr/bin/env bash
#SBATCH --job-name=rloc-merge-compare
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.out
# Combine the comparison parts into results/push_compare/{horizon_sweep.csv, *.png}.
set -euo pipefail
source hpc/common.sh
"$PY" scripts/compare_push.py --merge results/push_compare/parts/* --out results/push_compare
