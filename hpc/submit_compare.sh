#!/usr/bin/env bash
# Submit the comparison array and a merge job that runs once all array tasks have finished.
# Usage (repo root):  bash hpc/submit_compare.sh [extra compare_push.py args, e.g. --horizons 1,3,5]
# To start only after training:  RLOC_AFTER=<train jobid> bash hpc/submit_compare.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
dep=()
[[ -n "${RLOC_AFTER:-}" ]] && dep=(--dependency="afterok:${RLOC_AFTER}")
array=$(sbatch --parsable "${dep[@]}" hpc/compare_push.sbatch "$@")
merge=$(sbatch --parsable --dependency="afterany:${array}" hpc/merge_compare.sbatch)
echo "comparison array ${array}, merge ${merge}"
