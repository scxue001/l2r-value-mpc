#!/usr/bin/env bash
#SBATCH --job-name=rloc-compare-place
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Official held-out controller comparison for task C on seed=500 (real model).
# Resumable: re-run with the same output directory to finish remaining runs.
# Usage: sbatch -A <account> -p n2c48m24 hpc/compare_place.sbatch
set -euo pipefail
source hpc/common.sh

ckpt=${RLOC_COMPARE_CKPT:-checkpoints/value_place_r35.pt}
out=${RLOC_COMPARE_OUT:-results/place_compare}

"$PY" scripts/compare_place.py \
  --ckpt "$ckpt" \
  --controllers 'scripted,goal only,L2R,V + goal only,V + L2R' \
  --horizons 5,10 \
  --episodes 32 \
  --max-steps 300 \
  --seed 500 \
  --controller-seed 1 \
  --out "$out"

echo "Completed compare_place in $out"
