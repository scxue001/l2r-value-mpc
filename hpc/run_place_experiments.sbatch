#!/usr/bin/env bash
#SBATCH --job-name=rloc-place-experiments
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Submit from the repo root after unpacking/validating the input archive.
# Re-run with the same output path, CPU allocation and code to resume.
# Usage: sbatch hpc/run_place_experiments.sbatch [all|selection|diagnostics|ablation|validation]
# RLOC_PLACE_OUT changes the default results/place_hpc output directory.
set -euo pipefail
source hpc/common.sh

stage=${1:-all}
out=${RLOC_PLACE_OUT:-results/place_hpc}
case "$stage" in
  all|selection|diagnostics|ablation|validation) ;;
  *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
mkdir -p "$out"

if [[ "$stage" == all || "$stage" == selection ]]; then
  "$PY" scripts/eval_place_snapshots.py \
    checkpoints/value_place_r30.pt checkpoints/value_place_r35.pt checkpoints/value_place_r40.pt \
    --controllers 'V + goal only,V + L2R' --horizons 5,10 \
    --episodes 32 --max-steps 300 --seed 900 --controller-seed 1 \
    --out "$out/selection.csv"
fi

if [[ "$stage" == all || "$stage" == diagnostics ]]; then
  "$PY" scripts/diagnose_place_value.py \
    --ckpt checkpoints/value_place_r30.pt checkpoints/value_place_r40.pt \
    --horizon 5 10 --objective goal_only l2r --states-per-phase 8 \
    --threads "${RLOC_THREADS:-${SLURM_CPUS_PER_TASK:-8}}" \
    --out "$out/diagnostics"
fi

if [[ "$stage" == all || "$stage" == ablation ]]; then
  "$PY" scripts/ablate_place_rollouts.py --run-dir "$out/paired_rollouts_r40" \
    --additional-rounds 3
fi

if [[ "$stage" == all || "$stage" == validation ]]; then
  # Fixed H=5/goal-only endpoint for the rollout-length pilot. Do not select
  # a horizon using the test set. Seed 500 remains untouched for final testing.
  "$PY" scripts/eval_place_snapshots.py checkpoints/value_place_r40.pt \
    "$out/paired_rollouts_r40/rollout_50/checkpoints/value_place_r43.pt" \
    "$out/paired_rollouts_r40/rollout_150/checkpoints/value_place_r43.pt" \
    --controllers 'V + goal only' --horizons 5 \
    --episodes 32 --max-steps 300 --seed 900 --controller-seed 1 \
    --out "$out/pilot_validation.csv"
fi

echo "Completed $stage; return the output directory for review before final seed-500 testing."
