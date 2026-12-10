#!/usr/bin/env bash
#SBATCH --job-name=rloc-eval-open-seeds
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/%x-%A_%a.out
# Task B: held-out test of the value's training seeds.  One (controller, value) cell per array task,
# every cell on the same new start states, so the episodes pair across cells (scripts/pair_open_runs.py).
#
#   array task   controller        value
#   0, 1, 2      goal only, L2R, staged shaping   none
#   3, 4, 5      V + goal only     training seed 0, 1, 2
#   6, 7, 8      V + L2R           training seed 0, 1, 2
#
# Values (round RLOC_EVAL_ROUND, default 40, fixed before the runs):
#   seed 0  checkpoints/value_open_r<round>.pt              (the README's value; copy it over first)
#   seed s  results/open_value_s<s>/checkpoints/value_open_r<round>.pt   (hpc/train_value_open.sbatch)
#
# Settings (environment variables, defaults in brackets):
#   RLOC_EVAL_SEED      start states and MPPI seed, compare_open.py --seed [1]; the README's sweep used 0
#   RLOC_EVAL_EPISODES  episodes per cell [64]
#   RLOC_EVAL_HORIZONS  [3,5,10]
#   RLOC_EVAL_OUT       output folder [results/open_seeds]; parts/<cell>/ holds each task's run
#
#   sbatch -A <account> -p <partition> hpc/eval_open_seeds.sbatch
#   .venv/bin/python scripts/pair_open_runs.py results/open_seeds/parts --ref "goal only@3" "goal only@10" "L2R@3"
#
# Every task reads the code when it starts: don't git pull while tasks are queued or running.
set -euo pipefail
source hpc/common.sh

CONTROLLERS=("goal only" "L2R" "staged shaping"
             "V + goal only" "V + goal only" "V + goal only"
             "V + L2R" "V + L2R" "V + L2R")
VALUE_SEEDS=("" "" "" 0 1 2 0 1 2)
i=${SLURM_ARRAY_TASK_ID:-0}
(( i >= 0 && i < ${#CONTROLLERS[@]} )) || { echo "array task $i out of range 0-$(( ${#CONTROLLERS[@]} - 1 ))" >&2; exit 2; }
name=${CONTROLLERS[$i]}
vs=${VALUE_SEEDS[$i]}
round=${RLOC_EVAL_ROUND:-40}
out=${RLOC_EVAL_OUT:-results/open_seeds}

args=()
cell="${name// /_}"
cell="${cell//+/}"
if [[ -n "$vs" ]]; then
  if [[ "$vs" == 0 ]]; then
    ckpt="checkpoints/value_open_r${round}.pt"
  else
    ckpt="results/open_value_s${vs}/checkpoints/value_open_r${round}.pt"
  fi
  [[ -f "$ckpt" ]] || { echo "value of training seed $vs not found: $ckpt" >&2; exit 2; }
  args=(--ckpt "$ckpt")
  cell="${cell}_s${vs}"
fi

echo "cell $i: $name ${vs:+(value seed $vs, round $round)} -> $out/parts/$cell"
"$PY" scripts/compare_open.py --controllers "$name" \
  --seed "${RLOC_EVAL_SEED:-1}" --episodes "${RLOC_EVAL_EPISODES:-64}" --horizons "${RLOC_EVAL_HORIZONS:-3,5,10}" \
  --out "$out/parts/$cell" ${args[@]+"${args[@]}"} "$@"
