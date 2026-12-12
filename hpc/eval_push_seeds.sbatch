#!/usr/bin/env bash
#SBATCH --job-name=rloc-eval-push-seeds
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --array=0-8
#SBATCH --output=logs/%x-%A_%a.out
# Task A: test of the value's training seeds on the held-out target region (targets in
# value.holdout_box, which no seed saw in training).  One (controller, value) cell per array task,
# every cell on the same new episodes, so the episodes pair across cells (scripts/pair_push_runs.py).
#
#   array task   controller        value
#   0, 1, 2      goal only, L2R, push-point   none
#   3, 4, 5      V + goal only     training seed 0, 1, 2
#   6, 7, 8      V + L2R           training seed 0, 1, 2
#
# Values (round RLOC_EVAL_ROUND, default 20 = the round the README's comparison uses):
#   seed 0  checkpoints/value_push_ens_r<round>.pt                      (the README's value)
#   seed s  results/push_value_s<s>/checkpoints/value_push_ens_r<round>.pt  (hpc/train_value_push.sbatch)
#
# Settings (environment variables, defaults in brackets):
#   RLOC_EVAL_SEED      episodes and MPPI seed, compare_push.py --seed [1]; the README's sweep used 0
#   RLOC_EVAL_EPISODES  episodes per cell [64]
#   RLOC_EVAL_HORIZONS  [3,5,10]
#   RLOC_EVAL_SETS      held-out, unseen or both (unseen,held-out) [held-out]
#   RLOC_EVAL_OUT       output folder [results/push_seeds]; parts/<cell>/ holds each task's run
#
#   sbatch -A <account> -p <partition> hpc/eval_push_seeds.sbatch
# Without sbatch (Open OnDemand), training seeds 1 and 2 and then the 9 cells, one after another:
#   mkdir -p logs; nohup bash -c 'for s in 1 2; do RLOC_TRAIN_SEED=$s bash hpc/train_value_push.sbatch; done; for i in 0 1 2 3 4 5 6 7 8; do SLURM_ARRAY_TASK_ID=$i RLOC_EVAL_SEED=1 RLOC_EVAL_EPISODES=64 RLOC_EVAL_HORIZONS=3,5,10 RLOC_EVAL_OUT=results/push_seeds bash hpc/eval_push_seeds.sbatch; done' >> logs/task_a_seeds.log 2>&1 &
#   .venv/bin/python scripts/pair_push_runs.py results/push_seeds/parts --plot results/push_seeds/seeds.png
#
# Every task reads the code when it starts: don't git pull while tasks are queued or running.
set -euo pipefail
source hpc/common.sh

CONTROLLERS=("goal only" "L2R" "push-point"
             "V + goal only" "V + goal only" "V + goal only"
             "V + L2R" "V + L2R" "V + L2R")
VALUE_SEEDS=("" "" "" 0 1 2 0 1 2)
i=${SLURM_ARRAY_TASK_ID:-0}
(( i >= 0 && i < ${#CONTROLLERS[@]} )) || { echo "array task $i out of range 0-$(( ${#CONTROLLERS[@]} - 1 ))" >&2; exit 2; }
name=${CONTROLLERS[$i]}
vs=${VALUE_SEEDS[$i]}
round=${RLOC_EVAL_ROUND:-20}
out=${RLOC_EVAL_OUT:-results/push_seeds}
horizons=${RLOC_EVAL_HORIZONS:-3,5,10}

args=()
cell="${name// /_}"
cell="${cell//+/}"
if [[ -n "$vs" ]]; then
  if [[ "$vs" == 0 ]]; then
    ckpt="checkpoints/value_push_ens_r${round}.pt"
  else
    ckpt="results/push_value_s${vs}/checkpoints/value_push_ens_r${round}.pt"
  fi
  [[ -f "$ckpt" ]] || { echo "value of training seed $vs not found: $ckpt" >&2; exit 2; }
  args=(--ckpt "$ckpt")
  cell="${cell}_s${vs}"
fi

echo "cell $i: $name ${vs:+(value seed $vs, round $round)} -> $out/parts/$cell"
# a finished cell (one row per episode, set and horizon) is skipped, so reruns only do what is left
n_sets=$(awk -F, '{print NF}' <<< "${RLOC_EVAL_SETS:-held-out}")
n_h=$(awk -F, '{print NF}' <<< "$horizons")
want=$(( ${RLOC_EVAL_EPISODES:-64} * n_sets * n_h ))
done_file="$out/parts/$cell/episodes.csv"
if [[ -f "$done_file" ]] && (( $(tail -n +2 "$done_file" | wc -l) >= want )); then
  echo "cell $i already finished ($want episodes in $done_file), skipping"
  exit 0
fi
"$PY" scripts/compare_push.py --controllers "$name" --sets "${RLOC_EVAL_SETS:-held-out}" \
  --seed "${RLOC_EVAL_SEED:-1}" --episodes "${RLOC_EVAL_EPISODES:-64}" \
  --horizons "$horizons" --heldout-horizons "$horizons" \
  --out "$out/parts/$cell" ${args[@]+"${args[@]}"} "$@"
