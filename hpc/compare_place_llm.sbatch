#!/usr/bin/env bash
#SBATCH --job-name=rloc-place-llm
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Task C with rewards written by the LLM translator (scripts/compare_place_llm.py).
#
# Every distinct (stage-cost weights, value weights, H) of all translation files together is one
# cell, run once; array task i runs cells i, i + N, i + 2N, ... (--shard i/N).  All cells write
# into the same folder, so translation files share the cells they have in common.  The tables
# come from a last run with --analyze-only (below), on the cluster or after copying the folder.
#
# Settings (environment variables, defaults in brackets):
#   RLOC_LLM_FILES      space-separated translation files [every data/translations/place_*.json, sorted]
#   RLOC_LLM_HORIZONS   [3,5,10]
#   RLOC_LLM_EPISODES   [32]
#   RLOC_LLM_SEED       start-state seed [the script's: eval.seed + 500 = 500, the held-out sweep's]
#   RLOC_LLM_CKPT       value checkpoint [results/place_v2/v2_phase/checkpoints/value_place_r40.pt]
#   RLOC_LLM_OUT        output folder [results/place_llm]
#   RLOC_LLM_SHARDS     N, the number of array tasks [8]
#   RLOC_LLM_CONTROLLERS  comma-separated subset [all: the LLM controllers, V(palm 0) + LLM included, and the references]
#
# List the cells, submit, then make the tables (repo root):
#   bash hpc/compare_place_llm.sbatch list
#   sbatch --array=0-7 -A <account> -p <partition> hpc/compare_place_llm.sbatch
#   bash hpc/compare_place_llm.sbatch analyze --reference results/place_final/cells
#
# Without Slurm (one node, the shards one after another, in the background):
#   mkdir -p logs; nohup bash -c 'for i in 0 1 2 3 4 5 6 7; do SLURM_ARRAY_TASK_ID=$i bash hpc/compare_place_llm.sbatch; done' >> logs/task_c_llm.log 2>&1 &
# then the same analyze line.  Cells already run are skipped, so the loop can be restarted.
#
# Every task reads the code when it starts: don't git pull while tasks are queued or running.
set -euo pipefail
source hpc/common.sh

if [[ -n "${RLOC_LLM_FILES:-}" ]]; then
  read -ra FILES <<< "$RLOC_LLM_FILES"
else
  FILES=()
  while IFS= read -r f; do FILES+=("$f"); done < <(ls data/translations/place_*.json 2>/dev/null | sort)
fi
(( ${#FILES[@]} > 0 )) || { echo "no translation files (data/translations/place_*.json or RLOC_LLM_FILES)" >&2; exit 2; }
for f in "${FILES[@]}"; do [[ -f "$f" ]] || { echo "not found: $f" >&2; exit 2; }; done
shards=${RLOC_LLM_SHARDS:-8}
args=(--translations "${FILES[@]}" --horizons "${RLOC_LLM_HORIZONS:-3,5,10}" --episodes "${RLOC_LLM_EPISODES:-32}"
      --ckpt "${RLOC_LLM_CKPT:-results/place_v2/v2_phase/checkpoints/value_place_r40.pt}"
      --out "${RLOC_LLM_OUT:-results/place_llm}")
[[ -n "${RLOC_LLM_SEED:-}" ]] && args+=(--seed "$RLOC_LLM_SEED")
[[ -n "${RLOC_LLM_CONTROLLERS:-}" ]] && args+=(--controllers "$RLOC_LLM_CONTROLLERS")

case "${1:-}" in
  list) "$PY" scripts/compare_place_llm.py "${args[@]}" --list; echo "submit with --array=0-$(( shards - 1 ))"; exit 0 ;;
  analyze) shift; "$PY" scripts/compare_place_llm.py "${args[@]}" --analyze-only "$@"; exit 0 ;;
esac

i=${SLURM_ARRAY_TASK_ID:?needs an array task (or run with "list" or "analyze")}
(( i >= 0 && i < shards )) || { echo "array task $i out of range 0-$(( shards - 1 ))" >&2; exit 2; }
echo "shard $i/$shards of ${#FILES[@]} translation files"
"$PY" scripts/compare_place_llm.py "${args[@]}" --shard "$i/$shards" "$@"
