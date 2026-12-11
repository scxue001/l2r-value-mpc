#!/usr/bin/env bash
#SBATCH --job-name=rloc-open-llm
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
# Task B with rewards written by the LLM translator (scripts/compare_open_llm.py), one array task per cell:
#
#   array task 0     "oracle" and "V + oracle" once: they depend only on the instructions, not on the LLM
#   array task k>0   "LLM" and "V + LLM" for the k-th translation file
#
# Every cell uses the same --seed and --episodes, so episodes pair across cells and files.
# Needs the task B value (checkpoints/value_open.pt, hpc/train_value_open.sbatch) unless RLOC_LLM_CKPT is set.
#
# Settings (environment variables, defaults in brackets):
#   RLOC_LLM_FILES     space-separated translation files [every data/translations/open_*.json, sorted]
#   RLOC_LLM_HORIZONS  [3,5,10]
#   RLOC_LLM_SEED      start states and MPPI seed [1]
#   RLOC_LLM_EPISODES  episodes per instruction and cell [16]
#   RLOC_LLM_CKPT      value checkpoint [compare.value_ckpt of the config: checkpoints/value_open.pt]
#   RLOC_LLM_OUT       output folder [results/open_llm]; <out>/oracle/ and <out>/<file name>/
#   RLOC_LLM_CONTROLLERS  controllers of the array tasks k>0 [LLM,V + LLM]
#
# Diagnostic: the value fed psi with the palm weight at 0 (stage cost unchanged), tasks 1..N only,
# into its own folder so the main results stay as they are:
#   RLOC_LLM_CONTROLLERS='V(palm 0) + LLM' RLOC_LLM_OUT=results/open_llm_palm0 sbatch --array=1-<N> ... hpc/compare_open_llm.sbatch
#
# List the cells and the --array range first, then submit (repo root):
#   bash hpc/compare_open_llm.sbatch list
#   sbatch --array=0-<N> -A <account> -p <partition> hpc/compare_open_llm.sbatch
# After training:  sbatch --array=0-<N> --dependency=afterok:<train jobid> ... hpc/compare_open_llm.sbatch
#
# Every task reads the code when it starts: don't git pull while tasks are queued or running.
set -euo pipefail
source hpc/common.sh

if [[ -n "${RLOC_LLM_FILES:-}" ]]; then
  read -ra FILES <<< "$RLOC_LLM_FILES"
else
  FILES=()
  while IFS= read -r f; do FILES+=("$f"); done < <(ls data/translations/open_*.json 2>/dev/null | sort)
fi
(( ${#FILES[@]} > 0 )) || { echo "no translation files (data/translations/open_*.json or RLOC_LLM_FILES)" >&2; exit 2; }
for f in "${FILES[@]}"; do [[ -f "$f" ]] || { echo "not found: $f" >&2; exit 2; }; done
out=${RLOC_LLM_OUT:-results/open_llm}

if [[ "${1:-}" == list ]]; then
  echo "0: oracle, V + oracle  (instructions from ${FILES[0]})"
  for k in "${!FILES[@]}"; do echo "$(( k + 1 )): ${RLOC_LLM_CONTROLLERS:-LLM,V + LLM}  ${FILES[$k]}"; done
  echo "submit with --array=0-${#FILES[@]}"
  exit 0
fi

i=${SLURM_ARRAY_TASK_ID:?needs an array task (or run with "list")}
(( i >= 0 && i <= ${#FILES[@]} )) || { echo "array task $i out of range 0-${#FILES[@]}" >&2; exit 2; }
if (( i == 0 )); then
  file=${FILES[0]}; controllers="oracle,V + oracle"; dest="$out/oracle"
else
  file=${FILES[$(( i - 1 ))]}; controllers="${RLOC_LLM_CONTROLLERS:-LLM,V + LLM}"; dest="$out/$(basename "$file" .json)"
fi
args=()
[[ -n "${RLOC_LLM_CKPT:-}" ]] && args=(--ckpt "$RLOC_LLM_CKPT")

echo "cell $i: $controllers on $file -> $dest"
"$PY" scripts/compare_open_llm.py --translations "$file" --controllers "$controllers" \
  --horizons "${RLOC_LLM_HORIZONS:-3,5,10}" --seed "${RLOC_LLM_SEED:-1}" --episodes "${RLOC_LLM_EPISODES:-16}" \
  --out "$dest" ${args[@]+"${args[@]}"} "$@"
