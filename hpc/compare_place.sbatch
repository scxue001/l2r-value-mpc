#!/usr/bin/env bash
#SBATCH --job-name=rloc-compare-place
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Official held-out controller comparison for task C on seed=500 (real model; RLOC_COMPARE_SEED changes it).
# Resumable: re-run with the same output directory to finish remaining runs.
#
# Single-node (all controllers into results/place_compare):
#   sbatch -A <account> -p n2c48m24 hpc/compare_place.sbatch
# One controller per array task (results/place_compare/parts/<0..4>):
#   sbatch --array=0-4 -A <account> -p n2c48m24 hpc/compare_place.sbatch
# One (controller, H) cell per array task, the fastest way to run the full horizon sweep: every cell
# runs on its own node, so the sweep takes as long as its slowest cell (H = 40).  List the cells and
# the --array range first, then submit; outputs go to <out>/cells/<controller>_H<H>/:
#   RLOC_COMPARE_MODE=cells bash hpc/compare_place.sbatch list
#   sbatch --array=0-<N-1> -A <account> -p n2c48m24 --export=ALL,RLOC_COMPARE_MODE=cells hpc/compare_place.sbatch
# Merge and plot afterwards with scripts/merge_place_compare.py.
#
# Environment:
#   RLOC_COMPARE_CKPT         value checkpoint of the "V + ..." controllers (default r35)
#   RLOC_COMPARE_OUT          output directory (default results/place_compare)
#   RLOC_COMPARE_CONTROLLERS  comma-separated controllers (default: all six)
#   RLOC_COMPARE_HORIZONS     comma-separated horizons (default 5,10; cells mode: 1,2,3,5,10,20,40)
#   RLOC_COMPARE_REG          e.g. "hand_tilt=2": fixed planner regularizer for every MPC controller, as
#                             used to train a *_tilt arm of hpc/train_place_v2.sbatch (baselines get it too)
#   RLOC_COMPARE_STARTS       e.g. data/handoff_b_scripted_seed500.json: start where task B stopped
#                             (scripts/make_b_handoff.py); use a separate RLOC_COMPARE_OUT
#   RLOC_COMPARE_HANDOFF_EXIT with RLOC_COMPARE_STARTS: hold | let_go | home (default: task B lets go of the
#                             handle and returns over the cabinet to task C's home pose)
#   RLOC_COMPARE_SEED         start-state seed (default 500, the held-out seed)
#   RLOC_COMPARE_EPISODES     episodes per cell (default 32)
#   RLOC_COMPARE_DRAWER       e.g. 0.175: task C's own starts with the drawer opened that far (metres) instead
#                             of at its 0.22 m stop
#   RLOC_COMPARE_SAMPLES      MPPI samples per control step (default: the config's 256)
#   RLOC_COMPARE_ROLLOUT_BUDGET  cells mode only, e.g. 1280: each cell gets budget / H samples, so every
#                             horizon simulates the same number of planner steps per control step
#                             (256 samples x H = 5 is 1280)
set -euo pipefail
source hpc/common.sh

stage=${1:-run}
mode=${RLOC_COMPARE_MODE:-controllers}
ckpt=${RLOC_COMPARE_CKPT:-checkpoints/value_place_r35.pt}
out=${RLOC_COMPARE_OUT:-results/place_compare}
controllers=${RLOC_COMPARE_CONTROLLERS:-'scripted,goal only,L2R,staged shaping,V + goal only,V + L2R'}
if [[ "$mode" == cells ]]; then
  horizons=${RLOC_COMPARE_HORIZONS:-1,2,3,5,10,20,40}
else
  horizons=${RLOC_COMPARE_HORIZONS:-5,10}
fi

if [[ "$mode" == cells ]]; then
  # cells: scripted once (no horizon), every other controller at every horizon
  CELL_C=() CELL_H=()
  IFS=, read -ra CS <<< "$controllers"
  IFS=, read -ra HS <<< "$horizons"
  for c in "${CS[@]}"; do
    if [[ "$c" == scripted ]]; then
      CELL_C+=("$c"); CELL_H+=("$(echo "${HS[0]}")")
    else
      for h in "${HS[@]}"; do CELL_C+=("$c"); CELL_H+=("$h"); done
    fi
  done
  if [[ "$stage" == list ]]; then
    for i in "${!CELL_C[@]}"; do
      if [[ "${CELL_C[$i]}" == scripted ]]; then echo "$i: scripted"
      elif [[ -n "${RLOC_COMPARE_ROLLOUT_BUDGET:-}" ]]; then
        echo "$i: ${CELL_C[$i]} H=${CELL_H[$i]} samples=$(( RLOC_COMPARE_ROLLOUT_BUDGET / CELL_H[$i] ))"
      else echo "$i: ${CELL_C[$i]} H=${CELL_H[$i]}"; fi
    done
    echo "submit with --array=0-$(( ${#CELL_C[@]} - 1 ))"
    exit 0
  fi
  i=${SLURM_ARRAY_TASK_ID:?cells mode needs an array task (or run with "list")}
  if (( i >= ${#CELL_C[@]} )); then echo "array index $i: only ${#CELL_C[@]} cells" >&2; exit 2; fi
  controllers=${CELL_C[$i]}
  horizons=${CELL_H[$i]}
  slug=$(echo "$controllers" | tr -cs 'A-Za-z0-9' '_' | sed 's/_*$//')
  if [[ "$controllers" == scripted ]]; then out="$out/cells/scripted"; else out="$out/cells/${slug}_H${horizons}"; fi
elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  IFS=, read -ra ALL_CONTROLLERS <<< "$controllers"
  controllers=${ALL_CONTROLLERS[$SLURM_ARRAY_TASK_ID]}
  out="$out/parts/$SLURM_ARRAY_TASK_ID"
fi

reg=()
[[ -n "${RLOC_COMPARE_REG:-}" ]] && reg=(--regularizer ${RLOC_COMPARE_REG})
[[ -n "${RLOC_COMPARE_STARTS:-}" ]] && reg+=(--starts-from "$RLOC_COMPARE_STARTS")
[[ -n "${RLOC_COMPARE_HANDOFF_EXIT:-}" ]] && reg+=(--handoff-exit "$RLOC_COMPARE_HANDOFF_EXIT")
[[ -n "${RLOC_COMPARE_DRAWER:-}" ]] && reg+=(--drawer-opening "$RLOC_COMPARE_DRAWER")
if [[ -n "${RLOC_COMPARE_ROLLOUT_BUDGET:-}" ]]; then
  if [[ "$mode" != cells || -n "${RLOC_COMPARE_SAMPLES:-}" ]]; then
    echo "RLOC_COMPARE_ROLLOUT_BUDGET needs RLOC_COMPARE_MODE=cells and no RLOC_COMPARE_SAMPLES" >&2; exit 2
  fi
  reg+=(--num-samples "$(( RLOC_COMPARE_ROLLOUT_BUDGET / horizons ))")
fi
[[ -n "${RLOC_COMPARE_SAMPLES:-}" ]] && reg+=(--num-samples "$RLOC_COMPARE_SAMPLES")

"$PY" scripts/compare_place.py \
  --ckpt "$ckpt" \
  --controllers "$controllers" \
  ${reg[@]+"${reg[@]}"} \
  --horizons "$horizons" \
  --episodes "${RLOC_COMPARE_EPISODES:-32}" \
  --max-steps 300 \
  --seed "${RLOC_COMPARE_SEED:-500}" \
  --controller-seed 1 \
  --out "$out"

echo "Completed compare_place ($controllers, H=$horizons) in $out"
