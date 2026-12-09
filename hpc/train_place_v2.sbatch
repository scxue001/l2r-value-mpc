#!/usr/bin/env bash
#SBATCH --job-name=rloc-place-v2
#SBATCH --cpus-per-task=24
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Task C: retrain the value from round 0 (not a continuation of r40), and evaluation-only checks
# of r35, after the r35 failure analysis on 16 local starts (seed 700, H = 10):
#
#  * Hand tilt.  Every "V + goal only" failure tilted the hand beyond 45 degrees (up to palm up);
#    no success went past 38.  place_v1 features of V contain no hand orientation at all.
#  * Hand on the drawer front.  Most "V + L2R" failures carried the block over the drawer, then
#    held it 4-5 cm above the floor until the time limit, the hand resting on the drawer's front
#    panel.  Successes in the same spot opened the gripper and let the block drop in.  The 2 s
#    on-policy rollouts from home starts never reach that phase, so V never learns it.
#
# Stages (first argument):
#   train       train ARM for RLOC_ITERS (40) rounds; re-submit to resume after a time limit
#   eval_array  selection of ARM's snapshots RLOC_ROUNDS (25 30 35 40), one per array task
#   tilt_r35    r35 with the hand_tilt planner regularizer, weights RLOC_TILT_WS (2 5), array 0-1
#   kappa       r35 with ensemble pessimism RLOC_KAPPAS (0.5 2), array 0-1
# All selections: seed 900, 32 episodes, H = 10, "V + goal only" and "V + L2R", as for r35.  The
# held-out seed 500 is used once, for the finally selected setting (hpc/compare_place.sbatch).
#
# ARM names combine (one job per arm; arms share nothing and can run at the same time):
#   v1 | v2   value features place_v1 (42-D, as r35) or place_v2 (49-D, + hand orientation)
#   _phase    37.5% of the on-policy rollouts start from demonstration states, stratified over
#             all 8 scripted phases (approach ... retreat), so rollouts reach carry/lower/release
#   _tilt     hand_tilt planner regularizer (weight RLOC_TILT_W, default 2) in targets, rollouts
#             and every evaluation of that arm
# e.g. ARM=v2_phase_tilt (both fixes), ARM=v1_phase_tilt (r35's features), ARM=v2_phase (no regularizer)
#
#   J=$(sbatch --parsable -A <account> -p n2c48m24 --export=ALL,ARM=v2_phase_tilt hpc/train_place_v2.sbatch train)
#   sbatch -A <account> -p n2c48m24 --export=ALL,ARM=v2_phase_tilt --dependency=afterok:$J --array=0-3 \
#          hpc/train_place_v2.sbatch eval_array
#   sbatch -A <account> -p n2c48m24 --array=0-1 --time=02:00:00 hpc/train_place_v2.sbatch tilt_r35
#
# Outputs: results/place_v2/<arm>/ (checkpoints, history.csv, selection_seed900_r<k>.csv),
# results/place_v2/tilt_r35/, results/place_v2/kappa_r35/.
#
# RLOC_TRAIN_SEED=<s> trains ARM with value.seed = s instead of the config's 0 (network weights,
# sampled states, rollouts, psi; the demonstrations stay the same) into results/place_v2/<arm>_s<s>/.
# Set it for train and for eval_array.  It repeats an arm with another training seed:
#   J=$(sbatch --parsable -A <account> -p n2c48m24 --export=ALL,ARM=v2_phase,RLOC_TRAIN_SEED=1 hpc/train_place_v2.sbatch train)
#   sbatch -A <account> -p n2c48m24 --export=ALL,ARM=v2_phase,RLOC_TRAIN_SEED=1 --dependency=afterok:$J --array=0-3 \
#          hpc/train_place_v2.sbatch eval_array
set -euo pipefail
source hpc/common.sh

stage=${1:-train}
arm=${ARM:-v2}
case "$arm" in
  v1*) feats=place_v1 ;;
  v2*) feats=place_v2 ;;
  *) echo "ARM must start with v1 or v2: $arm" >&2; exit 2 ;;
esac
reg=()
[[ "$arm" == *_tilt* ]] && reg=(--regularizer "hand_tilt=${RLOC_TILT_W:-2}")
starts=()
[[ "$arm" == *_phase* ]] && starts=(--demo-start-frac 0.375
  --demo-start-phases approach descend close lift carry lower release retreat)
root=${RLOC_V2_OUT:-results/place_v2}/$arm
seed=()
if [[ -n "${RLOC_TRAIN_SEED:-}" ]]; then
  [[ "$RLOC_TRAIN_SEED" =~ ^[0-9]+$ ]] || { echo "RLOC_TRAIN_SEED must be a non-negative integer" >&2; exit 2; }
  seed=(--set "seed=$RLOC_TRAIN_SEED")
  root="${root}_s${RLOC_TRAIN_SEED}"
fi
ckpt="$root/checkpoints/value_place.pt"
mkdir -p "$root/checkpoints"

case "$stage" in
  train)
    resume=()
    [[ -f "${ckpt%.pt}.resume.pt" ]] && resume=(--resume)
    "$PY" scripts/train_value_place.py \
      --ckpt "$ckpt" --out "$root" --iterations "${RLOC_ITERS:-40}" --features "$feats" \
      ${reg[@]+"${reg[@]}"} ${starts[@]+"${starts[@]}"} ${seed[@]+"${seed[@]}"} ${resume[@]+"${resume[@]}"}
    ;;
  eval_array)
    ROUNDS=(${RLOC_ROUNDS:-25 30 35 40})
    r=${ROUNDS[${SLURM_ARRAY_TASK_ID:-0}]}
    "$PY" scripts/eval_place_snapshots.py "$root/checkpoints/value_place_r${r}.pt" \
      --controllers 'V + goal only,V + L2R' --horizons 10 \
      --episodes 32 --max-steps 300 --seed 900 --controller-seed 1 ${reg[@]+"${reg[@]}"} \
      --out "$root/selection_seed900_r${r}.csv"
    ;;
  tilt_r35)
    # Evaluation-only: r35 (trained without it) with the hand_tilt planner regularizer at
    # weights RLOC_TILT_WS (default 2 5), one per array task; ARM is ignored.  Locally on 16
    # starts (seed 700): "V + L2R" 4/16 without it, 11/16 at weight 2, 8/16 at 5;
    # "V + goal only" 7/16, 4/16, 3/16.
    WS=(${RLOC_TILT_WS:-2 5})
    w=${WS[${SLURM_ARRAY_TASK_ID:-0}]}
    root=${RLOC_V2_OUT:-results/place_v2}/tilt_r35
    mkdir -p "$root"
    "$PY" scripts/eval_place_snapshots.py checkpoints/value_place_r35.pt --regularizer "hand_tilt=$w" \
      --controllers 'V + goal only,V + L2R' --horizons 10 \
      --episodes 32 --max-steps 300 --seed 900 --controller-seed 1 \
      --out "$root/selection_seed900_w${w}.csv"
    ;;
  kappa)
    # Evaluation-only: r35 with a different ensemble pessimism (V = mean + kappa * std; trained
    # with kappa = 1).  --array=0-1 runs kappa 0.5 and 2 (RLOC_KAPPAS); ARM is ignored.
    KAPPAS=(${RLOC_KAPPAS:-0.5 2})
    k=${KAPPAS[${SLURM_ARRAY_TASK_ID:-0}]}
    root=${RLOC_V2_OUT:-results/place_v2}/kappa_r35
    mkdir -p "$root"
    "$PY" scripts/eval_place_snapshots.py checkpoints/value_place_r35.pt --kappa "$k" \
      --controllers 'V + goal only,V + L2R' --horizons 10 \
      --episodes 32 --max-steps 300 --seed 900 --controller-seed 1 \
      --out "$root/selection_seed900_k${k}.csv"
    ;;
  *) echo "unknown stage: $stage" >&2; exit 2 ;;
esac
echo "Completed $stage ($arm) in $root"
