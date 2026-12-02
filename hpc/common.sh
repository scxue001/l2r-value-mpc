# Sourced by the job scripts: environment for headless, CPU-only runs.
# The repo root.  Not SLURM_SUBMIT_DIR: interactive sessions (e.g. Open OnDemand) set it to
# their own folder.  The job scripts source this file as hpc/common.sh from the repo root
# (sbatch starts jobs in the submit directory), so its own path gives the root.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -n "${RLOC_MODULES:-}" ]] && command -v module >/dev/null 2>&1; then
  module load ${RLOC_MODULES}
fi
export MUJOCO_GL=egl          # no display on compute nodes
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1     # log lines appear in the job output immediately
# One thread pool per job: the scripts size it from SLURM_CPUS_PER_TASK (see rloc/runtime.py);
# stop BLAS/OpenMP from starting their own pools on top.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${RLOC_VENV:-.venv}/bin/python"
mkdir -p logs
echo "job ${SLURM_JOB_ID:-local} on $(hostname), cpus ${SLURM_CPUS_PER_TASK:-?}, $(date)"
