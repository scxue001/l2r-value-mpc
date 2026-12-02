#!/usr/bin/env bash
# One-time setup on a cluster login node:  bash hpc/setup_env.sh
# Creates .venv (Python 3.11) in the repo with CPU-only torch and this package.
# Uses uv (it can fetch Python 3.11 itself if the cluster has no 3.11 module).
set -euo pipefail
cd "$(dirname "$0")/.."

# Cluster-specific modules, if any (edit or export RLOC_MODULES="python/3.11 ..." before running).
if [[ -n "${RLOC_MODULES:-}" ]] && command -v module >/dev/null 2>&1; then
  module load ${RLOC_MODULES}
fi

if ! command -v uv >/dev/null 2>&1; then
  python3 -m pip install --user --quiet uv
  export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.11 .venv
# CPU-only torch (~200 MB) instead of the default CUDA build: everything here runs on CPUs.
uv pip install --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -e ".[dev]"

MUJOCO_GL=egl MPLBACKEND=Agg .venv/bin/python -m pytest -q
echo "setup done: .venv is ready"
