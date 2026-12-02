"""Small runtime helpers so the scripts behave the same on a laptop and on an HPC node."""

from __future__ import annotations

import os
from pathlib import Path

import torch


def available_cpus() -> int:
    """CPUs this process may use.

    On a SLURM node ``os.cpu_count()`` is the whole machine, not the job's
    allocation, and oversubscribing it slows every job on the node.  Order:
    ``RLOC_THREADS`` (explicit override), ``SLURM_CPUS_PER_TASK``, the CPU
    affinity mask (Linux; respects cgroups / taskset), ``os.cpu_count()``.
    """
    for var in ("RLOC_THREADS", "SLURM_CPUS_PER_TASK"):
        v = os.environ.get(var)
        if v and v.isdigit() and int(v) > 0:
            return int(v)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # macOS
        return os.cpu_count() or 1


def setup_threads(n: int | None = None) -> int:
    """Use n threads (default: available_cpus()) for torch; returns n for the MuJoCo rollout pool."""
    n = n or available_cpus()
    torch.set_num_threads(n)
    return n


def atomic_save(obj, path: str | Path) -> None:
    """torch.save through a temporary file, so a job killed mid-write never leaves a broken checkpoint."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)
