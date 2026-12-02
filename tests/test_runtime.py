"""Helpers for running on clusters: CPU detection, atomic checkpoints, job-script syntax."""

import subprocess
from pathlib import Path

import pytest
import torch

from rloc.runtime import atomic_save, available_cpus

ROOT = Path(__file__).resolve().parents[1]


def test_available_cpus_respects_slurm_and_override(monkeypatch):
    monkeypatch.delenv("RLOC_THREADS", raising=False)
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "6")
    assert available_cpus() == 6
    monkeypatch.setenv("RLOC_THREADS", "3")
    assert available_cpus() == 3
    monkeypatch.delenv("RLOC_THREADS")
    monkeypatch.delenv("SLURM_CPUS_PER_TASK")
    assert available_cpus() >= 1


def test_atomic_save(tmp_path):
    p = tmp_path / "a.pt"
    atomic_save({"x": torch.ones(2)}, p)
    assert torch.equal(torch.load(p)["x"], torch.ones(2))
    assert not (tmp_path / "a.pt.tmp").exists()


@pytest.mark.parametrize("script", sorted((ROOT / "hpc").glob("*")), ids=lambda p: p.name)
def test_job_scripts_parse(script):
    r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
