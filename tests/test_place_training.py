"""Task-C checkpoint forks and paired continuation."""

import csv
import json
import subprocess
import sys

import pytest
import torch
import yaml

from rloc.eval.common import ROOT, load_config
from scripts import train_value_place
from scripts.ablate_place_rollouts import arm_configs
from scripts.train_value_place import file_identity


def test_arm_configs_only_change_rollout_length_between_arms():
    cfg = load_config(ROOT / "configs/panda_drawer_place.yaml")
    arms = arm_configs(cfg, 43)
    assert arms[50]["value"]["rollout_steps"] == 50
    assert arms[150] == {**arms[50], "value": {**arms[50]["value"], "rollout_steps": 150}}
    assert arms[50]["value"]["iterations"] == 43
    assert arms[50]["value"]["eval_every"] == 1
    assert cfg["value"]["iterations"] == 40
    assert cfg["value"]["eval_every"] == 5


def test_paired_continuation(tmp_path, monkeypatch):
    def run(script, *args, check=True):
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
                                cwd=ROOT, capture_output=True, text=True, timeout=45)
        if check:
            assert result.returncode == 0, result.stdout + result.stderr
        return result

    config = tmp_path / "baseline.yaml"
    cfg = load_config(ROOT / "configs/panda_drawer_place.yaml")
    cfg["mppi"]["num_samples"] = 2
    cfg["value"].update(iterations=1, hidden=[8], out_dim=4, ensemble_members=2, states_per_iter=8,
                        demo_frac=0, demo_anchor_frac=0, pretrain_steps=0, train_steps=1, batch_size=4,
                        anchor_states=2, anchor_pool=8, rollout_starts=1, rollout_horizon=1,
                        rollout_buffer=16, return_states=2, target_horizon=2, target_knots=2,
                        target_samples=2, target_iters=1, target_chunk=4, eval_horizon=1,
                        eval_episodes=1, eval_steps=1, heldout_states=2)
    config.write_text(yaml.safe_dump(cfg))
    ckpt = tmp_path / "baseline.pt"
    resume = ckpt.with_suffix(".resume.pt")
    history = tmp_path / "baseline" / "history.csv"
    trainer = ("train_value_place.py", "--config", config, "--ckpt", ckpt, "--out", history.parent, "--threads", 1)
    missing = run(*trainer, "--resume", check=False)
    assert missing.returncode and "resume checkpoint does not exist" in missing.stderr
    run(*trainer)
    baseline_id = file_identity(resume)
    collision = run(*trainer, "--resume-from", resume, "--iterations", 2, check=False)
    assert collision.returncode and "must be different" in collision.stderr

    run_dir = tmp_path / "experiment"
    launcher = ("ablate_place_rollouts.py", "--run-dir", run_dir, "--config", config, "--source", resume,
                "--source-round", 1, "--baseline", tmp_path / "baseline_r1.pt", "--history", history,
                "--additional-rounds", 1, "--threads", 1)
    run(*launcher, "--prepare-only")
    out_50 = run_dir / "rollout_50"
    ckpt_50 = out_50 / "checkpoints" / "value_place.pt"
    assert not ckpt_50.parent.exists()

    def interrupt(*args, **kwargs):
        raise RuntimeError("simulated interruption after committing the fork")

    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", ["train_value_place.py", "--config", str(out_50 / "config.yaml"),
                                    "--ckpt", str(ckpt_50), "--out", str(out_50), "--threads", "1",
                                    "--resume-from", str(resume)])
        patch.setattr(train_value_place, "setup_threads", lambda threads: threads)
        patch.setattr(train_value_place, "make_place_envs", interrupt)
        with pytest.raises(RuntimeError, match="simulated interruption"):
            train_value_place.main()
    inherited = torch.load(ckpt_50.with_suffix(".resume.pt"), weights_only=False)
    source = torch.load(resume, weights_only=False)
    assert inherited["rows"] == source["rows"]
    for key in ("gen", "buf_x", "buf_p"):
        assert torch.equal(inherited["fvi"][key], source["fvi"][key])

    run(*launcher)
    rerun = run(*launcher)
    assert rerun.stdout.count("completed through round 2") == 2
    assert file_identity(resume) == baseline_id

    for steps in (50, 150):
        out = run_dir / f"rollout_{steps}"
        fork = torch.load(out / "checkpoints" / "value_place.resume.pt", weights_only=False)
        assert fork["provenance"]["fork"] == {**baseline_id, "round": 1}
        assert len(fork["fvi"]["history"]) == 2
        assert int(next(iter(fork["fvi"]["opt"]["state"].values()))["step"]) == 2
        assert fork["fvi"]["buf_x"].shape[0] == 8
        assert fork["provenance"] == json.loads((out / "training_config.json").read_text())
        with (out / "history.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert [r["iteration"] for r in rows] == ["1", "2"]
        for key in ("rollout_s", "training_targets_s", "fit_s", "eval_bellman_s", "eval_rollout_s"):
            assert float(rows[-1][key]) > 0
