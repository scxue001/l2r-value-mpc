"""Task-C checkpoint forks and paired continuation."""

import csv
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import yaml

from rloc.core.demos import Demos
from rloc.eval.common import ROOT, load_config
from scripts import train_value_place
from scripts.ablate_place_rollouts import arm_configs
from scripts.train_value_place import file_identity, sample_rollout_starts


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


def test_sample_rollout_starts_respects_fraction_and_range():
    plan = SimpleNamespace(
        sample_start_states=lambda n, g, settle_steps=0: torch.full((n, 1), -1.0),
    )
    traj = torch.arange(12, dtype=torch.float32).reshape(1, 12, 1)
    demos = Demos(traj, torch.zeros(1, 11, 1), torch.tensor([10]), torch.zeros(1, 1))
    gen = torch.Generator().manual_seed(0)

    home_only = sample_rollout_starts(plan, demos, 6, gen, demo_start_frac=0.0)
    assert torch.equal(home_only, torch.full((6, 1), -1.0))

    mixed = sample_rollout_starts(plan, demos, 8, gen, demo_start_frac=0.75, demo_start_range=(0.2, 0.8))
    assert mixed.shape == (8, 1)
    assert torch.equal(mixed[:2], torch.full((2, 1), -1.0))
    assert ((mixed[2:] >= 2.0) & (mixed[2:] < 8.0)).all()

    pools = {"lift": torch.tensor([1, 2]), "release": torch.tensor([8, 9])}
    strat = sample_rollout_starts(plan, demos, 8, gen, demo_start_frac=0.5, phase_pools=pools)
    assert strat.shape == (8, 1)
    assert torch.equal(strat[:4], torch.full((4, 1), -1.0))
    assert ((strat[4:6] >= 1.0) & (strat[4:6] <= 2.0)).all()
    assert ((strat[6:8] >= 8.0) & (strat[6:8] <= 9.0)).all()


def test_mid_demo_rollout_fork_and_buffer_reset(tmp_path):
    def run(*args, check=True):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/train_value_place.py"), *map(str, args)],
                                cwd=ROOT, capture_output=True, text=True, timeout=45)
        if check:
            assert result.returncode == 0, result.stdout + result.stderr
        return result

    config = tmp_path / "cfg.yaml"
    cfg = load_config(ROOT / "configs/panda_drawer_place.yaml")
    cfg["mppi"]["num_samples"] = 2
    cfg["value"].update(iterations=1, hidden=[8], out_dim=4, ensemble_members=2, states_per_iter=8,
                        demo_frac=0, demo_anchor_frac=0, pretrain_steps=0, train_steps=1, batch_size=4,
                        anchor_states=2, anchor_pool=8, rollout_starts=2, rollout_steps=2, rollout_horizon=1,
                        rollout_buffer=16, return_states=2, target_horizon=2, target_knots=2,
                        target_samples=2, target_iters=1, target_chunk=4, eval_every=1, eval_horizon=1,
                        eval_episodes=1, eval_steps=1, heldout_states=2)
    config.write_text(yaml.safe_dump(cfg))

    demos_path = tmp_path / "demos.pt"
    from rloc.eval.place import make_place_envs

    plan, real, _ = make_place_envs(cfg, n_threads=1)
    try:
        x0 = plan.sample_start_states(2, torch.Generator().manual_seed(0), settle_steps=0)
    finally:
        plan.close()
        real.close()
    traj = x0[:, None].expand(2, 6, -1).clone()
    torch.save({
        "traj": traj, "ctrl": torch.zeros(2, 5, 8), "length": torch.tensor([5, 5]),
        "targets": torch.zeros(2, 3), "success": torch.tensor([True, True]),
    }, demos_path)

    bad = run("--config", config, "--reset-rollout-buffer", check=False)
    assert bad.returncode and "--reset-rollout-buffer requires --resume-from" in bad.stderr

    base_ckpt = tmp_path / "base.pt"
    run("--config", config, "--ckpt", base_ckpt, "--out", tmp_path / "base", "--threads", 1)
    base_resume = base_ckpt.with_suffix(".resume.pt")

    mid_ckpt = tmp_path / "mid.pt"
    mid_out = tmp_path / "mid"
    run("--config", config, "--ckpt", mid_ckpt, "--out", mid_out, "--threads", 1,
        "--demos", demos_path, "--resume-from", base_resume, "--iterations", 2,
        "--demo-start-frac", 0.5, "--demo-start-phases", "approach", "--reset-rollout-buffer",
        "--set", "lr=0.0003")
    state = torch.load(mid_ckpt.with_suffix(".resume.pt"), weights_only=False)
    assert state["provenance"]["fork"]["reset_rollout_buffer"] is True
    assert state["provenance"]["demo_starts"] == {"frac": 0.5, "phases": ["approach"]}
    assert state["fvi"]["opt"]["param_groups"][0]["lr"] == pytest.approx(0.0003)
    assert len(state["fvi"]["history"]) == 2
    assert state["fvi"]["buf_x"].shape[0] == 4  # cleared base buffer (4), then added round 2 only (4)

    mismatch = run("--config", config, "--ckpt", mid_ckpt, "--out", mid_out, "--threads", 1,
                   "--demos", demos_path, "--resume", "--iterations", 3, check=False)
    assert mismatch.returncode and "differ" in mismatch.stderr
    run("--config", config, "--ckpt", mid_ckpt, "--out", mid_out, "--threads", 1,
        "--demos", demos_path, "--resume", "--iterations", 3,
        "--demo-start-frac", 0.5, "--demo-start-phases", "approach", "--set", "lr=0.0003")
    state3 = torch.load(mid_ckpt.with_suffix(".resume.pt"), weights_only=False)
    assert state3["fvi"]["buf_x"].shape[0] == 8
    assert state3["fvi"]["opt"]["param_groups"][0]["lr"] == pytest.approx(0.0003)
