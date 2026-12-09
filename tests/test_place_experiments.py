"""Experiment provenance, paired starts and trajectory diagnostics."""

from types import SimpleNamespace

import pytest
import torch

from rloc.eval.place_experiments import episode_records, resume_results, save_results, start_state_ids, summarize


def test_resume_requires_matching_manifest(tmp_path):
    state = tmp_path / "sweep.manifest.json"
    csvs = (tmp_path / "sweep.csv", tmp_path / "sweep.episodes.csv")
    manifest = {"config_sha256": "a", "checkpoint_sha256": {"run.pt": "b"}, "seed": 900, "max_steps": 300}
    results = {"0": {"episodes": [{"episode_id": "0000-test"}]}}
    assert resume_results(state, manifest, csvs) == {}

    csvs[0].touch()
    with pytest.raises(ValueError, match="is missing"):
        resume_results(state, manifest, csvs)

    save_results(state, manifest, results)
    assert resume_results(state, manifest, csvs) == results

    for key, value in [("config_sha256", "c"), ("checkpoint_sha256", {"run.pt": "d"}),
                       ("seed", 500), ("max_steps", 200)]:
        with pytest.raises(ValueError, match=key):
            resume_results(state, {**manifest, key: value}, csvs)


def test_episode_ids_distinguish_states_and_pairing():
    x = torch.tensor([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0]])
    ids = start_state_ids(x)
    assert len(set(ids)) == len(x)
    assert ids == start_state_ids(x.clone())
    updated = x.clone()
    updated[1, 0] += 0.1
    assert [old != new for old, new in zip(ids, start_state_ids(updated))] == [False, True, False]


def test_trajectory_progress_and_cost_ignore_frozen_terminal_states():
    def slot_rel(x):
        return x[..., 3:6] - x[..., 6:9]

    env = SimpleNamespace(
        dt=0.04, sl_box_pos=slice(3, 6), sl_palm=slice(0, 3),
        block_rel_slot=slot_rel,
        in_drawer=lambda x: (slot_rel(x).abs() < 0.01).all(-1),
        dropped=lambda x: x[..., 5] < -0.05,
        released=lambda x: (x[..., 9:12] == 0).all(-1),
        grasped=lambda x: (x[..., 9:11] > 0).all(-1),
    )
    reward = SimpleNamespace(stage_cost=lambda env, x, u, psi: torch.ones_like(x[..., 0]) * psi[..., 0])
    traj = torch.zeros(7, 6, 12)
    traj[..., 6] = 0.2  # slot x
    traj[1, 1:, 5] = -0.1  # off the table, then frozen at terminal two-finger contact
    traj[1, 1:, 9:11] = 1.0
    traj[2, 1:4, 9:11] = 1.0  # sustained contact, stationary block
    traj[3, 2, 5] = 0.07  # a lift far from the slot
    traj[4, 2, 3] = 0.2
    traj[4, 2, 5] = 0.07  # directly above the slot
    traj[5:, 2, 3] = 0.2  # at the drawer floor, no contact
    traj[6, 3:, 3] = 0.2
    stats = SimpleNamespace(
        traj=traj, ctrl=torch.zeros(7, 5, 1),
        steps=torch.tensor([5, 5, 5, 5, 5, 5, 4]),
        success=torch.tensor([False] * 6 + [True]),
        lifted=(traj[..., 5] > 0.03).any(1),
        final_dist=slot_rel(traj[:, -1]).norm(dim=-1),
        max_tilt=torch.zeros(7), table_steps=torch.zeros(7), cabinet_steps=torch.zeros(7),
        cost=torch.arange(7, dtype=torch.float32),
    )
    rows = episode_records(env, reward, stats, torch.full((7, 1), 2.0), start_state_ids(traj[:, 0]))
    assert [r["progress"] for r in rows] == [
        "no_block_contact",
        "block_contact_without_sustained_bilateral_contact",
        "sustained_bilateral_contact_without_lift",
        "lifted_without_reaching_slot",
        "above_slot_without_reaching_drawer",
        "in_drawer_without_success",
        "success",
    ]
    assert rows[1]["both_finger_contact"] and not rows[1]["sustained_bilateral_contact"]
    assert rows[1]["steps"] == 1 and rows[1]["dropped"]
    assert rows[5]["released_in_drawer"]
    assert [r["goal_only_cost"] for r in rows] == [10, 2, 10, 10, 10, 10, 8]
    assert [r["controller_stage_cost"] for r in rows] == list(range(7))
    assert summarize(rows)["mean_time_success"] == pytest.approx(0.16)


def _experiment_args(tmp_path, *extra):
    import argparse

    from rloc.eval.place_experiments import add_experiment_args

    parser = argparse.ArgumentParser()
    add_experiment_args(parser, "heldout")
    return parser.parse_args(["--episodes", "2", "--max-steps", "1", *extra])


@pytest.mark.parametrize("extra, match", [
    (["--drawer-opening", "0.175", "--starts-from", "data/handoff_b_scripted_seed500.json"], "task B's end states"),
    (["--drawer-opening", "0.3"], "within"),
    (["--num-samples", "0"], "positive"),
])
def test_experiment_options_are_checked_before_running(tmp_path, extra, match):
    from rloc.eval.place_experiments import run_experiment

    with pytest.raises(ValueError, match=match):
        run_experiment(_experiment_args(tmp_path, *extra), "heldout", [], tmp_path / "sweep.csv")
    assert not any(tmp_path.iterdir())  # rejected before anything is written


def test_drawer_opening_keeps_the_block_starts():
    """--drawer-opening changes only the drawer, so its episodes pair by index with the standard starts."""
    from rloc.envs.panda_drawer_place import PandaDrawerPlace, PandaDrawerPlaceConfig

    std, half = PandaDrawerPlace(n_threads=1), PandaDrawerPlace(PandaDrawerPlaceConfig(drawer_open_init=0.175),
                                                                n_threads=1)
    try:
        a = std.sample_start_states(4, torch.Generator().manual_seed(500))
        b = half.sample_start_states(4, torch.Generator().manual_seed(500))
        box = slice(std.sl_box_pos.start, std.sl_box_quat.stop)
        assert torch.equal(a[:, box], b[:, box])
        assert torch.allclose(b[:, std.i_drawer], torch.full((4,), 0.175))
        assert start_state_ids(a) != start_state_ids(b)
    finally:
        std.close()
        half.close()
