"""Task C environment (Franka Panda puts a block in a drawer): dynamics, gripper, drawer, reward, success."""

import math

import pytest
import torch

from rloc.core.mppi import MPPI, MPPIConfig
from rloc.envs.panda_drawer_place import GRIP_MAX, PandaDrawerPlace


@pytest.fixture(scope="module")
def env():
    e = PandaDrawerPlace(n_threads=2)
    yield e
    e.close()


@pytest.fixture(scope="module")
def x0(env):
    return env.sample_start_states(3, torch.Generator().manual_seed(0))


def test_layout_and_shapes(env, x0):
    assert (env.nq, env.nv, env.nu, env.nx) == (17, 16, 8, 55)
    assert x0.shape == (3, env.nx)
    xn = env.step(x0[None].expand(2, -1, -1), torch.zeros(2, 3, env.nu))
    assert xn.shape == (2, 3, env.nx)
    for name in ("palm", "block", "drawer_slot", "handle"):
        assert env.entity_pos(xn, name).shape == (2, 3, 3)
    for name in ("gripper", "drawer_opening"):
        assert env.entity_pos(xn, name).shape == (2, 3, 1)


def test_start_states(env, x0):
    c = env.cfg
    assert torch.allclose(env.drawer_opening(x0), torch.full((3,), c.drawer_open_init / c.drawer_max), atol=1e-3)
    assert torch.allclose(env.gripper_opening(x0), torch.ones(3), atol=0.02)
    b = x0[:, env.sl_box_pos]
    assert ((b[:, 0] >= c.start_x[0] - 1e-3) & (b[:, 0] <= c.start_x[1] + 1e-3)).all()
    assert (x0[:, env.sl_flags] == 0).all()  # nothing touches anything
    assert not env.placed(x0).any()


def test_hold_keeps_everything_still(env, x0):
    x = x0
    for _ in range(10):
        x = env.step(x, torch.zeros(3, env.nu))
    assert (x[:, env.sl_qpos] - x0[:, env.sl_qpos]).abs().max() < 1e-3  # start states are already settled
    assert x[:, env.sl_qvel].abs().max() < 1e-2


def test_features_match_forward_kinematics(env, x0):
    u = 0.5 * torch.ones(3, env.nu)
    x = env.step(x0, u)
    for i in range(3):
        ref = env.from_mjdata(env.to_mjdata(x[i]))
        assert torch.allclose(x[i, env.sl_palm], ref[env.sl_palm], atol=1e-5)
        assert torch.allclose(x[i, env.sl_slot], ref[env.sl_slot], atol=1e-5)
        assert torch.allclose(x[i, env.sl_handle], ref[env.sl_handle], atol=1e-5)
        assert torch.allclose(x[i, env.i_gref], ref[env.i_gref], atol=1e-6)  # g_ref survives the ctrl round trip


def test_batched_step_equals_sequential(env, x0):
    u = torch.randn(3, env.nu, generator=torch.Generator().manual_seed(1))
    xb = env.step(x0, u)
    for i in range(3):
        assert torch.allclose(xb[i], env.step(x0[i : i + 1], u[i : i + 1])[0], atol=1e-6)


def test_refs_integrate_and_clip(env, x0):
    u = torch.full((3, env.nu), 10.0)  # clamped to u_max / 1
    x = env.step(x0, u)
    expect = torch.minimum(x0[:, env.sl_qref] + env.dt * env.cfg.u_max, env.q_high)
    assert torch.allclose(x[:, env.sl_qref], expect, atol=1e-6)
    assert torch.allclose(x[:, env.i_gref], torch.full((3,), GRIP_MAX))  # already open: stays at the bound
    u = torch.zeros(3, env.nu)
    u[:, -1] = -1.0
    x = env.step(x0, u)
    assert torch.allclose(x[:, env.i_gref], torch.full((3,), GRIP_MAX - env.dt * env.cfg.grip_speed), atol=1e-6)


def test_slot_follows_drawer(env, x0):
    x = x0.clone()
    x[:, env.i_drawer] = torch.tensor([0.0, 0.1, env.cfg.drawer_max])
    x = env.refresh(x)
    assert torch.allclose(x[:, env.sl_slot], env.slot_at(x[:, env.i_drawer]), atol=1e-5)
    assert (x[1:, env.sl_slot][:, 0] < x[0, env.sl_slot][0]).all()  # opening moves it towards the robot (-x)


def test_sample_states(env):
    x = env.sample_states(16, torch.Generator().manual_seed(2))
    assert x.shape == (16, env.nx)
    assert (env._penetration(x) < 0.01).all()
    assert (env.entity_pos(x, "palm")[:, 2] > env.cfg.table_z).all()
    assert not env.dropped(x).any()
    assert env.in_drawer(x).any() and not env.in_drawer(x).all()  # both kinds of block placement


def test_block_rests_in_drawer(env, x0):
    """A block dropped at the slot stays there, counts as placed, and is not placed on the table."""
    x = env.refresh(env.place_in_drawer(x0))
    for _ in range(10):
        x = env.step(x, torch.zeros(3, env.nu))
    assert env.block_rel_slot(x).abs().max() < 2e-3  # rests on the drawer floor at the slot
    assert env.placed(x).all()
    close = PandaDrawerPlace(n_threads=1, require_closed=True)
    assert not close.placed(x).any()  # the drawer is still open
    close.close()


def test_reward_psi(env, x0):
    reward = PandaDrawerPlace.default_reward()
    psi = PandaDrawerPlace.make_psi(reward, {"block_to_slot": 5.0, "gripper": torch.tensor([0.0, 2.0, 3.0])},
                                    gripper_target=torch.tensor([1.0, 0.0, 1.0]), n=3)
    assert psi.shape == (3, reward.psi_dim)
    terms = reward.unpack(psi)
    assert torch.allclose(terms["gripper"][0], torch.tensor([0.0, 2.0, 3.0]))
    assert torch.allclose(terms["gripper"][1]["target"][:, 0], torch.tensor([1.0, 0.0, 1.0]))
    assert (terms["palm_to_block"][0] == 0).all()  # not listed -> disabled
    c = reward.stage_cost(env, x0, torch.zeros(3, env.nu), psi)
    assert c.shape == (3,) and torch.isfinite(c).all()


def test_value_features(env, x0):
    z = env.value_features(x0)
    assert z.shape == (3, PandaDrawerPlace.VALUE_FEATURE_DIM)
    assert torch.allclose(z[:, :3], x0[:, env.sl_box_pos] - x0[:, env.sl_slot])
    z2 = env.value_features(x0, "place_v2")
    assert z2.shape == (3, PandaDrawerPlace.VALUE_FEATURE_VERSIONS["place_v2"])
    assert torch.equal(z2[:, : z.shape[1]], z)  # v2 only appends
    with pytest.raises(ValueError):
        env.value_features(x0, "place_v9")


def test_hand_rot_matches_mujoco(env):
    import mujoco
    import numpy as np

    x = env.sample_states(16, torch.Generator().manual_seed(3))
    R = env.hand_rot(x)
    d, hand = mujoco.MjData(env.model), env.model.body("hand").id
    for i in range(len(x)):
        env.to_mjdata(x[i], d)
        np.testing.assert_allclose(R[i].numpy(), d.xmat[hand].reshape(3, 3), atol=1e-5)
    assert env.hand_rot(x[None].expand(2, -1, -1)).shape == (2, 16, 3, 3)


def test_v2_features_see_the_hand_yaw(env):
    """Turning the hand about the vertical leaves v1 unchanged but moves v2's relative yaw."""
    q0 = env.ik(torch.tensor([0.55, -0.2, 0.55]), yaw=0.0)
    q1 = env.ik(torch.tensor([0.55, -0.2, 0.55]), q0=q0, yaw=math.pi / 8)
    grip, drawer = torch.full((2,), GRIP_MAX), torch.full((2,), env.cfg.drawer_open_init)
    block = torch.tensor([[0.55, -0.2, 0.445, 1.0, 0.0, 0.0, 0.0]]).expand(2, -1)
    x = env.from_qpos(torch.stack([q0, q1]), grip, drawer, block)
    v1, v2 = env.value_features(x), env.value_features(x, "place_v2")
    assert (v1[0] - v1[1]).abs().max() < 1e-3
    rel = torch.atan2(v2[:, -3], v2[:, -4]) / 4  # relative yaw recovered from (cos 4d, sin 4d)
    assert abs(float(rel[0])) < 0.02 and abs(float(rel[1]) - math.pi / 8) < 0.02
    hand = torch.atan2(v2[:, -1], v2[:, -2]) / 2  # world yaw from (cos 2h, sin 2h)
    assert abs(float(hand[1] - hand[0]) - math.pi / 8) < 0.02
    assert torch.allclose(v2[:, -7:-4], torch.tensor([0.0, 0.0, -1.0]).expand(2, -1), atol=0.02)  # pointing down


def test_mppi_runs_on_env(env, x0):
    reward = PandaDrawerPlace.default_reward()
    psi = PandaDrawerPlace.make_psi(reward, {"block_to_slot": 5.0, "palm_to_block": 5.0, "effort": 0.01}, n=3)
    stage = lambda x, u, p: reward.stage_cost(env, x, u, p)  # noqa: E731
    mppi = MPPI(env.step, stage, env.u_low, env.u_high,
                MPPIConfig(horizon=3, num_samples=8, noise_sigma=0.5, update="best"),
                generator=torch.Generator().manual_seed(0))
    res = mppi.optimize(x0, psi)
    assert res.controls.shape == (3, 3, env.nu)
    assert torch.isfinite(res.best_cost).all()


def test_config_builds_envs():
    from rloc.eval.common import ROOT, load_config
    from rloc.eval.place import make_place_envs, make_place_psi

    cfg = load_config(ROOT / "configs" / "panda_drawer_place.yaml")
    plan, real, reward = make_place_envs(cfg, n_threads=1)
    assert plan.cfg.fidelity == "plan" and real.cfg.fidelity == "real"
    assert make_place_psi(reward, cfg["reward"]["l2r"], 2).shape == (2, reward.psi_dim)
    plan.close()
    real.close()
    with pytest.raises(KeyError):
        make_place_envs({"env": {"not_a_key": 1}})


def _goto(env, x, palm_target, steps, grip):
    """Drive q_ref towards the IK solution for palm_target (velocity-limited), gripper command grip."""
    q_t = env.ik(palm_target, x[0, :7])
    for _ in range(steps):
        u = torch.zeros(1, env.nu)
        u[0, :7] = ((q_t - x[0, env.sl_qref]) / env.dt).clamp(-env.cfg.u_max, env.cfg.u_max)
        u[0, 7] = grip
        x = env.step(x, u)
    return x


def test_scripted_pick_and_place(env, x0):
    """Grasp, lift, carry, release: the planner model must be able to hold the block (gripper servo, contact)."""
    x = x0[:1]
    b = x[0, env.sl_box_pos].clone()
    up = torch.tensor([0.0, 0.0, 0.15])
    x = _goto(env, x, b + up, 40, 1.0)
    x = _goto(env, x, b, 40, 1.0)
    x = _goto(env, x, b, 15, -1.0)
    assert env.grasped(x).all()
    x = _goto(env, x, b + up, 40, -1.0)
    assert env.grasped(x).all() and x[0, env.sl_box_pos][2] > b[2] + 0.12  # lifted, not slipped out
    slot = x[0, env.sl_slot].clone()
    x = _goto(env, x, slot + up, 60, -1.0)
    x = _goto(env, x, slot + torch.tensor([0.0, 0.0, 0.01]), 40, -1.0)
    assert not env.placed(x).any()  # still holding it
    x = _goto(env, x, slot + torch.tensor([0.0, 0.0, 0.01]), 15, 1.0)
    x = _goto(env, x, slot + up, 30, 1.0)
    assert env.placed(x).all()


# --------------------------------------------------------------------------- #
# episodes, controllers and value set-up (rloc/eval/place.py)
# --------------------------------------------------------------------------- #
class _Hold:
    """u = 0 controller (no MPC warm start)."""

    theta = None

    def reset(self):
        pass

    def act(self, x, psi):
        return torch.zeros(len(x), 8)


def test_run_place_episodes(env, x0):
    from rloc.eval.place import run_place_episodes

    reward = PandaDrawerPlace.default_reward()
    psi = PandaDrawerPlace.make_psi(reward, {"block_to_slot": 5.0}, n=3)
    x = x0.clone()
    x[1:] = env.refresh(env.place_in_drawer(x0[1:]))  # episodes 1 and 2 start placed -> succeed after t_hold
    hold = int(round(env.cfg.t_hold / env.dt))
    st = run_place_episodes(env, reward, _Hold(), x, psi, max_steps=hold + 2)
    assert st.success.tolist() == [False, True, True]
    assert st.steps[1:].tolist() == [hold, hold]
    assert st.traj.shape == (3, hold + 3, env.nx)
    assert torch.equal(st.traj[1, hold], st.traj[1, -1])  # finished episodes are frozen
    assert st.ctrl.shape == (3, hold + 2, env.nu)
    assert not st.grasped.any() and not st.lifted.any()
    assert torch.isfinite(st.cost).all()


def test_scripted_controller_places_blocks():
    """The demonstration controller works on the planner model (where the demonstrations are collected)."""
    from rloc.eval.place import ScriptedPlaceController, run_place_episodes

    e = PandaDrawerPlace(n_threads=2)
    reward = PandaDrawerPlace.default_reward()
    x0 = e.sample_start_states(4, torch.Generator().manual_seed(1))
    psi = PandaDrawerPlace.make_psi(reward, {"block_to_slot": 5.0}, n=4)
    ctrl = ScriptedPlaceController(e)
    st = run_place_episodes(e, reward, ctrl, x0, psi, max_steps=250)
    e.close()
    assert st.grasped.all() and st.lifted.all()
    assert int(st.success.sum()) >= 3
    assert (st.max_tilt < 30).all()


def test_scripted_phases_from_state(env, x0):
    from rloc.eval.place import ScriptedPlaceController

    ctrl = ScriptedPlaceController(env)
    u = ctrl.act(x0, None)
    assert u.shape == (3, env.nu) and (u[:, :7].abs() <= env.cfg.u_max + 1e-6).all()
    assert ctrl.last_phase == ["approach"] * 3
    assert (u[:, 7] == 1.0).all()  # gripper opens (it already is) while approaching
    x = env.refresh(env.place_in_drawer(x0))
    ctrl.act(x, None)
    assert ctrl.last_phase == ["retreat"] * 3  # block already in the drawer, not held


def test_place_controllers_and_value(env, x0):
    from rloc.eval.common import ROOT, load_config
    from rloc.eval.place import (ScriptedPlaceController, make_place_controller, make_place_value,
                                 make_value_psi_sampler, place_controller_psi)

    cfg = load_config(ROOT / "configs" / "panda_drawer_place.yaml")
    cfg["mppi"]["num_samples"] = 4
    reward = PandaDrawerPlace.default_reward()
    assert isinstance(make_place_controller(cfg, env, reward, "scripted"), ScriptedPlaceController)
    i_palm = reward._slices["palm_to_block"][0]
    assert (place_controller_psi(cfg, reward, "L2R", 3)[:, i_palm] > 0).all()
    assert (place_controller_psi(cfg, reward, "goal only", 3)[:, i_palm] == 0).all()
    psi = place_controller_psi(cfg, reward, "goal only", 3)
    assert make_place_controller(cfg, env, reward, "goal only", 2).act(x0, psi).shape == (3, env.nu)
    with pytest.raises(ValueError):
        make_place_controller(cfg, env, reward, "V + goal only", 2)

    sample = make_value_psi_sampler(cfg, reward)
    p = sample(64, torch.Generator().manual_seed(0))
    w = reward.unpack(p)
    lo, hi = cfg["value"]["slot_weight_range"]
    assert ((w["block_to_slot"][0] >= lo) & (w["block_to_slot"][0] <= hi)).all()
    assert (w["palm_to_block"][0] == 0).any() and (w["palm_to_block"][0] > 0).any()
    assert (w["gripper"][0] == 0).all()

    V = make_place_value(env, reward, hidden=[16], out_dim=4, members=2)
    V.set_normalization(x0, psi)
    assert V(x0, psi).shape == (3,)
    assert V(x0[None].expand(2, -1, -1), psi[None]).shape == (2, 3)  # MPPI broadcasts psi
    ctrl = make_place_controller(cfg, env, reward, "V + goal only", 2, net=V)
    assert ctrl.act(x0, psi).shape == (3, env.nu)


def test_hand_tilt_regularizer(env, x0):
    from rloc.eval.common import ROOT, load_config
    from rloc.eval.place import planner_stage_cost

    p = env.penalty(x0, "hand_tilt")  # home pose: the hand points straight down
    assert p.shape == (3,) and (p < 0.1).all()
    cfg = load_config(ROOT / "configs" / "panda_drawer_place.yaml")
    reward = PandaDrawerPlace.default_reward()
    psi = PandaDrawerPlace.make_psi(reward, cfg["reward"]["goal_only"], n=3)
    u = torch.zeros(3, env.nu)
    assert torch.equal(planner_stage_cost(cfg, env, reward)(x0, u, psi), reward.stage_cost(env, x0, u, psi))
    # a hand turned 90 degrees away from straight down costs more with the regularizer on
    x = x0.clone()
    x[:, 5] += math.pi / 2  # joint 6 swings the hand up
    assert (env.penalty(x, "hand_tilt") > 2).all()
    cfg["regularizers"] = {"hand_tilt": 5.0}
    extra = planner_stage_cost(cfg, env, reward)(x, u, psi) - reward.stage_cost(env, x, u, psi)
    assert (extra > 0).all()


def test_value_checkpoint_versions(env, x0, tmp_path):
    from rloc.eval.place import load_place_value, make_place_value

    reward = PandaDrawerPlace.default_reward()
    psi = PandaDrawerPlace.make_psi(reward, {"block_to_slot": 5.0}, n=3)
    for version in ("place_v1", "place_v2"):
        V = make_place_value(env, reward, hidden=[8], out_dim=4, members=2, features=version)
        V.set_normalization(x0, psi)
        ckpt = {"net_config": V.net.config(), "state_dict": V.net.state_dict()}
        if version != "place_v1":  # untagged checkpoints (r35 and earlier) are place_v1
            ckpt["features"] = version
        torch.save(ckpt, tmp_path / f"{version}.pt")
        loaded = load_place_value(tmp_path / f"{version}.pt", env, reward)
        assert torch.allclose(loaded(x0, psi), V(x0, psi))
        assert load_place_value(tmp_path / f"{version}.pt", env, reward, kappa=0.0).net.kappa == 0.0
    torch.save({**ckpt, "features": "place_v1"}, tmp_path / "mismatch.pt")  # v2 network tagged v1
    with pytest.raises(ValueError):
        load_place_value(tmp_path / "mismatch.pt", env, reward)


def test_staged_shaping_stages(env, x0):
    from rloc.eval.common import ROOT, load_config
    from rloc.eval.place import StagedPlaceShaping, make_place_controller, place_stage_flags, staged_shaping

    sh = StagedPlaceShaping()
    held, over = place_stage_flags(env, x0)
    assert not held.any() and not over.any()
    c0 = staged_shaping(env, x0, sh)  # block on the table, hand away: reach
    assert (c0 > 0).all()

    # block held low over the drawer floor at the slot: the stage cost asks to open the fingers
    slot = x0[0, env.sl_slot]
    q = env.ik(slot + torch.tensor([0.0, 0.0, 0.01]))
    block = torch.cat([slot + torch.tensor([0.0, 0.0, 0.01]), torch.tensor([1.0, 0.0, 0.0, 0.0])])
    x = env.from_qpos(q[None], torch.tensor([0.025]), torch.tensor([env.cfg.drawer_open_init]), block[None])
    x[:, env.i_gref] = 0.0  # finger target closed, fingers stopped by the block
    held, over = place_stage_flags(env, x)
    assert held.all() and over.all()
    closed = staged_shaping(env, x, sh)
    x_open = x.clone()
    x_open[:, env.i_gref] = GRIP_MAX
    assert (closed > staged_shaping(env, x_open, sh)).all()

    cfg = load_config(ROOT / "configs" / "panda_drawer_place.yaml")
    cfg["mppi"]["num_samples"] = 4
    reward = PandaDrawerPlace.default_reward()
    psi = PandaDrawerPlace.make_psi(reward, cfg["reward"]["goal_only"], n=3)
    assert make_place_controller(cfg, env, reward, "staged shaping", 2).act(x0, psi).shape == (3, env.nu)


def test_handoff_starts_from_task_b(env):
    """Task C starts where task B stopped (data/handoff_b_scripted_seed500.json): B's arm on the handle and the
    drawer as B left it, the block as in the standard starts.  Letting go opens the hand off the handle;
    going home brings the arm back to C's home pose without pushing the drawer shut."""
    import json
    from pathlib import Path

    from rloc.eval.place_experiments import HANDOFF_EXITS, handoff_starts

    data = json.loads((Path(__file__).resolve().parents[1] / "data/handoff_b_scripted_seed500.json").read_text())
    n = 2
    std = env.sample_start_states(n, torch.Generator().manual_seed(5))
    opened = torch.tensor(data["drawer"][:n])

    def starts(exit_):
        return handoff_starts(env, data, n, torch.Generator().manual_seed(5), **HANDOFF_EXITS[exit_])

    x = starts("hold")
    assert torch.allclose(x[:, env.sl_box_pos], std[:, env.sl_box_pos], atol=1e-3)
    assert torch.allclose(x[:, env.i_drawer], opened, atol=0.01)
    assert (x[:, env.sl_palm] - x[:, env.sl_handle]).norm(dim=-1).max() < 0.03  # still holding the handle
    assert (x[:, env.i_gref] < 0.3 * GRIP_MAX).all()
    y = starts("let_go")
    assert (y[:, env.i_fingers] > 0.5 * GRIP_MAX).all()
    assert (y[:, env.sl_palm] - y[:, env.sl_handle]).norm(dim=-1).min() > 0.04
    assert (y[:, env.i_drawer] > opened - 0.03).all()  # letting go does not push the drawer shut
    z = starts("home")
    assert (z[:, :7] - env.q_home).abs().max() < 0.02
    assert (z[:, env.sl_palm] - std[:, env.sl_palm]).norm(dim=-1).max() < 0.01
    assert (z[:, env.i_drawer] > opened - 0.03).all()  # nor does the way home
    assert torch.allclose(z[:, env.sl_box_pos], std[:, env.sl_box_pos], atol=1e-3)
    with pytest.raises(ValueError):
        handoff_starts(env, data, len(data["q_arm"]) + 1, torch.Generator().manual_seed(5))
