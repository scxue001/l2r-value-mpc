"""Task B environment (Franka Panda opens a drawer): dynamics, gripper, drawer, reward, success, controllers."""

import pytest
import torch

from rloc.core.mppi import MPPI, MPPIConfig
from rloc.envs.panda_drawer_open import GRIP_MAX, PandaDrawerOpen
from rloc.eval.common import ROOT, load_config, seeded
from rloc.eval.drawer import (OPEN_CONTROLLERS, ScriptedOpenController, make_open_controller, make_open_envs,
                              make_open_psi, make_open_value, make_value_psi_sampler, open_controller_psi,
                              run_open_episodes)


@pytest.fixture(scope="module")
def env():
    e = PandaDrawerOpen(n_threads=2)
    yield e
    e.close()


@pytest.fixture(scope="module")
def x0(env):
    return env.sample_start_states(3, torch.Generator().manual_seed(0))


@pytest.fixture(scope="module")
def cfg():
    return load_config(ROOT / "configs/panda_drawer_open.yaml")


def test_layout_and_shapes(env, x0):
    assert (env.nq, env.nv, env.nu, env.nx) == (10, 10, 8, 44)
    assert x0.shape == (3, env.nx)
    xn = env.step(x0[None].expand(2, -1, -1), torch.zeros(2, 3, env.nu))
    assert xn.shape == (2, 3, env.nx)
    for name in ("palm", "handle"):
        assert env.entity_pos(xn, name).shape == (2, 3, 3)
    for name in ("gripper", "drawer_opening"):
        assert env.entity_pos(xn, name).shape == (2, 3, 1)


def test_shares_the_drawer_with_task_c(env):
    import mujoco

    # task C lands separately; until then this check is skipped
    place = pytest.importorskip("rloc.envs.panda_drawer_place")

    c = place.PandaDrawerPlace(n_threads=1)
    try:
        d = mujoco.MjData(c.model)
        mujoco.mj_forward(c.model, d)  # drawer closed
        assert torch.allclose(env._handle0, torch.tensor(d.site("handle").xpos, dtype=torch.float32), atol=1e-6)
        assert env.cfg.drawer_max == c.cfg.drawer_max
    finally:
        c.close()


def test_start_states(env, x0):
    assert torch.allclose(env.opening_m(x0), torch.zeros(3), atol=1e-4)  # drawer closed
    assert torch.allclose(env.gripper_opening(x0), torch.ones(3), atol=0.02)
    assert (x0[:, env.sl_flags] == 0).all()  # nothing touches anything
    assert not env.opened(x0).any() and not env.held(x0).any()
    assert (env.palm_handle_dist(x0) > 0.2).all()


def test_hold_keeps_everything_still(env, x0):
    x = x0
    for _ in range(10):
        x = env.step(x, torch.zeros(3, env.nu))
    assert (x[:, env.sl_qpos] - x0[:, env.sl_qpos]).abs().max() < 1e-3
    assert x[:, env.sl_qvel].abs().max() < 1e-2


def test_features_match_forward_kinematics(env, x0):
    x = env.step(x0, 0.5 * torch.ones(3, env.nu))
    for i in range(3):
        ref = env.from_mjdata(env.to_mjdata(x[i]))
        for sl in (env.sl_palm, env.sl_hand_z, env.sl_hand_y, env.sl_handle):
            assert torch.allclose(x[i, sl], ref[sl], atol=1e-5)
        assert torch.allclose(x[i, env.i_gref], ref[env.i_gref], atol=1e-6)


def test_batched_step_equals_sequential(env, x0):
    u = torch.randn(3, env.nu, generator=torch.Generator().manual_seed(1))
    xb = env.step(x0, u)
    for i in range(3):
        assert torch.allclose(xb[i], env.step(x0[i : i + 1], u[i : i + 1])[0], atol=1e-6)


def test_refs_integrate_and_clip(env, x0):
    x = env.step(x0, torch.full((3, env.nu), 10.0))
    expect = torch.minimum(x0[:, env.sl_qref] + env.dt * env.cfg.u_max, env.q_high)
    assert torch.allclose(x[:, env.sl_qref], expect, atol=1e-6)
    assert torch.allclose(x[:, env.i_gref], torch.full((3,), GRIP_MAX))
    u = torch.zeros(3, env.nu)
    u[:, -1] = -1.0
    x = env.step(x0, u)
    assert torch.allclose(x[:, env.i_gref], torch.full((3,), GRIP_MAX - env.dt * env.cfg.grip_speed), atol=1e-6)


def test_handle_follows_drawer(env, x0):
    x = env.from_qpos(x0[:1, :7], torch.tensor([GRIP_MAX]), torch.tensor([0.12]))
    assert torch.allclose(x[0, env.sl_handle], env.handle_at(torch.tensor(0.12)), atol=1e-5)
    assert torch.allclose(env.drawer_opening(x), torch.tensor([0.12 / env.cfg.drawer_max]))
    xo = env.open_drawer(x0, torch.full((3,), 0.1))
    assert torch.allclose(env.opening_m(xo), torch.full((3,), 0.1))
    assert torch.allclose(xo[:, env.sl_handle], env.handle_at(torch.full((3,), 0.1)), atol=1e-5)


def test_sample_states(env):
    x = env.sample_states(16, torch.Generator().manual_seed(2))
    assert x.shape == (16, env.nx) and torch.isfinite(x).all()
    assert (env.opening_m(x) >= -1e-3).all() and (env.opening_m(x) <= env.cfg.drawer_max + 1e-3).all()
    assert env.opening_m(x).std() > 0.02


def test_reward_psi(env, x0):
    reward = env.default_reward()
    psi = env.make_psi(reward, {"drawer_opening": 5.0, "effort": 0.01}, drawer_target=0.5)
    parts = reward.unpack(psi)
    assert parts["drawer_opening"][0] == 5.0 and parts["drawer_opening"][1]["target"].item() == 0.5
    assert parts["palm_to_handle"][0] == 0.0
    closed = reward.stage_cost(env, x0, torch.zeros(3, env.nu), psi)
    opened = reward.stage_cost(env, env.open_drawer(x0, torch.full((3,), 0.11)), torch.zeros(3, env.nu), psi)
    assert (opened < closed).all() and torch.allclose(opened, torch.zeros(3), atol=1e-6)


def test_value_features(env, x0):
    z = env.value_features(x0)
    assert z.shape == (3, env.VALUE_FEATURE_DIM) and torch.isfinite(z).all()


def test_mppi_runs_on_env(env, x0):
    reward = env.default_reward()
    psi = env.make_psi(reward, {"drawer_opening": 5.0, "palm_to_handle": 5.0, "effort": 0.01}, n=3)
    m = MPPI(env.step, lambda x, u, p: reward.stage_cost(env, x, u, p), env.u_low, env.u_high,
             MPPIConfig(horizon=3, num_samples=8, update="best"), generator=torch.Generator().manual_seed(0))
    res = m.optimize(x0, psi)
    assert res.controls.shape == (3, 3, env.nu) and torch.isfinite(res.cost).all()


def test_config_builds_envs(cfg):
    plan, real, reward = make_open_envs(cfg, n_threads=1)
    try:
        assert plan.model.opt.timestep == plan.cfg.dt_plan and real.model.opt.timestep == real.cfg.dt_real
        assert real.cfg.target_open == cfg["env"]["target_open"]
        psi = make_open_psi(cfg, reward, cfg["reward"]["l2r"], 2)
        assert psi.shape == (2, reward.psi_dim)
        assert (reward.unpack(psi)["palm_to_handle"][0] > 0).all()
        sample = make_value_psi_sampler(cfg, reward)(64, seeded(0))
        t = reward.unpack(sample)["drawer_opening"][1]["target"]
        lo, hi = cfg["value"]["drawer_target_range"]
        assert (t >= lo).all() and (t <= hi).all()
    finally:
        plan.close()
        real.close()
    with pytest.raises(KeyError):
        make_open_envs({"env": {"no_such_key": 1}}, n_threads=1)


def test_scripted_controller_opens_the_drawer(cfg):
    """The hand-written grasp-and-pull policy opens the drawer by the handle on the real model."""
    plan, real, reward = make_open_envs(cfg, n_threads=2)
    try:
        ctrl = make_open_controller(cfg, plan, reward, "scripted")
        x = real.sample_start_states(2, seeded(5))
        st = run_open_episodes(real, reward, ctrl, x, open_controller_psi(cfg, reward, "scripted", 2), 200)
        assert st.success.all() and st.grasped.all()
        assert (st.final_open >= real.cfg.target_open).all()
        assert (st.grasped_travel >= 0.8 * st.travel).all()  # pulled by the handle, not pushed open
        assert (st.table_steps == 0).all()
    finally:
        plan.close()
        real.close()


def test_scripted_phases_from_state(env, x0):
    ctrl = ScriptedOpenController(env)
    ctrl.act(x0, None)
    assert ctrl.last_phase == ["approach"] * 3
    # palm on the handle with the gripper closed: pull
    q = env.ik(env._handle0.numpy(), z_axis=ctrl.z_axis, y_axis=ctrl.y_axis, iters=400)
    x = env.from_qpos(q[None], torch.tensor([0.008]), torch.zeros(1))
    ctrl.act(x, None)
    assert ctrl.last_phase == ["pull"]


def test_success_needs_the_handle_held(env, x0):
    pushed = env.open_drawer(x0, torch.full((3,), env.cfg.target_open + 0.01))
    assert not env.opened(pushed).any()  # open, but the hand is far from the handle
    loose = PandaDrawerOpen(n_threads=1, require_grasp=False)
    try:
        assert loose.opened(pushed).all()
    finally:
        loose.close()


def test_open_controllers_and_value(env, x0, cfg):
    reward = env.default_reward()
    net = make_open_value(env, reward, hidden=[16], out_dim=4)
    psi = open_controller_psi(cfg, reward, "goal only", 3)
    assert net(x0, psi).shape == (3,)
    for name in OPEN_CONTROLLERS:
        ctrl = make_open_controller(cfg, env, reward, name, H=2, net=net if name.startswith("V") else None)
        u = ctrl.act(x0, psi)
        assert u.shape == (3, env.nu)
    with pytest.raises(ValueError):
        make_open_controller(cfg, env, reward, "V + goal only", H=2)
