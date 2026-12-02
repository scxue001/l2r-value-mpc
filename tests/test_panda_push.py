"""Task A environment (Franka Panda pushing a block): dynamics, features, reward, MPC hook-up."""

import pytest
import torch

from rloc.core.mppi import MPPI, MPPIConfig
from rloc.envs.panda_push import PandaPush


@pytest.fixture(scope="module")
def env():
    e = PandaPush(n_threads=2)
    yield e
    e.close()


@pytest.fixture(scope="module")
def x0(env):
    return env.sample_start_states(3, torch.Generator().manual_seed(0))


def test_shapes(env, x0):
    assert x0.shape == (3, env.nx)
    u = torch.zeros(2, 3, env.nu)
    xn = env.step(x0[None].expand(2, -1, -1), u)
    assert xn.shape == (2, 3, env.nx)
    assert env.entity_pos(xn, "palm").shape == (2, 3, 3)
    assert env.entity_pos(xn, "block").shape == (2, 3, 3)


def test_hold_keeps_arm_still(env, x0):
    x = x0
    for _ in range(10):
        x = env.step(x, torch.zeros(3, env.nu))
    assert (x[:, :16] - x0[:, :16]).abs().max() < 1e-3  # start states are already settled
    assert x[:, env.sl_qvel].abs().max() < 1e-2


def test_features_match_forward_kinematics(env, x0):
    x = env.step(x0, 0.5 * torch.ones(3, env.nu))
    for i in range(3):
        ref = env.from_mjdata(env.to_mjdata(x[i]))
        assert torch.allclose(x[i, env.sl_palm], ref[env.sl_palm], atol=1e-5)


def test_batched_step_equals_sequential(env, x0):
    u = torch.randn(3, env.nu, generator=torch.Generator().manual_seed(1))
    xb = env.step(x0, u)
    for i in range(3):
        assert torch.allclose(xb[i], env.step(x0[i : i + 1], u[i : i + 1])[0], atol=1e-6)


def test_qref_integrates_and_clips(env, x0):
    u = torch.full((3, env.nu), 10.0)  # clamped to u_max
    x = env.step(x0, u)
    expect = torch.minimum(x0[:, env.sl_qref] + env.dt * env.cfg.u_max, env.q_high)
    assert torch.allclose(x[:, env.sl_qref], expect, atol=1e-6)


def test_reward_psi_roundtrip(env):
    reward = PandaPush.default_reward()
    targets = torch.tensor([[0.5, 0.2], [0.6, -0.1]])
    psi = env.make_psi(reward, targets, palm_weight=torch.tensor([0.0, 5.0]))
    assert psi.shape == (2, reward.psi_dim)
    t = PandaPush.target_from_psi(reward, psi)
    assert torch.allclose(t[:, :2], targets)
    assert torch.allclose(t[:, 2], torch.full((2,), env.target_z()))
    assert torch.allclose(reward.unpack(psi)["palm_to_block"][0], torch.tensor([0.0, 5.0]))


def test_sample_states_no_deep_penetration(env):
    x = env.sample_states(16, torch.Generator().manual_seed(2))
    assert x.shape == (16, env.nx)
    assert (env._penetration(x) < 0.01).all()
    assert (env.entity_pos(x, "palm")[:, 2] > env.cfg.table_z).all()


def test_targets_respect_distance_and_region(env, x0):
    g = env.sample_targets(x0[:, 9:11], torch.Generator().manual_seed(3))
    d = (g - x0[:, 9:11]).norm(dim=-1)
    lo, hi = env.cfg.goal_dist
    assert ((d >= lo - 1e-6) & (d <= hi + 1e-6)).all()


def test_mppi_runs_on_env(env, x0):
    reward = PandaPush.default_reward()
    psi = env.make_psi(reward, x0[:, 9:11] + torch.tensor([0.0, 0.15]), palm_weight=5.0)
    stage = lambda x, u, p: reward.stage_cost(env, x, u, p)  # noqa: E731
    mppi = MPPI(env.step, stage, env.u_low, env.u_high,
                MPPIConfig(horizon=3, num_samples=8, noise_sigma=0.5, update="best"),
                generator=torch.Generator().manual_seed(0))
    res = mppi.optimize(x0, psi)
    assert res.controls.shape == (3, 3, env.nu)
    assert torch.isfinite(res.best_cost).all()


def test_run_push_episodes(env, x0):
    from rloc.core.mppi import MPCController
    from rloc.eval.arm import run_push_episodes

    reward = PandaPush.default_reward()
    target = x0[:, 9:11].clone()
    target[0] += torch.tensor([0.0, 0.15])  # episodes 1 and 2 start inside the tolerance -> succeed early
    psi = env.make_psi(reward, target)
    stage = lambda x, u, p: reward.stage_cost(env, x, u, p)  # noqa: E731
    ctrl = MPCController(MPPI(env.step, stage, env.u_low, env.u_high,
                              MPPIConfig(horizon=2, num_samples=4, noise_sigma=0.1, update="best"),
                              generator=torch.Generator().manual_seed(0)))
    hold = int(round(env.cfg.t_hold / env.dt))
    st = run_push_episodes(env, reward, ctrl, x0, psi, max_steps=hold + 2)
    assert st.success.tolist() == [False, True, True]
    assert st.steps[1:].tolist() == [hold, hold]
    assert st.traj.shape == (3, hold + 3, env.nx)
    # finished episodes are frozen
    assert torch.equal(st.traj[1, hold], st.traj[1, -1])
    # controls are recorded, zero once an episode has ended
    assert st.ctrl.shape == (3, hold + 2, env.nu)
    assert (st.ctrl[1, hold:] == 0).all()
    # replaying the recorded controls reproduces the unfinished episode
    for t in range(3):
        assert torch.allclose(env.step(st.traj[:1, t], st.ctrl[:1, t]), st.traj[:1, t + 1], atol=1e-5)


def test_controller_builder(env, x0):
    from rloc.eval.arm import knots_for, make_push_controller, push_controller_psi

    assert knots_for(5, 5) is None and knots_for(20, 5) == 5
    cfg = {"mppi": {"num_samples": 4, "num_iters": 1, "noise_sigma": 0.1, "temperature": 0.02, "update": "best"},
           "compare": {"knot_spacing": 5}, "eval": {"seed": 0},
           "reward": {"push_point_weight": 5.0,
                      "goal_only": {"block_to_target": 5, "palm_to_block": 0, "upright": 5, "table_contact": 5,
                                    "effort": 0.01},
                      "l2r": {"block_to_target": 5, "palm_to_block": 5, "upright": 5, "table_contact": 5,
                              "effort": 0.01}}}
    reward = PandaPush.default_reward()
    targets = x0[:, 9:11] + 0.1
    i_palm = reward._slices["palm_to_block"][0]
    assert (push_controller_psi(cfg, env, reward, "L2R", targets)[:, i_palm] == 5).all()
    assert (push_controller_psi(cfg, env, reward, "push-point", targets)[:, i_palm] == 0).all()
    psi = push_controller_psi(cfg, env, reward, "push-point", targets)
    u = make_push_controller(cfg, env, reward, "push-point", 2).act(x0, psi)
    assert u.shape == (3, env.nu)
    with pytest.raises(ValueError):
        make_push_controller(cfg, env, reward, "V + L2R", 2)


def test_feature_value(env, x0):
    from rloc.eval.arm import make_push_value

    reward = PandaPush.default_reward()
    psi = env.make_psi(reward, x0[:, 9:11] + 0.1)
    V = make_push_value(env, reward, hidden=[16], out_dim=4)
    V.set_normalization(x0, psi)
    assert V(x0, psi).shape == (3,)
    assert V(x0[None].expand(2, -1, -1), psi[None]).shape == (2, 3)  # MPPI broadcasts psi
    z = env.value_features(x0, PandaPush.target_from_psi(reward, psi))
    assert z.shape == (3, PandaPush.VALUE_FEATURE_DIM)
    assert torch.allclose(z[:, :2], -0.1 * torch.ones(3, 2), atol=1e-5)  # block - target
