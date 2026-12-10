import torch

from rloc.envs.keydoor2d import KeyDoor2D
from rloc.eval.common import load_config, make_keydoor, make_test_sets, ROOT
from rloc.eval.keydoor_l2r import (L2R_CONTROLLERS, l2r_controller, l2r_psi_sampler, l2r_test_sets, make_l2r,
                                   mcnemar_p, to_l2r_psi, with_ratio)


def cfg():
    return load_config(ROOT / "configs/keydoor.yaml")


def test_switch_term_matches_static_shaping_and_stops_at_goal():
    env = KeyDoor2D()
    rew = KeyDoor2D.l2r_reward()
    goal = torch.tensor([0.8, 0.0])
    psi = KeyDoor2D.make_psi(rew, goal, goal_weight=1.0, effort_weight=0.0, switch_weight=2.0)
    x = torch.tensor([[-0.3, 0.2, 0.0]])
    u = torch.zeros(1, 2)
    expected = ((x[:, :2] - goal) ** 2).sum(-1) * env.dt + env.switch_shaping(x, 2.0, staged=False)
    assert torch.allclose(rew.stage_cost(env, x, u, psi), expected)
    at_goal = torch.tensor([[0.81, 0.0, 1.0]])  # inside the goal ball: no cost, even from the switch term
    assert rew.stage_cost(env, at_goal, torch.ones(1, 2), psi).item() == 0.0


def test_ratio_and_conversion_keep_goals():
    c = cfg()
    env, base = make_keydoor(c)
    _, l2r = make_l2r(c)
    psi0 = make_test_sets(c, env, base, "random", 0)["unseen_goals"]
    psi = to_l2r_psi(base, l2r, psi0, ratio=0.5)
    p, q = base.unpack(psi0), l2r.unpack(psi)
    assert torch.equal(p["goal"][1]["target"], q["goal"][1]["target"])
    assert torch.allclose(q["switch"][0], 0.5 * p["goal"][0])
    assert torch.equal(l2r_test_sets(c, env, l2r, 0)["unseen_goals"], to_l2r_psi(base, l2r, psi0))
    assert torch.allclose(l2r.unpack(with_ratio(l2r, psi, 2.0))["switch"][0], 2.0 * p["goal"][0])


def test_training_sampler_ratios():
    c = cfg()
    env, l2r = make_l2r(c)
    psi = l2r_psi_sampler(c, env, l2r)(4000, torch.Generator().manual_seed(0))
    parts = l2r.unpack(psi)
    r = parts["switch"][0] / parts["goal"][0]
    zero = r == 0
    lo, hi = c["l2r"]["train_ratio_range"]
    assert abs(zero.float().mean().item() - c["l2r"]["train_zero_frac"]) < 0.03
    assert (r[~zero] >= lo - 1e-5).all() and (r[~zero] <= hi + 1e-5).all()


def test_controllers_plan_with_their_own_psi():
    c = cfg()
    env, l2r = make_l2r(c)
    psi = l2r_test_sets(c, env, l2r, 0)["unseen_goals"][:3]
    seen = []
    value = lambda x, p: (seen.append(p[..., l2r._slices["switch"][0]].flatten()[:1]), x[..., 0] * 0)[1]  # noqa: E731
    x = env.sample_start_states(3, torch.Generator().manual_seed(0))
    for name in L2R_CONTROLLERS[:4]:
        ctrl = l2r_controller(name, env, l2r, c, 3, psi, 1.0, value=value)
        assert ctrl.act(x, psi).shape == (3, 2)
        assert torch.equal(ctrl.plan_psi, psi if name.endswith("goal only") else with_ratio(l2r, psi, 1.0))
    assert seen and all(s.item() > 0 for s in seen[-1:])  # V + L2R saw a switch weight


def test_mcnemar():
    assert mcnemar_p(0, 0) == 1.0
    assert abs(mcnemar_p(5, 5) - 1.0) < 1e-12
    assert abs(mcnemar_p(10, 0) - 2 / 1024) < 1e-12
