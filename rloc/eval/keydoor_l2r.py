"""The L2R-style reward on the key-door toy, with and without a learned value.

psi_L2R adds a ``switch`` term, Distance(point, switch), to the goal-only
reward, with weight ``ratio * goal weight`` (L2R's default gives every term the
same weight, so ratio = 1).  Costs stop inside the goal ball for every
controller here (``UntilGoalReward``), so the goal is the minimum of the
cost-to-go with and without the switch term.

Controllers (all with the same samples per control step):
  goal only        psi with switch weight 0
  L2R              psi_L2R
  V + goal only    goal only + learned terminal value V(x; psi)
  V + L2R          psi_L2R + the same learned value, conditioned on psi_L2R
  exact V + L2R    psi_L2R + exact grid value of psi_L2R (upper bound)

Episodes always report the task cost (goal only), whatever the planner optimises.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from rloc.core.reward_api import Reward
from rloc.envs.keydoor2d import KeyDoor2D
from rloc.eval.common import build_controller, make_keydoor, make_test_sets

Tensor = torch.Tensor

L2R_CONTROLLERS = ["goal only", "L2R", "V + goal only", "V + L2R", "exact V + L2R"]


def make_l2r(cfg: dict) -> tuple[KeyDoor2D, Reward]:
    env, _ = make_keydoor(cfg)
    return env, KeyDoor2D.l2r_reward(cfg["reward"].get("norm", "quadratic"))


def with_ratio(reward: Reward, psi: Tensor, ratio) -> Tensor:
    """psi of ``reward`` with switch weight = ratio * goal weight (ratio: scalar or [n])."""
    out = psi.clone()
    lo = reward._slices["switch"][0]
    out[..., lo] = torch.as_tensor(ratio, dtype=psi.dtype) * reward.unpack(psi)["goal"][0]
    return out


def to_l2r_psi(base_reward: Reward, l2r: Reward, psi: Tensor, ratio=0.0) -> Tensor:
    """Convert goal-only psi [n, P0] to the L2R layout [n, P] with the given switch ratio."""
    parts = base_reward.unpack(psi)
    gw, goal = parts["goal"][0], parts["goal"][1]["target"]
    out = KeyDoor2D.make_psi(l2r, goal, gw, parts["effort"][0], 0.0)
    return with_ratio(l2r, out, ratio)


def l2r_test_sets(cfg: dict, env: KeyDoor2D, l2r: Reward, seed: int) -> dict[str, Tensor]:
    """The random-goal test sets of scripts/train_value.py (same goals and goal weights), switch weight 0."""
    _, base = make_keydoor(cfg)
    return {k: to_l2r_psi(base, l2r, v) for k, v in make_test_sets(cfg, env, base, "random", seed).items()}


def l2r_psi_sampler(cfg: dict, env: KeyDoor2D, l2r: Reward, exclude: Optional[dict] = None):
    """(n, gen) -> psi [n, P]: random goals and goal weights as in train_value.py's random mode,
    switch ratio 0 with probability l2r.train_zero_frac, else log-uniform in l2r.train_ratio_range."""
    rg, lc = cfg["value"]["random_goals"], cfg["l2r"]
    lo, hi = (math.log(r) for r in lc["train_ratio_range"])

    def sample(n, g):
        goals = env.sample_goals(n, g, exclude=exclude)
        u = lambda a, b: a + (b - a) * torch.rand(n, generator=g)  # noqa: E731
        psi = KeyDoor2D.make_psi(l2r, goals, u(*rg["goal_weight_range"]), u(*rg["effort_weight_range"]))
        ratio = torch.exp(u(lo, hi))
        ratio = torch.where(torch.rand(n, generator=g) < lc["train_zero_frac"], torch.zeros_like(ratio), ratio)
        return with_ratio(l2r, psi, ratio)

    return sample


class PlanPsi:
    """Controller that plans with its own psi; the episode's psi (task cost, goal) is ignored."""

    def __init__(self, controller, plan_psi: Tensor):
        self.controller, self.plan_psi = controller, plan_psi

    def reset(self) -> None:
        self.controller.reset()

    def act(self, x: Tensor, psi: Tensor) -> Tensor:
        return self.controller.act(x, self.plan_psi[: len(x)])


def knots_for(H: int, spacing: int):
    return None if H <= 10 else math.ceil(H / spacing)


def l2r_controller(name: str, env: KeyDoor2D, l2r: Reward, cfg: dict, H: int, psi_task: Tensor, ratio: float,
                   value=None, oracle=None) -> PlanPsi:
    """One controller of L2R_CONTROLLERS for the episodes' task psi [n, P] (switch weight 0)."""
    if name not in L2R_CONTROLLERS:
        raise KeyError(f"unknown controller {name!r}; known: {L2R_CONTROLLERS}")
    spec = {"horizon": H, "num_knots": knots_for(H, cfg["l2r"]["knot_spacing"])}
    plan = psi_task if name.endswith("goal only") else with_ratio(l2r, psi_task, ratio)
    terminal = None
    if name.startswith("V + "):
        if value is None:
            raise ValueError(f"{name} needs a learned value")
        terminal = lambda x, p: value(x, p)  # noqa: E731
    elif name.startswith("exact V"):
        if oracle is None:
            raise ValueError(f"{name} needs the exact value")
        terminal = oracle
    return PlanPsi(build_controller(env, l2r, cfg, spec, terminal=terminal), plan)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for b / c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
