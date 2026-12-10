"""Toy problem: key and door (Step 1 of the proposal).

A 2D point (single integrator, box-bounded velocity) lives in the square room
[-L, L]^2.  A vertical wall at ``x = wall_x`` splits the room; it has a door
gap ``|y| < door_half_width`` that is closed until the point touches the
switch.  The goal is on the far side of the wall, and the cost only measures
the distance to the goal, so a short-horizon planner has no reason to detour
to the switch.

State ``x = (p_x, p_y, k)`` with ``k = 1`` once the switch has been touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from rloc.core.reward_api import ControlEffort, Distance, PositionTarget, Reward
from rloc.envs.base import BatchedEnv

Tensor = torch.Tensor


class UntilGoalReward(Reward):
    """A reward whose stage cost is zero once the point is inside the goal ball.

    Episodes end there, and the exact value already treats those states as
    terminal (``KeyDoorDP``).  With the goal-only reward this changes almost
    nothing (the goal cost inside the ball is below tol^2).  With a term that is
    not zero at the goal, such as the L2R ``switch`` term, it is what makes the
    cost-to-go finite and the goal its minimum.
    """

    def stage_cost(self, env, x: Tensor, u: Tensor, psi: Tensor) -> Tensor:
        c = super().stage_cost(env, x, u, psi)
        at_goal = env.success(x, self.unpack(psi)["goal"][1]["target"])
        return torch.where(at_goal, torch.zeros_like(c), c)


@dataclass
class KeyDoorConfig:
    half_size: float = 1.0
    wall_x: float = 0.0
    door_half_width: float = 0.15
    switch_pos: tuple[float, float] = (-0.6, 0.75)
    switch_radius: float = 0.1
    u_max: float = 1.0
    dt: float = 0.1
    goal_tol: float = 0.05
    # regions used for evaluation episodes
    start_x: tuple[float, float] = (-0.9, -0.1)
    start_y: tuple[float, float] = (-0.9, 0.9)
    goal_x: tuple[float, float] = (0.4, 0.9)
    goal_y: tuple[float, float] = (-0.8, 0.8)


class KeyDoor2D(BatchedEnv):
    nx = 3
    nu = 2
    entities = ("point", "switch")

    def __init__(self, cfg: Optional[KeyDoorConfig] = None):
        self.cfg = cfg or KeyDoorConfig()
        c = self.cfg
        self.dt = c.dt
        self.u_low = torch.full((2,), -c.u_max)
        self.u_high = torch.full((2,), c.u_max)
        self.switch = torch.tensor(c.switch_pos, dtype=torch.float32)
        self._eps = 1e-4  # how far a blocked point stays from the wall

    # ------------------------------------------------------------------ #
    # dynamics
    # ------------------------------------------------------------------ #
    def step(self, x: Tensor, u: Tensor) -> Tensor:
        c = self.cfg
        p, k = x[..., :2], x[..., 2]
        u = u.clamp(-c.u_max, c.u_max)
        q = (p + c.dt * u).clamp(-c.half_size, c.half_size)

        # wall crossing test on the segment p -> q
        left_old = p[..., 0] < c.wall_x
        left_new = q[..., 0] < c.wall_x
        crossed = left_old != left_new
        dx = q[..., 0] - p[..., 0]
        safe_dx = torch.where(dx.abs() < 1e-12, torch.ones_like(dx), dx)
        frac = ((c.wall_x - p[..., 0]) / safe_dx).clamp(0.0, 1.0)
        y_cross = p[..., 1] + frac * (q[..., 1] - p[..., 1])
        through_door = (k > 0.5) & (y_cross.abs() < c.door_half_width)
        blocked = crossed & ~through_door

        # blocked points stop just before the wall but keep their y motion
        x_stop = torch.where(left_old, c.wall_x - self._eps, c.wall_x + self._eps)
        qx = torch.where(blocked, x_stop, q[..., 0])
        q = torch.stack([qx, q[..., 1]], dim=-1)

        touched = (q - self.switch).norm(dim=-1) < c.switch_radius
        k_new = torch.maximum(k, touched.to(k.dtype))
        return torch.cat([q, k_new[..., None]], dim=-1)

    def entity_pos(self, x: Tensor, name: str) -> Tensor:
        if name == "point":
            return x[..., :2]
        if name == "switch":
            return self.switch.expand(*x.shape[:-1], 2)
        raise KeyError(f"unknown entity {name!r}; known: {self.entities}")

    # ------------------------------------------------------------------ #
    # reward
    # ------------------------------------------------------------------ #
    @staticmethod
    def default_reward(norm: str = "quadratic") -> Reward:
        """The 'instruction' of the toy problem: go to the goal, gently."""
        return Reward({"goal": PositionTarget("point", 2, norm), "effort": ControlEffort()})

    @staticmethod
    def l2r_reward(norm: str = "quadratic") -> Reward:
        """What an L2R template writes for the toy: go to the goal, and bring the
        point close to the switch (``set_l2_distance_reward(point, switch)``).

        The switch term is always on: a fixed L2R reward has no stages.  Costs
        stop inside the goal ball (``UntilGoalReward``), as episodes do.
        """
        return UntilGoalReward({"goal": PositionTarget("point", 2, norm), "switch": Distance("point", "switch", norm),
                                "effort": ControlEffort()})

    @staticmethod
    def make_psi(reward: Reward, goal, goal_weight=1.0, effort_weight=0.01, switch_weight=0.0) -> Tensor:
        """psi [P] for one goal [2], or psi [n, P] for goals [n, 2].

        Weights may be scalars or (for a batch of goals) tensors [n].
        ``switch_weight`` is used only by rewards with a ``switch`` term.
        """
        goal = torch.as_tensor(goal, dtype=torch.float32)
        spec = {"goal": {"weight": goal_weight, "target": goal}, "effort": {"weight": effort_weight}}
        if "switch" in reward.terms:
            spec["switch"] = {"weight": switch_weight}
        if goal.ndim == 1:
            return reward.pack(spec)
        return reward.pack_batch(len(goal), spec)

    @staticmethod
    def goal_from_psi(reward: Reward, psi: Tensor) -> Tensor:
        return reward.unpack(psi)["goal"][1]["target"]

    # ------------------------------------------------------------------ #
    # sampling and success
    # ------------------------------------------------------------------ #
    def _uniform(self, n, lo, hi, generator):
        return lo + (hi - lo) * torch.rand(n, generator=generator)

    def sample_states(self, n: int, generator: Optional[torch.Generator] = None,
                      k: Optional[float] = None) -> Tensor:
        """Uniform positions in the room; k ~ Bernoulli(0.5) unless given."""
        L = self.cfg.half_size
        p = self._uniform((n, 2), -L, L, generator)
        if k is None:
            kk = (torch.rand(n, generator=generator) < 0.5).float()
        else:
            kk = torch.full((n,), float(k))
        return torch.cat([p, kk[:, None]], dim=-1)

    def sample_start_states(self, n: int, generator: Optional[torch.Generator] = None) -> Tensor:
        """Evaluation starts: left of the wall, switch not pressed, not on the switch."""
        c = self.cfg
        out = []
        while sum(len(o) for o in out) < n:
            px = self._uniform(n, *c.start_x, generator)
            py = self._uniform(n, *c.start_y, generator)
            p = torch.stack([px, py], -1)
            ok = (p - self.switch).norm(dim=-1) > 2 * c.switch_radius
            out.append(p[ok])
        p = torch.cat(out)[:n]
        return torch.cat([p, torch.zeros(n, 1)], dim=-1)

    def sample_goals(self, n: int, generator: Optional[torch.Generator] = None,
                     region: Optional[dict] = None, exclude: Optional[dict] = None) -> Tensor:
        """Uniform goals in ``region`` (default: the config's goal region).

        ``region`` / ``exclude`` are boxes ``{"x": [lo, hi], "y": [lo, hi]}``;
        goals inside ``exclude`` are rejected (used to hold out a test region).
        """
        c = self.cfg
        rx, ry = (region["x"], region["y"]) if region else (c.goal_x, c.goal_y)
        out, have = [], 0
        while have < n:
            g = torch.stack([self._uniform(n, *rx, generator), self._uniform(n, *ry, generator)], -1)
            if exclude:
                inside = ((g[:, 0] >= exclude["x"][0]) & (g[:, 0] <= exclude["x"][1])
                          & (g[:, 1] >= exclude["y"][0]) & (g[:, 1] <= exclude["y"][1]))
                g = g[~inside]
            out.append(g)
            have += len(g)
        return torch.cat(out)[:n]

    # ------------------------------------------------------------------ #
    # hand-written shaping baselines (planner-only extra costs)
    # ------------------------------------------------------------------ #
    def switch_shaping(self, x: Tensor, weight: float, staged: bool) -> Tensor:
        """weight * |p - switch|^2 * dt, the 'go to the switch' hint.

        staged=False: always on.  This is expressible in the L2R reward API
            (a Distance(point, switch) term), but it keeps pulling towards the
            switch after it has been pressed.
        staged=True: only while k = 0.  This needs the task stage, which a
            fixed L2R reward cannot express; it is what an engineer would write.
        """
        d2 = ((x[..., :2] - self.switch) ** 2).sum(-1)
        if staged:
            d2 = d2 * (1.0 - x[..., 2])
        return weight * d2 * self.dt

    def success(self, x: Tensor, goal: Tensor) -> Tensor:
        return (x[..., :2] - goal).norm(dim=-1) < self.cfg.goal_tol
