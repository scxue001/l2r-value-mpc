"""Task C (put the block in the drawer): environments, controllers, episodes, value set-up.

The counterpart of ``rloc/eval/arm.py`` for task A.  Controllers:

* "goal only" / "L2R": sampling MPC on the task reward (``cfg["reward"]``);
* "V + goal only" / "V + L2R": the same with a learned terminal value;
* "scripted": a hand-written grasp-and-place policy (``ScriptedPlaceController``),
  used to collect demonstrations for value iteration, the arm counterpart of
  the long-horizon push-point controller of task A.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from rloc.core.mppi import MPPI, MPCController, MPPIConfig
from rloc.core.reward_api import NORMS, Reward
from rloc.core.value_net import EnsembleValueNet, FeatureValue, ValueNet, value_from_checkpoint
from rloc.envs.panda_drawer_place import GRIP_MAX, N_ARM, PandaDrawerPlace, PandaDrawerPlaceConfig
from rloc.eval.common import seeded

Tensor = torch.Tensor


# --------------------------------------------------------------------------- #
# environments and psi
# --------------------------------------------------------------------------- #
def make_place_envs(cfg: dict, n_threads: Optional[int] = None
                    ) -> tuple[PandaDrawerPlace, PandaDrawerPlace, Reward]:
    """(planner env, real env, task-C reward) from the ``env`` section of a config.

    Unknown keys raise, so a typo in the config cannot silently fall back to a default.
    """
    names = {f.name for f in fields(PandaDrawerPlaceConfig)}
    env_cfg = cfg.get("env", {})
    unknown = set(env_cfg) - names
    if unknown:
        raise KeyError(f"unknown env keys in config: {sorted(unknown)}")
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in env_cfg.items()}
    plan = PandaDrawerPlace(PandaDrawerPlaceConfig(**{**kw, "fidelity": "plan"}), n_threads=n_threads)
    real = PandaDrawerPlace(PandaDrawerPlaceConfig(**{**kw, "fidelity": "real"}), n_threads=n_threads)
    return plan, real, PandaDrawerPlace.default_reward()


def make_place_psi(reward: Reward, spec: dict, n: int) -> Tensor:
    """psi [n, P] from a weight spec of the config's ``reward`` section (e.g. ``cfg["reward"]["l2r"]``)."""
    return PandaDrawerPlace.make_psi(reward, spec, n=n)


def make_value_psi_sampler(cfg: dict, reward: Reward):
    """(n, gen) -> psi [n, P] for value iteration: random block_to_slot weight, palm_to_block
    off with probability ``palm_zero_prob`` and random otherwise, fixed regularisers."""
    vc, base = cfg["value"], cfg["reward"]["goal_only"]

    def sample(n, g):
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g)  # noqa: E731
        palm = u(*vc["palm_weight_range"])
        palm = torch.where(torch.rand(n, generator=g) < vc["palm_zero_prob"], torch.zeros(n), palm)
        spec = {**base, "block_to_slot": u(*vc["slot_weight_range"]), "palm_to_block": palm}
        return PandaDrawerPlace.make_psi(reward, spec, n=n)

    return sample


# --------------------------------------------------------------------------- #
# hand-written grasp-and-place controller
# --------------------------------------------------------------------------- #
@dataclass
class ScriptedPlaceConfig:
    hover: float = 0.10  # palm above the block centre before descending onto it [m]
    carry_clear: float = 0.12  # block centre above the slot while carrying [m]
    release_above: float = 0.005  # block centre above its resting height when the gripper opens [m]
    retreat: float = 0.20  # palm above the slot after the release [m]
    step: float = 0.02  # largest commanded palm displacement per control step [m] (0.5 m/s)
    slow_step: float = 0.01  # the same while lifting / lowering the block: a fast lift lets it slip
    grasp_below: float = 0.008  # palm below the block centre when closing: more room to slip [m]
    hold_dist: float = 0.04  # block within this of the palm counts as held [m]
    tol_xy: float = 0.008  # palm over the block / block over the slot [m]
    tol_z: float = 0.008
    approach_xy: float = 0.02  # beyond this xy error the hand goes back up to hover height [m]
    ik_iters: int = 30


class ScriptedPlaceController:
    """Hand-written grasp-and-place policy: state feedback, no memory.

    Every step it reads the phase off the state and moves the palm one step
    (at most ``step``) towards that phase's waypoint, with IK warm-started at
    the current joint targets; the gripper opens or closes at full speed.

    phase        when                                         palm waypoint                 gripper
    approach     not holding, palm not over the block          above the block (hover)       open
    descend      palm over the block, above it                 the block centre              open
    close        palm at the block                             the block centre              close
    lift/carry   holding, block not over the slot              block carry_clear over slot   close
    lower        holding, block over the slot                  block release_above the slot  close
    release      holding, block at release height              stay                          open
    retreat      not holding, block over the drawer floor      straight up                   open

    "Holding" = the gripper target is closed, the fingers stop on something
    (opening > 0.3) and the block is within ``hold_dist`` of the palm.  It does not use
    the finger contact flags, which flicker during a lift.  Because the phase
    is a function of the state, the controller can be called on any subset of
    episodes (as the episode runner does).  The hand yaw is lined up with the
    block's faces during the approach.
    """

    theta = None  # no warm start to trim (see run_place_episodes)

    def __init__(self, env: PandaDrawerPlace, cfg: Optional[ScriptedPlaceConfig] = None):
        self.env, self.cfg = env, cfg or ScriptedPlaceConfig()
        self.last_phase: list[str] = []

    def reset(self) -> None:
        pass

    def _palm_fk(self, q: np.ndarray) -> np.ndarray:
        import mujoco

        m, d = self.env.model, self.env._d
        d.qpos[:N_ARM] = q
        mujoco.mj_kinematics(m, d)
        hand = m.body("hand").id
        return d.xpos[hand] + self.env.cfg.palm_offset * d.xmat[hand].reshape(3, 3)[:, 2]

    def _phase(self, x: Tensor) -> tuple[str, np.ndarray, float]:
        """(phase, desired palm position [3], gripper command) for one state x [nx]."""
        env, c = self.env, self.cfg
        b, p, s = (x[sl].double().numpy() for sl in (env.sl_box_pos, env.sl_palm, env.sl_slot))
        opening = float(env.gripper_opening(x))
        holding = (float(x[env.i_gref]) < 0.3 * GRIP_MAX) and opening > 0.3 and np.linalg.norm(b - p) < c.hold_dist
        rel = b - s
        ec = env.cfg
        over_drawer = (ec.interior_x[0] < rel[0] < ec.interior_x[1] and ec.interior_y[0] < rel[1] < ec.interior_y[1]
                       and rel[2] < 0.06)
        if holding:
            d_xy = np.linalg.norm(rel[:2])
            if d_xy > c.tol_xy:
                carry_z = s[2] + c.carry_clear
                if b[2] < carry_z - 0.02 and d_xy > 0.03:  # straight up first
                    return "lift", p + np.array([0.0, 0.0, carry_z - b[2]]), -1.0
                return "carry", p + np.array([-rel[0], -rel[1], carry_z - b[2]]), -1.0
            dz = s[2] + c.release_above - b[2]
            if abs(dz) > c.tol_z:
                return "lower", p + np.array([-rel[0], -rel[1], dz]), -1.0
            return "release", p, 1.0
        if over_drawer:
            return "retreat", np.array([p[0], p[1], s[2] + c.retreat]), 1.0
        e = b - p
        if np.linalg.norm(e[:2]) > c.approach_xy:
            hover_z = b[2] + c.hover
            if p[2] < hover_z - 0.03:  # rise before moving sideways
                return "approach", np.array([p[0], p[1], hover_z]), 1.0
            return "approach", np.array([b[0], b[1], hover_z]), 1.0
        grasp = b - np.array([0.0, 0.0, c.grasp_below])
        if p[2] - grasp[2] > c.tol_z or np.linalg.norm(e[:2]) > c.tol_xy:
            return "descend", grasp, 1.0
        return "close", grasp, -1.0

    @torch.no_grad()
    def act(self, x: Tensor, psi: Tensor) -> Tensor:
        env, c = self.env, self.cfg
        u = torch.zeros(len(x), env.nu)
        self.last_phase = []
        for i in range(len(x)):
            phase, want, grip = self._phase(x[i])
            self.last_phase.append(phase)
            q_ref = x[i, env.sl_qref].double().numpy()
            p_cmd = self._palm_fk(q_ref)
            # move the *commanded* palm by the measured error: servo sag does not accumulate
            delta = want - x[i, env.sl_palm].double().numpy()
            n = np.linalg.norm(delta)
            step = c.slow_step if phase in ("lift", "lower") else c.step
            if n > step:
                delta *= step / n
            yaw = None
            if phase in ("approach", "descend"):  # line the fingers up with the block's faces
                cur = float(env.hand_yaw(x[i:i + 1])[0])
                by = float(env.box_yaw(x[i]))
                yaw = by + math.pi / 2 * round((cur - by) / (math.pi / 2))
            q = env.ik(p_cmd + delta, x[i, env.sl_qref], iters=c.ik_iters, yaw=yaw)
            # scale the joint velocities together: clipping each joint alone bends the
            # palm path, the next IK step corrects it and the hand shakes the block loose
            ua = (q - x[i, env.sl_qref]) / env.dt
            over = float(ua.abs().max()) / env.cfg.u_max
            u[i, :N_ARM] = ua / over if over > 1.0 else ua
            u[i, N_ARM] = grip
        return u


# --------------------------------------------------------------------------- #
# MPC controllers
# --------------------------------------------------------------------------- #
PLACE_CONTROLLERS = ["goal only", "L2R", "staged shaping", "V + goal only", "V + L2R", "scripted"]
MPC_CONTROLLERS = [c for c in PLACE_CONTROLLERS if c != "scripted"]


@dataclass
class StagedPlaceShaping:
    """Weights of the hand-written stage logic of the "staged shaping" controller (``staged_shaping``).

    Overridden by ``cfg["shaping"]``.  Tuned by hand at H = 10 on 8 development starts (seed 700),
    not on the selection (900) or held-out (500) starts: 1/8 placed, 8/8 touched with both fingers.
    The precision of the sampling MPC (1-3 cm palm jitter) limits closing on the block.
    """
    reach_weight: float = 20.0  # ||palm - block|| until the block is held (5: the palm hovers 1-5 cm off)
    close_weight: float = 5.0  # finger target: open while approaching, closed once the palm is at the block
    close_xy: float = 0.025  # palm within this of the block centre horizontally ... [m]
    close_z: float = 0.025  # ... and vertically counts as "at the block" [m]
    open_dist: float = 0.05  # beyond this palm-block distance the finger target should be open [m]
    align_weight: float = 5.0  # (1 - cos 4d) / 2 of the hand yaw relative to the block, until held
    down_weight: float = 5.0  # 1 - cos(hand tilt), until held: grasp from above
    lift_weight: float = 10.0  # block below carry_clear above the slot while it is outside the drawer
    carry_clear: float = 0.10  # block centre above drawer_slot while carrying [m] (walls: +5.5 cm, front: +7.5)
    release_weight: float = 5.0  # finger-target closure while the held block is low over the drawer floor
    release_height: float = 0.05  # block centre at most this above its resting height counts as low [m]
    hold_dist: float = 0.04  # block within this of the palm, finger target closed, fingers blocked = held


def place_stage_flags(env: PandaDrawerPlace, x: Tensor, hold_dist: float = 0.04) -> tuple[Tensor, Tensor]:
    """(held, over_drawer) [...]: the block is in the closed hand / its centre is over the drawer floor.

    "held" is the scripted controller's test (finger target closed, fingers stopped on something,
    block within hold_dist of the palm), not the contact flags, which flicker while lifting.
    """
    c = env.cfg
    box, palm = x[..., env.sl_box_pos], x[..., env.sl_palm]
    held = ((x[..., env.i_gref] < 0.3 * GRIP_MAX) & (env.gripper_opening(x) > 0.3)
            & ((box - palm).norm(dim=-1) < hold_dist))
    r = env.block_rel_slot(x)
    h = c.box_half
    over = ((r[..., 0] > c.interior_x[0] + h) & (r[..., 0] < c.interior_x[1] - h)
            & (r[..., 1] > c.interior_y[0] + h) & (r[..., 1] < c.interior_y[1] - h))
    return held, over


def staged_shaping(env: PandaDrawerPlace, x: Tensor, sh: StagedPlaceShaping) -> Tensor:
    """Hand-written stage logic for the planner cost [...] (times dt, like a stage cost).

    Added to the goal-only reward (block_to_slot pulls the held block towards the slot):

    * not held, block not in the drawer: reach the block (palm distance) from above with the
      fingers lined up with its faces (hand tilt, hand yaw relative to the block), and close
      the fingers once the palm is at the block; farther than open_dist they stay open
      (closing early lands the fingers on top of the block);
    * held, block not over the drawer: lift it to carry_clear above the slot (clear the walls);
    * held, block low over the drawer floor: open the fingers;
    * otherwise (block released in the drawer): nothing.

    It reads the stage off the state, which one fixed L2R reward cannot express: the task-C
    counterpart of task B's staged shaping and task A's push-point.
    """
    held, over = place_stage_flags(env, x, sh.hold_dist)
    r = env.block_rel_slot(x)
    box, palm = x[..., env.sl_box_pos], x[..., env.sl_palm]
    rel = palm - box
    d = rel.norm(dim=-1)
    at_block = (rel[..., :2].norm(dim=-1) < sh.close_xy) & (rel[..., 2].abs() < sh.close_z)
    target_open = x[..., env.i_gref] / GRIP_MAX
    in_drawer = over & (r[..., 2] < sh.release_height)
    R = env.hand_rot(x)
    rel4 = 4.0 * (torch.atan2(R[..., 1, 0], R[..., 0, 0]) - env.box_yaw(x))
    reach = (~held & ~in_drawer).float() * (sh.reach_weight * d
                                            + sh.close_weight * (at_block.float() * target_open
                                                                 + (d > sh.open_dist).float() * (1.0 - target_open))
                                            + sh.align_weight * 0.5 * (1.0 - torch.cos(rel4))
                                            + sh.down_weight * (1.0 + R[..., 2, 2]))
    lift = (held & ~over).float() * sh.lift_weight * torch.relu(sh.carry_clear - r[..., 2])
    release = (held & in_drawer).float() * sh.release_weight * (1.0 - target_open)
    return env.dt * (reach + lift + release)


def knots_for(H: int, spacing: int) -> Optional[int]:
    """Spline knots for horizon H: per-step controls up to ``spacing``, then one knot every ``spacing`` steps."""
    return None if H <= spacing else -(-H // spacing) + 1


def planner_stage_cost(cfg: dict, env: PandaDrawerPlace, reward: Reward):
    """Stage cost the planners optimise: the task reward plus the config's fixed ``regularizers``.

    ``cfg["regularizers"]`` maps an ``env.penalty`` name to a weight (e.g. ``{"hand_tilt": 5}``,
    keep the hand pointing down).  Like the reward's fixed regularisers (upright, table
    contact, ...) they are the same for every controller, but they live outside psi, so
    value checkpoints trained without them still load.  Empty / absent: the task reward only.
    """
    regs = {k: float(w) for k, w in (cfg.get("regularizers") or {}).items() if float(w) != 0.0}
    norm = NORMS["smooth_l2"]

    def stage(x, u, p):
        c = reward.stage_cost(env, x, u, p)
        for name, w in regs.items():
            c = c + env.dt * w * norm(env.penalty(x, name)[..., None])
        return c

    return stage


def parse_regularizers(items) -> dict[str, float]:
    """``["hand_tilt=5", ...]`` -> ``{"hand_tilt": 5.0}`` (command-line form of ``cfg["regularizers"]``)."""
    out = {}
    for item in items:
        name, sep, w = item.partition("=")
        if not sep or name not in REGULARIZERS:
            raise ValueError(f"regularizer must be NAME=WEIGHT with NAME in {REGULARIZERS}, got {item!r}")
        out[name] = float(w)
    return out


REGULARIZERS = ("hand_tilt",)


def place_controller_psi(cfg: dict, reward: Reward, name: str, n: int) -> Tensor:
    """psi of a controller in PLACE_CONTROLLERS: the L2R weights for "L2R" / "V + L2R", goal-only otherwise."""
    return make_place_psi(reward, cfg["reward"]["l2r" if name.endswith("L2R") else "goal_only"], n)


def make_place_controller(cfg: dict, env: PandaDrawerPlace, reward: Reward, name: str, H: int = 5, net=None,
                          seed: Optional[int] = None, knot_spacing: int = 5):
    """One of PLACE_CONTROLLERS at horizon H, planning on ``env`` with the config's sampler settings."""
    if name == "scripted":
        return ScriptedPlaceController(env, ScriptedPlaceConfig(**cfg.get("scripted", {})))
    if name not in PLACE_CONTROLLERS:
        raise ValueError(f"unknown controller {name!r}; choose from {PLACE_CONTROLLERS}")
    if name.startswith("V") and net is None:
        raise ValueError(f"{name} needs a value network")
    m = cfg["mppi"]
    spec = MPPIConfig(horizon=H, num_samples=m["num_samples"], num_iters=m["num_iters"],
                      noise_sigma=m["noise_sigma"], temperature=m["temperature"], update=m["update"],
                      num_knots=knots_for(H, knot_spacing))
    stage = planner_stage_cost(cfg, env, reward)
    if name == "staged shaping":
        sh = StagedPlaceShaping(**cfg.get("shaping", {}))
        base = stage
        stage = lambda x, u, p: base(x, u, p) + staged_shaping(env, x, sh)  # noqa: E731
    term = (lambda x, p: net(x, p)) if name.startswith("V") else None
    seed = cfg["eval"]["seed"] + 1 if seed is None else seed
    return MPCController(MPPI(env.step, stage, env.u_low, env.u_high, spec, terminal_cost_fn=term,
                              generator=seeded(seed)))


# --------------------------------------------------------------------------- #
# value function
# --------------------------------------------------------------------------- #
def place_value_features(env: PandaDrawerPlace, reward: Reward, version: str = "place_v1"):
    """features(x, psi) -> (z [..., D], term weights [..., n_terms]) for FeatureValue (D from ``version``)."""
    w_idx = [reward._slices[name][0] for name in reward.terms]

    def features(x, psi):
        psi = psi.expand(*x.shape[:-1], psi.shape[-1])
        return env.value_features(x, version), psi[..., w_idx]

    return features


def make_place_value(env: PandaDrawerPlace, reward: Reward, hidden, out_dim, min_std: float = 0.02,
                     members: int = 1, kappa: float = 1.0, features: str = "place_v1") -> FeatureValue:
    """Task-C value on task-relative features; members > 1 gives a pessimistic ensemble (mean + kappa * std)."""
    dims = (PandaDrawerPlace.VALUE_FEATURE_VERSIONS[features], len(reward.terms))
    net = (EnsembleValueNet(*dims, hidden=hidden, out_dim=out_dim, members=members, kappa=kappa) if members > 1
           else ValueNet(*dims, hidden=hidden, out_dim=out_dim))
    return FeatureValue(net, place_value_features(env, reward, features), min_std=min_std)


def load_place_value(path, env: PandaDrawerPlace, reward: Reward, kappa: Optional[float] = None) -> FeatureValue:
    """Load a task-C value checkpoint with the feature version it was trained on (``place_v1`` if untagged).

    ``kappa`` overrides the ensemble's pessimism (mean + kappa * std) at evaluation time.
    """
    ckpt = torch.load(path, weights_only=False)
    version = ckpt.get("features", "place_v1")
    net = value_from_checkpoint(ckpt)
    if net.config()["nx"] != PandaDrawerPlace.VALUE_FEATURE_VERSIONS[version]:
        raise ValueError(f"{path}: network input {net.config()['nx']} does not match features {version!r}")
    if kappa is not None:
        if not hasattr(net, "kappa"):
            raise ValueError(f"{path}: kappa only applies to an ensemble value")
        net.kappa = float(kappa)
    return FeatureValue(net, place_value_features(env, reward, version)).eval()


@torch.no_grad()
def place_normalization_states(env: PandaDrawerPlace, n_random: int, n_starts: int, steps: int,
                               generator: torch.Generator) -> Tensor:
    """sample_states plus random-action rollouts from the episode starts (velocities, servo lag vary)."""
    xs = [env.sample_states(n_random, generator)]
    x = env.sample_start_states(n_starts, generator, settle_steps=0)
    u = torch.zeros(n_starts, env.nu)
    for t in range(steps):
        if t % 5 == 0:
            u = 2 * torch.rand(n_starts, env.nu, generator=generator) - 1
            u[:, :N_ARM] *= env.cfg.u_max
        x = env.step(x, u)
        xs.append(x)
    return torch.cat(xs)


# --------------------------------------------------------------------------- #
# episodes
# --------------------------------------------------------------------------- #
@dataclass
class PlaceStats:
    traj: Tensor  # [B, T+1, nx] (frozen after success / dropping the block)
    success: Tensor  # [B] bool
    steps: Tensor  # [B] control steps until success (max_steps if failed)
    grasped: Tensor  # [B] bool, both fingers on the block at some point (stage 1)
    lifted: Tensor  # [B] bool, block 3 cm above the table at some point (stage 2)
    final_dist: Tensor  # [B] block distance to drawer_slot at the end [m]
    max_tilt: Tensor  # [B] [deg]
    table_steps: Tensor  # [B] control steps with arm-table contact
    cabinet_steps: Tensor  # [B] control steps with arm-cabinet contact
    cost: Tensor  # [B] accumulated task cost (until success / end)
    ctrl: Tensor  # [B, T, nu] controls applied (zero once an episode has ended)

    def summary(self, dt: float) -> dict:
        s = self.success
        return {
            "success_rate": s.float().mean().item(),
            "grasped_rate": self.grasped.float().mean().item(),
            "lifted_rate": self.lifted.float().mean().item(),
            "mean_time_success": (self.steps[s].float().mean().item() * dt) if s.any() else float("nan"),
            "median_final_dist_cm": 100 * self.final_dist.median().item(),
            "mean_max_tilt_deg": self.max_tilt.mean().item(),
            "mean_table_steps": self.table_steps.float().mean().item(),
            "mean_cabinet_steps": self.cabinet_steps.float().mean().item(),
            "mean_cost": self.cost.mean().item(),
        }


@torch.no_grad()
def run_place_episodes(env: PandaDrawerPlace, reward: Reward, controller, x0: Tensor, psi: Tensor,
                       max_steps: int, verbose: bool = False) -> PlaceStats:
    """Run B episodes in parallel on ``env`` until success, a dropped block or max_steps.

    Success: ``env.placed`` (block resting in the drawer, upright, released) for
    t_hold seconds in a row.  An episode that has ended stops moving.
    ``controller`` needs ``reset()`` and ``act(x, psi)``; an MPC warm start
    (``controller.theta``) is trimmed to the episodes still running.
    """
    B = x0.shape[0]
    hold_needed = max(1, int(round(env.cfg.t_hold / env.dt)))
    controller.reset()
    x = x0.clone()
    done = torch.zeros(B, dtype=torch.bool)
    off = torch.zeros(B, dtype=torch.bool)
    hold = torch.zeros(B, dtype=torch.long)
    steps = torch.full((B,), max_steps)
    cost = torch.zeros(B)
    table = torch.zeros(B, dtype=torch.long)
    cabinet = torch.zeros(B, dtype=torch.long)
    grasped = env.grasped(x)
    lift_z = env.cfg.table_z + env.cfg.box_half + 0.03
    lifted = x[:, env.sl_box_pos][:, 2] > lift_z
    traj, tilts, ctrls = [x], [env.tilt_deg(x)], []
    prev_idx = torch.arange(B)
    for t in range(max_steps):
        active = ~(done | off)
        idx = active.nonzero().squeeze(1)
        theta = getattr(controller, "theta", None)
        if theta is not None and len(theta) != len(idx):
            controller.theta = theta[torch.isin(prev_idx, idx)]  # rows of controller.theta = prev_idx
        u = torch.zeros(B, env.nu)
        u[idx] = controller.act(x[idx], psi[idx])
        prev_idx = idx
        ctrls.append(u)
        xn = env.step(x, u)
        c = reward.stage_cost(env, xn, u, psi)
        cost = cost + torch.where(active, c, torch.zeros_like(c))
        table = table + (active & (xn[:, env.i_flag["arm_table"]] > 0)).long()
        cabinet = cabinet + (active & (xn[:, env.i_flag["arm_cabinet"]] > 0)).long()
        x = torch.where(active[:, None], xn, x)
        grasped |= env.grasped(x)
        lifted |= x[:, env.sl_box_pos][:, 2] > lift_z
        hold = torch.where(env.placed(x), hold + 1, torch.zeros_like(hold))
        newly = (hold >= hold_needed) & ~done
        steps[newly] = t + 1
        done |= newly
        off |= env.dropped(x)
        traj.append(x)
        tilts.append(env.tilt_deg(x))
        if verbose and t % 25 == 0:
            dist = env.errors(x)[0]
            print(f"    t={(t + 1) * env.dt:5.2f}s  slot dist cm {np.round(100 * dist.numpy(), 1)}  "
                  f"grasped {int(grasped.sum())}  done {int(done.sum())}/{B}", flush=True)
        if (done | off).all():
            break
    return PlaceStats(traj=torch.stack(traj, 1), success=done, steps=steps, grasped=grasped, lifted=lifted,
                      final_dist=env.errors(x)[0], max_tilt=torch.stack(tilts, 1).amax(1), table_steps=table,
                      cabinet_steps=cabinet, cost=cost, ctrl=torch.stack(ctrls, 1))


# --------------------------------------------------------------------------- #
# video
# --------------------------------------------------------------------------- #
PLACE_CAMERA = {"lookat": (0.55, 0.08, 0.45), "distance": 1.3, "azimuth": 210, "elevation": -35}


def render_place_frames(env: PandaDrawerPlace, states: Tensor, width: int = 640, height: int = 480,
                        camera: Optional[dict] = None) -> list:
    """Render a state trajectory [T, nx] offscreen: T RGB arrays [h, w, 3]."""
    import mujoco

    m = env.model
    d = mujoco.MjData(m)
    frames = []
    with mujoco.Renderer(m, height=height, width=width) as r:
        cam = mujoco.MjvCamera()
        c = {**PLACE_CAMERA, **(camera or {})}
        cam.lookat[:] = c["lookat"]
        cam.distance, cam.azimuth, cam.elevation = c["distance"], c["azimuth"], c["elevation"]
        for x in states:
            env.to_mjdata(x, d)
            r.update_scene(d, camera=cam)
            frames.append(r.render().copy())
    return frames


def save_place_video(env: PandaDrawerPlace, states: Tensor, path: str | Path, fps: int = 25) -> None:
    from rloc.eval.arm import write_video

    write_video(render_place_frames(env, states), path, fps=fps)
