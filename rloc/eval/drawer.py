"""Task B (open the drawer): environments, controllers, episodes, value set-up.

The counterpart of ``rloc/eval/place.py`` for task C.  Controllers:

* "goal only" / "L2R": sampling MPC on the task reward (``cfg["reward"]``);
* "V + goal only" / "V + L2R": the same with a learned terminal value;
* "staged shaping": goal-only reward plus hand-written stage logic in the
  planner cost (``staged_shaping``), the task-B counterpart of task A's
  push-point shaping;
* "scripted": a hand-written grasp-and-pull policy (``ScriptedOpenController``),
  used to collect demonstrations for value iteration.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from rloc.core.mppi import MPPI, MPCController, MPPIConfig
from rloc.core.reward_api import Reward
from rloc.core.value_net import EnsembleValueNet, FeatureValue, ValueNet, value_from_checkpoint
from rloc.envs.panda_drawer_open import GRIP_MAX, N_ARM, PandaDrawerOpen, PandaDrawerOpenConfig
from rloc.eval.common import seeded

Tensor = torch.Tensor


# --------------------------------------------------------------------------- #
# environments and psi
# --------------------------------------------------------------------------- #
def make_open_envs(cfg: dict, n_threads: Optional[int] = None
                   ) -> tuple[PandaDrawerOpen, PandaDrawerOpen, Reward]:
    """(planner env, real env, task-B reward) from the ``env`` section of a config (unknown keys raise)."""
    names = {f.name for f in fields(PandaDrawerOpenConfig)}
    env_cfg = cfg.get("env", {})
    unknown = set(env_cfg) - names
    if unknown:
        raise KeyError(f"unknown env keys in config: {sorted(unknown)}")
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in env_cfg.items()}
    plan = PandaDrawerOpen(PandaDrawerOpenConfig(**{**kw, "fidelity": "plan"}), n_threads=n_threads)
    real = PandaDrawerOpen(PandaDrawerOpenConfig(**{**kw, "fidelity": "real"}), n_threads=n_threads)
    return plan, real, PandaDrawerOpen.default_reward()


def make_open_psi(cfg: dict, reward: Reward, spec: dict, n: int, drawer_target=None) -> Tensor:
    """psi [n, P] from a weight spec of the config's ``reward`` section.

    The drawer target is ``reward_targets.drawer`` (a fraction of the travel)
    unless ``drawer_target`` (scalar or [n]) is given; the gripper target is
    ``reward_targets.gripper``.
    """
    t = cfg.get("reward_targets", {})
    drawer = t.get("drawer", 1.0) if drawer_target is None else drawer_target
    return PandaDrawerOpen.make_psi(reward, spec, drawer_target=drawer, gripper_target=t.get("gripper", 0.0), n=n)


def make_value_psi_sampler(cfg: dict, reward: Reward):
    """(n, gen) -> psi [n, P] for value iteration: random drawer weight and target, palm_to_handle
    off with probability ``palm_zero_prob`` and random otherwise, fixed regularisers."""
    vc, base = cfg["value"], cfg["reward"]["goal_only"]

    def sample(n, g):
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g)  # noqa: E731
        palm = u(*vc["palm_weight_range"])
        palm = torch.where(torch.rand(n, generator=g) < vc["palm_zero_prob"], torch.zeros(n), palm)
        spec = {**base, "drawer_opening": u(*vc["drawer_weight_range"]), "palm_to_handle": palm}
        return make_open_psi(cfg, reward, spec, n, drawer_target=u(*vc["drawer_target_range"]))

    return sample


# --------------------------------------------------------------------------- #
# hand-written grasp-and-pull controller
# --------------------------------------------------------------------------- #
@dataclass
class ScriptedOpenConfig:
    tilt_deg: float = 60.0  # approach axis tilted this far from straight down towards the cabinet (+x)
    pre_back: float = 0.08  # palm this far back along the approach axis before going in [m]
    grasp_depth: float = 0.0  # palm this far past the bar centre along the approach axis [m]; deeper grasps
                              # push the fingertips into the cabinet (about 10 contact steps at 0.01)
    max_rot: float = 0.06  # largest commanded hand rotation per control step [rad] (1.5 rad/s)
    grip_open: float = 0.03  # finger opening per finger while approaching [m]
    step: float = 0.02  # largest commanded palm displacement per control step [m] (0.5 m/s)
    insert_step: float = 0.01  # the same while going in along the approach axis
    pull_step: float = 0.006  # the same while pulling (0.15 m/s)
    pull_margin: float = 0.01  # pull this far past target_open [m]
    rise: float = 0.08  # palm this far above the pre-grasp point while still far from it [m]
    near: float = 0.04  # palm within this of the pre-grasp point (xy) leaves the raised path [m]
    tol_line: float = 0.006  # palm within this of the approach line starts going in [m]
    tol_insert: float = 0.015  # ... and keeps going in while within this [m]
    tol_grasp: float = 0.008  # palm within this of the handle centre: close [m]
    hold_dist: float = 0.02  # handle within this of the palm while the gripper is closing counts as grasping [m]
    ik_iters: int = 30


class ScriptedOpenController:
    """Hand-written grasp-and-pull policy: state feedback, no memory.

    Every step it reads the phase off the state and moves the palm one step
    towards that phase's waypoint with IK (hand tilted ``tilt_deg`` towards
    the cabinet, fingers closing above and below the bar).

    phase      when                                              palm waypoint                  gripper
    approach   palm off the approach line                         pre-grasp point (pre_back      open to grip_open
                                                                  before the handle; ``rise``
                                                                  above it while far away)
    insert     on the approach line, not at the handle            handle centre                  open to grip_open
    close      palm at the handle, or closing on it               handle centre                  close
    pull       closed on the handle, drawer short of               moves with the handle          close
               target_open + margin
    hold       closed on the handle, drawer far enough open       stay                           close

    The grasp point is ``grasp_depth`` past the bar centre along the approach
    axis.  "Closing on it" = the gripper target has started to close and the
    palm is within ``hold_dist`` of the grasp point; "closed" = the target is below 0.3 of
    fully open.  The first keeps the controller from re-opening the hand when
    the palm moves a few millimetres while the fingers close.  A straight-down grasp is not possible here:
    the hand's 20 cm body, which lies along the finger axis, hits the cabinet
    top; a horizontal one puts link5 into the table.
    """

    theta = None  # no warm start to trim (see run_open_episodes)

    def __init__(self, env: PandaDrawerOpen, cfg: Optional[ScriptedOpenConfig] = None):
        self.env, self.cfg = env, cfg or ScriptedOpenConfig()
        a = math.radians(self.cfg.tilt_deg)
        self.z_axis = np.array([math.sin(a), 0.0, -math.cos(a)])
        self.y_axis = np.array([math.cos(a), 0.0, math.sin(a)])
        self.last_phase: list[str] = []

    def reset(self) -> None:
        pass

    def _hand_fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Palm position [3] and hand rotation matrix [3, 3] for arm joints q."""
        import mujoco

        m, d = self.env.model, self.env._d
        d.qpos[:N_ARM] = q
        mujoco.mj_kinematics(m, d)
        hand = m.body("hand").id
        R = d.xmat[hand].reshape(3, 3).copy()
        return d.xpos[hand] + self.env.cfg.palm_offset * R[:, 2], R

    def _turn_towards(self, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(z, y) axes of R turned towards the grasp orientation by at most ``max_rot``.

        Asking IK for the full 60 degree turn at once makes the arm swing the
        palm down into the table while the joint-speed limit holds it back.
        """
        R_des = np.stack([np.cross(self.y_axis, self.z_axis), self.y_axis, self.z_axis], 1)
        E = R_des @ R.T
        angle = math.acos(max(-1.0, min(1.0, (np.trace(E) - 1.0) / 2.0)))
        if angle <= self.cfg.max_rot or angle > math.pi - 1e-6:
            return self.z_axis, self.y_axis
        k = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / (2.0 * math.sin(angle))
        K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
        a = self.cfg.max_rot
        Rs = (np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * K @ K) @ R
        return Rs[:, 2], Rs[:, 1]

    def _phase(self, x: Tensor) -> tuple[str, np.ndarray, float, float]:
        """(phase, desired palm [3], gripper target opening [m], step size) for one state x [nx]."""
        env, c = self.env, self.cfg
        h, p = x[env.sl_handle].double().numpy(), x[env.sl_palm].double().numpy()
        g = h + c.grasp_depth * self.z_axis  # palm position of the grasp
        gref, dist = float(x[env.i_gref]), float(np.linalg.norm(g - p))
        if gref < 0.9 * c.grip_open and dist < c.hold_dist and gref >= 0.3 * GRIP_MAX:
            return "close", g, 0.0, c.step
        if gref < 0.3 * GRIP_MAX and dist < c.hold_dist:
            goal = env.cfg.target_open + c.pull_margin
            remaining = goal - float(env.opening_m(x))
            if remaining > 0:  # follow the handle out, and keep the palm at the grasp point on it
                axis = env._drawer_axis.double().numpy()
                return "pull", g + remaining * axis, 0.0, c.pull_step
            return "hold", g, 0.0, c.pull_step
        e = p - g
        along = float(e @ self.z_axis)  # < 0: palm in front of the handle along the approach axis
        off_line = np.linalg.norm(e - along * self.z_axis)
        on_line = off_line < c.tol_line or (off_line < c.tol_insert and -c.pre_back - 0.01 < along < 0.01)
        if not on_line:
            pre = g - c.pre_back * self.z_axis
            if np.linalg.norm((p - pre)[:2]) > c.near:  # far away: travel above the pre-grasp point
                return "approach", pre + np.array([0.0, 0.0, c.rise]), c.grip_open, c.step
            return "approach", pre, c.grip_open, c.step
        if dist > c.tol_grasp:
            return "insert", g, c.grip_open, c.insert_step
        return "close", g, 0.0, c.step

    @torch.no_grad()
    def act(self, x: Tensor, psi: Tensor) -> Tensor:
        env, c = self.env, self.cfg
        u = torch.zeros(len(x), env.nu)
        self.last_phase = []
        for i in range(len(x)):
            phase, want, grip, step = self._phase(x[i])
            self.last_phase.append(phase)
            q_ref = x[i, env.sl_qref].double().numpy()
            # move the commanded palm by the measured error, so servo sag does not accumulate
            delta = want - x[i, env.sl_palm].double().numpy()
            n = np.linalg.norm(delta)
            if n > step:
                delta *= step / n
            palm_cmd, R_cmd = self._hand_fk(q_ref)
            z_axis, y_axis = self._turn_towards(R_cmd)
            q = env.ik(palm_cmd + delta, x[i, env.sl_qref], iters=c.ik_iters, z_axis=z_axis, y_axis=y_axis)
            ua = (q - x[i, env.sl_qref]) / env.dt  # joint velocities scaled together (see ScriptedPlaceController)
            over = float(ua.abs().max()) / env.cfg.u_max
            u[i, :N_ARM] = ua / over if over > 1.0 else ua
            g = (grip - float(x[i, env.i_gref])) / (env.dt * env.cfg.grip_speed)
            u[i, N_ARM] = max(-1.0, min(1.0, g))
        return u


# --------------------------------------------------------------------------- #
# MPC controllers
# --------------------------------------------------------------------------- #
OPEN_CONTROLLERS = ["goal only", "L2R", "staged shaping", "V + goal only", "V + L2R", "scripted"]
MPC_CONTROLLERS = [c for c in OPEN_CONTROLLERS if c != "scripted"]


def staged_shaping(env: PandaDrawerOpen, x: Tensor, w_reach: float, w_close: float,
                   close_dist: float = 0.03) -> Tensor:
    """Hand-written stage logic for the planner cost [...] (times dt, like a stage cost).

    Until the hand holds the handle: w_reach * ||palm - handle|| (reach it), plus
    w_close * finger opening once the palm is within ``close_dist`` (close on it).
    Once ``env.held``, both terms switch off and the drawer term pulls.  It
    needs the stage, which one fixed L2R reward cannot express.
    """
    d = env.palm_handle_dist(x)
    not_held = (~env.held(x)).float()
    near = (d < close_dist).float()
    return env.dt * not_held * (w_reach * d + w_close * near * env.gripper_opening(x))


def knots_for(H: int, spacing: int) -> Optional[int]:
    """Spline knots for horizon H: per-step controls up to ``spacing``, then one knot every ``spacing`` steps."""
    return None if H <= spacing else -(-H // spacing) + 1


def open_controller_psi(cfg: dict, reward: Reward, name: str, n: int) -> Tensor:
    """psi of a controller in OPEN_CONTROLLERS: the L2R weights for "L2R" / "V + L2R", goal-only otherwise."""
    return make_open_psi(cfg, reward, cfg["reward"]["l2r" if name.endswith("L2R") else "goal_only"], n)


def make_open_controller(cfg: dict, env: PandaDrawerOpen, reward: Reward, name: str, H: int = 5, net=None,
                         seed: Optional[int] = None, knot_spacing: int = 5):
    """One of OPEN_CONTROLLERS at horizon H, planning on ``env`` with the config's sampler settings."""
    if name == "scripted":
        return ScriptedOpenController(env, ScriptedOpenConfig(**cfg.get("scripted", {})))
    if name not in OPEN_CONTROLLERS:
        raise ValueError(f"unknown controller {name!r}; choose from {OPEN_CONTROLLERS}")
    if name.startswith("V") and net is None:
        raise ValueError(f"{name} needs a value network")
    m = cfg["mppi"]
    spec = MPPIConfig(horizon=H, num_samples=m["num_samples"], num_iters=m["num_iters"],
                      noise_sigma=m["noise_sigma"], temperature=m["temperature"], update=m["update"],
                      num_knots=knots_for(H, knot_spacing))
    stage = lambda x, u, p: reward.stage_cost(env, x, u, p)  # noqa: E731
    if name == "staged shaping":
        sh = cfg["shaping"]
        stage = lambda x, u, p: (reward.stage_cost(env, x, u, p)  # noqa: E731
                                 + staged_shaping(env, x, sh["reach_weight"], sh["close_weight"], sh["close_dist"]))
    term = (lambda x, p: net(x, p)) if name.startswith("V") else None
    seed = cfg["eval"]["seed"] + 1 if seed is None else seed
    return MPCController(MPPI(env.step, stage, env.u_low, env.u_high, spec, terminal_cost_fn=term,
                              generator=seeded(seed)))


# --------------------------------------------------------------------------- #
# value function
# --------------------------------------------------------------------------- #
def open_value_features(env: PandaDrawerOpen, reward: Reward):
    """features(x, psi) -> (z [..., 33], w) for FeatureValue.

    z = env.value_features(x) plus (drawer target - opening), the one reward
    parameter that changes between instructions; w = the term weights and the
    drawer target.
    """
    w_idx = [reward._slices[name][0] for name in reward.terms]
    t_idx = reward._slices["drawer_opening"][0] + 1

    def features(x, psi):
        psi = psi.expand(*x.shape[:-1], psi.shape[-1])
        target = psi[..., t_idx, None]
        z = torch.cat([env.value_features(x), target - env.drawer_opening(x)[..., None]], -1)
        return z, torch.cat([psi[..., w_idx], target], -1)

    return features


def make_open_value(env: PandaDrawerOpen, reward: Reward, hidden, out_dim, min_std: float = 0.02,
                    members: int = 1, kappa: float = 1.0) -> FeatureValue:
    """Task-B value on task-relative features; members > 1 gives a pessimistic ensemble (mean + kappa * std)."""
    dims = (PandaDrawerOpen.VALUE_FEATURE_DIM + 1, len(reward.terms) + 1)
    net = (EnsembleValueNet(*dims, hidden=hidden, out_dim=out_dim, members=members, kappa=kappa) if members > 1
           else ValueNet(*dims, hidden=hidden, out_dim=out_dim))
    return FeatureValue(net, open_value_features(env, reward), min_std=min_std)


def load_open_value(path, env: PandaDrawerOpen, reward: Reward) -> FeatureValue:
    ckpt = torch.load(path, weights_only=False)
    return FeatureValue(value_from_checkpoint(ckpt), open_value_features(env, reward)).eval()


@torch.no_grad()
def open_normalization_states(env: PandaDrawerOpen, n_random: int, n_starts: int, steps: int,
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
class OpenStats:
    traj: Tensor  # [B, T+1, nx] (frozen after success)
    success: Tensor  # [B] bool
    steps: Tensor  # [B] control steps until success (max_steps if failed)
    reached: Tensor  # [B] bool, palm within 3 cm of the handle at some point
    grasped: Tensor  # [B] bool, hand closed around the handle (env.held) at some point (stage 1)
    opened: Tensor  # [B] bool, drawer at target_open at some point, held or not
    max_open: Tensor  # [B] largest opening [m]
    final_open: Tensor  # [B] opening at the end [m]
    grasped_travel: Tensor  # [B] drawer travel (outwards) while the hand held the handle [m]
    travel: Tensor  # [B] all outward drawer travel [m]
    table_steps: Tensor  # [B] control steps with arm-table contact
    cabinet_steps: Tensor  # [B] control steps with arm-cabinet contact
    cost: Tensor  # [B] accumulated task cost (until success / end)
    ctrl: Tensor  # [B, T, nu] controls applied (zero once an episode has ended)

    def summary(self, dt: float) -> dict:
        s = self.success
        travel = self.travel.sum().item()
        return {
            "success_rate": s.float().mean().item(),
            "reached_rate": self.reached.float().mean().item(),
            "grasped_rate": self.grasped.float().mean().item(),
            "opened_rate": self.opened.float().mean().item(),
            "mean_time_success": (self.steps[s].float().mean().item() * dt) if s.any() else float("nan"),
            "median_final_open_cm": 100 * self.final_open.median().item(),
            "median_max_open_cm": 100 * self.max_open.median().item(),
            "grasped_travel_frac": self.grasped_travel.sum().item() / travel if travel > 0 else float("nan"),
            "mean_table_steps": self.table_steps.float().mean().item(),
            "mean_cabinet_steps": self.cabinet_steps.float().mean().item(),
            "mean_cost": self.cost.mean().item(),
        }


@torch.no_grad()
def run_open_episodes(env: PandaDrawerOpen, reward: Reward, controller, x0: Tensor, psi: Tensor,
                      max_steps: int, verbose: bool = False, stop_on_success: bool = True) -> OpenStats:
    """Run B episodes in parallel on ``env`` until success or max_steps.

    Success: ``env.opened`` (drawer at least target_open, by default with the
    hand closed around the handle) for t_hold seconds in a row.  ``grasped_travel``
    separates a drawer pulled by the handle from one pushed or hooked open.
    With ``stop_on_success=False`` every episode runs all max_steps (success is
    still recorded when first reached), so ``final_open`` shows where the
    drawer ends up, e.g. whether it overshoots a half-open target.
    """
    B = x0.shape[0]
    hold_needed = max(1, int(round(env.cfg.t_hold / env.dt)))
    controller.reset()
    x = x0.clone()
    done = torch.zeros(B, dtype=torch.bool)
    succeeded = torch.zeros(B, dtype=torch.bool)
    hold = torch.zeros(B, dtype=torch.long)
    steps = torch.full((B,), max_steps)
    cost, travel, g_travel = torch.zeros(B), torch.zeros(B), torch.zeros(B)
    table = torch.zeros(B, dtype=torch.long)
    cabinet = torch.zeros(B, dtype=torch.long)
    reached = env.palm_handle_dist(x) < 0.03
    grasped = env.held(x)
    opened = env.opening_m(x) >= env.cfg.target_open
    max_open = env.opening_m(x)
    traj, ctrls = [x], []
    prev_idx = torch.arange(B)
    for t in range(max_steps):
        active = ~done
        idx = active.nonzero().squeeze(1)
        theta = getattr(controller, "theta", None)
        if theta is not None and len(theta) != len(idx):
            controller.theta = theta[torch.isin(prev_idx, idx)]
        u = torch.zeros(B, env.nu)
        u[idx] = controller.act(x[idx], psi[idx])
        prev_idx = idx
        ctrls.append(u)
        xn = env.step(x, u)
        c = reward.stage_cost(env, xn, u, psi)
        cost = cost + torch.where(active, c, torch.zeros_like(c))
        out = (env.opening_m(xn) - env.opening_m(x)).clamp(min=0) * active
        both = env.held(x) & env.held(xn)
        travel, g_travel = travel + out, g_travel + out * both
        table = table + (active & (xn[:, env.i_flag["arm_table"]] > 0)).long()
        cabinet = cabinet + (active & (xn[:, env.i_flag["arm_cabinet"]] > 0)).long()
        x = torch.where(active[:, None], xn, x)
        reached |= env.palm_handle_dist(x) < 0.03
        grasped |= env.held(x)
        opened |= env.opening_m(x) >= env.cfg.target_open
        max_open = torch.maximum(max_open, env.opening_m(x))
        hold = torch.where(env.opened(x), hold + 1, torch.zeros_like(hold))
        newly = (hold >= hold_needed) & ~succeeded
        steps[newly] = t + 1
        succeeded |= newly
        if stop_on_success:
            done |= newly
        traj.append(x)
        if verbose and t % 25 == 0:
            print(f"    t={(t + 1) * env.dt:5.2f}s  opening cm {np.round(100 * env.opening_m(x).numpy(), 1)}  "
                  f"grasped {int(grasped.sum())}  done {int(done.sum())}/{B}", flush=True)
        if done.all():
            break
    return OpenStats(traj=torch.stack(traj, 1), success=succeeded, steps=steps, reached=reached, grasped=grasped,
                     opened=opened, max_open=max_open, final_open=env.opening_m(x), grasped_travel=g_travel,
                     travel=travel, table_steps=table, cabinet_steps=cabinet, cost=cost, ctrl=torch.stack(ctrls, 1))


# --------------------------------------------------------------------------- #
# video
# --------------------------------------------------------------------------- #
OPEN_CAMERA = {"lookat": (0.50, 0.15, 0.48), "distance": 1.2, "azimuth": 200, "elevation": -25}


def render_open_frames(env: PandaDrawerOpen, states: Tensor, width: int = 640, height: int = 480,
                       camera: Optional[dict] = None) -> list:
    """Render a state trajectory [T, nx] offscreen: T RGB arrays [h, w, 3]."""
    import mujoco

    m = env.model
    d = mujoco.MjData(m)
    frames = []
    with mujoco.Renderer(m, height=height, width=width) as r:
        cam = mujoco.MjvCamera()
        c = {**OPEN_CAMERA, **(camera or {})}
        cam.lookat[:] = c["lookat"]
        cam.distance, cam.azimuth, cam.elevation = c["distance"], c["azimuth"], c["elevation"]
        for x in states:
            env.to_mjdata(x, d)
            r.update_scene(d, camera=cam)
            frames.append(r.render().copy())
    return frames


def save_open_video(env: PandaDrawerOpen, states: Tensor, path: str | Path, fps: int = 25) -> None:
    from rloc.eval.arm import write_video

    write_video(render_open_frames(env, states), path, fps=fps)
