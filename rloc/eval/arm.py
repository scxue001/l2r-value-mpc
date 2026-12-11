"""Closed-loop evaluation for the arm tasks (task A: push a block to a target)."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from rloc.core.mppi import MPPI, MPCController, MPPIConfig
from rloc.core.reward_api import Reward
from rloc.core.value_net import EnsembleValueNet, FeatureValue, ValueNet, value_from_checkpoint
from rloc.envs.panda_push import PandaPush, PandaPushConfig
from rloc.eval.common import seeded


def make_push_envs(cfg: dict, n_threads: Optional[int] = None) -> tuple[PandaPush, PandaPush, Reward]:
    """(planner env, real env, task-A reward) from the ``env`` section of a config."""
    names = {f.name for f in fields(PandaPushConfig)}
    kw = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.get("env", {}).items() if k in names}
    plan = PandaPush(PandaPushConfig(**{**kw, "fidelity": "plan"}), n_threads=n_threads)
    real = PandaPush(PandaPushConfig(**{**kw, "fidelity": "real"}), n_threads=n_threads)
    return plan, real, PandaPush.default_reward()


def make_push_psi(env: PandaPush, reward: Reward, targets: torch.Tensor, spec: dict) -> torch.Tensor:
    """psi [n, P] for targets [n, 2] and a weight spec (``block_to_target`` / ``palm_to_block`` / ...)."""
    return env.make_psi(reward, targets, target_weight=spec["block_to_target"],
                        palm_weight=spec.get("palm_to_block", 0.0), upright_weight=spec["upright"],
                        table_weight=spec["table_contact"], effort_weight=spec["effort"])


def knots_for(H: int, spacing: int) -> Optional[int]:
    """Spline knots for horizon H: per-step controls up to ``spacing``, then one knot every ``spacing`` steps."""
    return None if H <= spacing else -(-H // spacing) + 1


PUSH_CONTROLLERS = ["goal only", "L2R", "push-point", "V + goal only", "V + L2R"]


def push_controller_psi(cfg: dict, env: PandaPush, reward: Reward, name: str, targets: torch.Tensor) -> torch.Tensor:
    """psi of a controller in PUSH_CONTROLLERS: the L2R weights for "L2R" / "V + L2R", goal-only otherwise."""
    return make_push_psi(env, reward, targets, cfg["reward"]["l2r" if name.endswith("L2R") else "goal_only"])


def make_push_controller(cfg: dict, env: PandaPush, reward: Reward, name: str, H: int, net=None,
                         seed: Optional[int] = None, knot_spacing: Optional[int] = None) -> MPCController:
    """One of PUSH_CONTROLLERS at horizon H, planning on ``env`` with the config's sampler settings.

    "push-point" adds the hand-written HW4 push-point shaping to the planner
    cost; the "V + ..." controllers use ``net`` as terminal cost.
    """
    m = cfg["mppi"]
    spacing = knot_spacing or cfg["compare"]["knot_spacing"]
    spec = MPPIConfig(horizon=H, num_samples=m["num_samples"], num_iters=m["num_iters"],
                      noise_sigma=m["noise_sigma"], temperature=m["temperature"], update=m["update"],
                      num_knots=knots_for(H, spacing))
    stage = lambda x, u, p: reward.stage_cost(env, x, u, p)  # noqa: E731
    if name == "push-point":
        w = cfg["reward"]["push_point_weight"]
        stage = lambda x, u, p: (reward.stage_cost(env, x, u, p)  # noqa: E731
                                 + env.push_point_shaping(x, env.target_from_psi(reward, p)[..., :2], w))
    if name.startswith("V") and net is None:
        raise ValueError(f"{name} needs a value network")
    term = (lambda x, p: net(x, p)) if name.startswith("V") else None
    seed = cfg["eval"]["seed"] + 1 if seed is None else seed
    return MPCController(MPPI(env.step, stage, env.u_low, env.u_high, spec, terminal_cost_fn=term,
                              generator=seeded(seed)))


def push_value_features(env: PandaPush, reward: Reward):
    """features(x, psi) -> (z [..., 45], term weights [..., n_terms]) for FeatureValue."""
    w_idx = [reward._slices[name][0] for name in reward.terms]

    def features(x, psi):
        psi = psi.expand(*x.shape[:-1], psi.shape[-1])
        target = PandaPush.target_from_psi(reward, psi)
        return env.value_features(x, target), psi[..., w_idx]

    return features


def make_push_value(env: PandaPush, reward: Reward, hidden, out_dim, min_std: float = 0.02,
                    members: int = 1, kappa: float = 1.0) -> FeatureValue:
    """Task-A value on task-relative features; members > 1 gives a pessimistic ensemble (mean + kappa * std)."""
    dims = (PandaPush.VALUE_FEATURE_DIM, len(reward.terms))
    net = (EnsembleValueNet(*dims, hidden=hidden, out_dim=out_dim, members=members, kappa=kappa) if members > 1
           else ValueNet(*dims, hidden=hidden, out_dim=out_dim))
    return FeatureValue(net, push_value_features(env, reward), min_std=min_std)


@torch.no_grad()
def push_normalization_states(env: PandaPush, n_random: int, n_starts: int, steps: int,
                              generator: torch.Generator) -> torch.Tensor:
    """A representative batch for the value's input normalization.

    sample_states are almost at rest, so velocities and servo lag barely vary
    there.  Add states from random-action rollouts (piecewise constant u,
    changed every 5 steps) from the evaluation starts.
    """
    xs = [env.sample_states(n_random, generator)]
    x = env.sample_start_states(n_starts, generator, settle_steps=0)
    u = torch.zeros(n_starts, env.nu)
    for t in range(steps):
        if t % 5 == 0:
            u = env.cfg.u_max * (2 * torch.rand(n_starts, env.nu, generator=generator) - 1)
        x = env.step(x, u)
        xs.append(x)
    return torch.cat(xs)


def load_push_value(path, env: PandaPush, reward: Reward) -> FeatureValue:
    ckpt = torch.load(path)
    return FeatureValue(value_from_checkpoint(ckpt), push_value_features(env, reward)).eval()


@dataclass
class PushStats:
    traj: torch.Tensor  # [B, T+1, nx] (frozen after success / falling off)
    success: torch.Tensor  # [B] bool
    steps: torch.Tensor  # [B] control steps until success (max_steps if failed)
    moved: torch.Tensor  # [B] bool, block moved >= 1 cm (stage 1: reached and pushed it)
    final_err: torch.Tensor  # [B] block xy error at the end [m]
    max_tilt: torch.Tensor  # [B] [deg]
    table_steps: torch.Tensor  # [B] control steps with arm-table contact
    cost: torch.Tensor  # [B] accumulated task cost (until success / end)
    ctrl: torch.Tensor  # [B, T, nu] controls applied (zero once an episode has ended)

    def summary(self, dt: float) -> dict:
        s = self.success
        return {
            "success_rate": s.float().mean().item(),
            "moved_rate": self.moved.float().mean().item(),
            "mean_time_success": (self.steps[s].float().mean().item() * dt) if s.any() else float("nan"),
            "median_final_err_cm": 100 * self.final_err.median().item(),
            "mean_max_tilt_deg": self.max_tilt.mean().item(),
            "mean_table_steps": self.table_steps.float().mean().item(),
            "mean_cost": self.cost.mean().item(),
        }


@torch.no_grad()
def run_push_episodes(env: PandaPush, reward: Reward, controller: MPCController, x0: torch.Tensor,
                      psi: torch.Tensor, max_steps: int, verbose: bool = False) -> PushStats:
    """Run B episodes in parallel on ``env`` (the "real" model) until success or max_steps.

    Success (HW4 rule): block within tol_pos of the target and upright, for
    t_hold seconds in a row.  An episode that succeeded stops moving.
    """
    target = PandaPush.target_from_psi(reward, psi)[:, :2]
    B = x0.shape[0]
    hold_needed = max(1, int(round(env.cfg.t_hold / env.dt)))
    controller.reset()
    x = x0.clone()
    block0 = x0[:, env.sl_box_pos].clone()
    done = torch.zeros(B, dtype=torch.bool)
    off = torch.zeros(B, dtype=torch.bool)
    hold = torch.zeros(B, dtype=torch.long)
    steps = torch.full((B,), max_steps)
    cost = torch.zeros(B)
    table = torch.zeros(B, dtype=torch.long)
    traj, tilts, ctrls = [x], [env.errors(x, target)[1]], []
    prev_idx = torch.arange(B)
    for t in range(max_steps):
        active = ~(done | off)
        # plan only for unfinished episodes (keeping their warm starts)
        idx = active.nonzero().squeeze(1)
        if controller.theta is not None and len(controller.theta) != len(idx):
            controller.theta = controller.theta[torch.isin(prev_idx, idx)]  # rows of controller.theta = prev_idx
        u = torch.zeros(B, env.nu)
        u[idx] = controller.act(x[idx], psi[idx])
        prev_idx = idx
        ctrls.append(u)
        xn = env.step(x, u)
        c = reward.stage_cost(env, xn, u, psi)
        cost = cost + torch.where(active, c, torch.zeros_like(c))
        table = table + (active & (xn[:, env.i_arm_table] > 0)).long()
        x = torch.where(active[:, None], xn, x)
        hold = torch.where(env.within_tol(x, target), hold + 1, torch.zeros_like(hold))
        newly = (hold >= hold_needed) & ~done
        steps[newly] = t + 1
        done |= newly
        off |= env.off_table(x)
        traj.append(x)
        tilts.append(env.errors(x, target)[1])
        if verbose and t % 25 == 0:
            e = env.errors(x, target)[0]
            print(f"    t={(t + 1) * env.dt:5.2f}s  err cm {np.round(100 * e.numpy(), 1)}  done {int(done.sum())}/{B}",
                  flush=True)
        if (done | off).all():
            break
    traj = torch.stack(traj, 1)
    moved = (traj[:, :, env.sl_box_pos][:, :, :2] - block0[:, None, :2]).norm(dim=-1).amax(1) > 0.01
    return PushStats(traj=traj, success=done, steps=steps, moved=moved,
                     final_err=env.errors(x, target)[0], max_tilt=torch.stack(tilts, 1).amax(1),
                     table_steps=table, cost=cost, ctrl=torch.stack(ctrls, 1))


DEFAULT_CAMERA = {"lookat": (0.55, 0.0, 0.45), "distance": 1.3, "azimuth": 150, "elevation": -30}


def render_frames(env: PandaPush, states: torch.Tensor, target_xy, width: int = 640, height: int = 480,
                  camera: Optional[dict] = None) -> list:
    """Render a state trajectory [T, nx] offscreen (MUJOCO_GL=egl on headless machines): T RGB arrays [h, w, 3].
    camera: free-camera settings (keys of DEFAULT_CAMERA)."""
    import mujoco

    m = env.model
    d = mujoco.MjData(m)
    frames = []
    with mujoco.Renderer(m, height=height, width=width) as r:
        cam = mujoco.MjvCamera()
        c = {**DEFAULT_CAMERA, **(camera or {})}
        cam.lookat[:] = c["lookat"]
        cam.distance, cam.azimuth, cam.elevation = c["distance"], c["azimuth"], c["elevation"]
        for x in states:
            env.to_mjdata(x, d)
            d.mocap_pos[0] = [float(target_xy[0]), float(target_xy[1]), env.target_z()]
            mujoco.mj_forward(m, d)
            r.update_scene(d, camera=cam)
            frames.append(r.render().copy())
    return frames


def write_video(frames: list, path: str | Path, fps: int = 25, crf: int = 28) -> None:
    """Write RGB frames to an mp4 (H.264, small: constant quality crf) or a gif.  Needs the [video] extra."""
    import imageio.v2 as imageio  # optional dependency, only needed for videos

    if str(path).endswith(".mp4"):
        imageio.mimsave(str(path), frames, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=8,
                        ffmpeg_params=["-crf", str(crf), "-preset", "slow", "-movflags", "+faststart"])
    else:
        imageio.mimsave(str(path), frames, fps=fps)


def save_video(env: PandaPush, states: torch.Tensor, target_xy, path: str | Path, fps: int = 25,
               width: int = 640, height: int = 480) -> None:
    """Render a state trajectory [T, nx] to an mp4/gif."""
    write_video(render_frames(env, states, target_xy, width, height), path, fps=fps)


@torch.no_grad()
def sample_offset_episodes(env: PandaPush, offset_xy, n: int, keep, generator: Optional[torch.Generator] = None,
                           settle_steps: int = 10, tries: int = 200) -> torch.Tensor:
    """n start states [n, nx] whose block start + ``offset_xy`` [2] (m) passes ``keep(targets [m, 2]) -> [m] bool``.

    For instructions that push by a fixed offset: draws evaluation starts
    (``sample_start_states``) and keeps those for which the intended target
    lies where ``keep`` allows (e.g. the part of the table the value was
    trained on), then lets the arm settle.
    """
    off = torch.as_tensor(offset_xy, dtype=torch.float32)
    out, have = [], 0
    for _ in range(tries):
        x = env.sample_start_states(2 * n, generator, settle_steps=0)
        ok = keep(x[:, env.sl_box_pos][:, :2] + off)
        out.append(x[ok])
        have += int(ok.sum())
        if have >= n:
            break
    else:
        raise RuntimeError(f"no start fits the offset {off.tolist()} often enough")
    x0 = torch.cat(out)[:n]
    for _ in range(settle_steps):
        x0 = env.step(x0, torch.zeros(n, env.nu))
    return x0
