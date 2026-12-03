"""Task A: a Franka Panda pushes a block to a target on a table (MuJoCo).

Batched dynamics through ``mujoco.rollout`` behind the ``BatchedEnv``
interface, so the reward API, the sampling MPC and fitted value iteration
work unchanged.

Control.  ``u`` is a joint-target *velocity* q_ref_dot in [-u_max, u_max]^7.
The state carries the position-servo targets q_ref, and every control step
does ``q_ref <- clip(q_ref + dt * u, ctrlrange)``, then holds that target for
``dt`` seconds of physics.  ``u = 0`` means "hold", which is the centre of
the control box (the nominal plan of ``MPPI.init_theta``).  The gripper is
held closed.

State ``x`` (float32)::

    [ qpos (16) | qvel (15) | q_ref (7) | palm (3) | arm_table | palm_box ]

* qpos = 7 arm joints, 2 fingers, block free joint (pos 3, quat wxyz 4).
* palm = the point between the closed fingertips (L2R's "palm"),
  hand_pos + palm_offset * hand_zaxis.
* arm_table / palm_box are 1 when the arm touches the table / the hand body
  (not the fingers) touches the block.
The physics time is not part of the state.

Two fidelities of the same scene (as in HW4):
* ``plan``: timestep 5 ms, no collisions for link0-link5 and the floor.  Used
  inside the MPC and for value iteration.
* ``real``: timestep 2 ms, every collision.  The "robot" in evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np
import torch
from mujoco import rollout

from rloc.core.reward_api import ControlEffort, Distance, Penalty, PositionTarget, Reward
from rloc.envs.base import BatchedEnv
from rloc.runtime import available_cpus

Tensor = torch.Tensor
SCENE = Path(__file__).resolve().parents[2] / "assets" / "panda_push.xml"
FULLPHYSICS = mujoco.mjtState.mjSTATE_FULLPHYSICS
N_ARM = 7


@dataclass
class PandaPushConfig:
    fidelity: str = "plan"  # plan | real
    dt: float = 0.04  # control period [s]
    dt_plan: float = 0.005  # physics timestep of the planner model
    dt_real: float = 0.002  # physics timestep of the "real" model
    u_max: float = 1.0  # joint-target velocity bound [rad/s]
    gripper_ctrl: float = 0.0  # 0 = closed
    palm_offset: float = 0.105  # palm point below the hand frame [m]
    table_z: float = 0.42
    box_half: float = 0.04
    # regions on the table (x, y boxes) [m]
    start_x: tuple[float, float] = (0.45, 0.65)
    start_y: tuple[float, float] = (-0.15, 0.15)
    start_min_palm_dist: float = 0.10  # block start at least this far (xy) from the home palm
    goal_x: tuple[float, float] = (0.40, 0.75)
    goal_y: tuple[float, float] = (-0.30, 0.30)
    goal_dist: tuple[float, float] = (0.10, 0.25)  # target distance from the block start
    # success (HW4): block xy error, block tilt, held for t_hold
    tol_pos: float = 0.02
    tol_tilt_deg: float = 10.0
    t_hold: float = 0.5
    # sample_states: joint noise around home [rad], block anywhere in this box
    state_joint_std: tuple[float, ...] = (0.4, 0.35, 0.4, 0.35, 0.3, 0.3, 0.4)
    state_box_x: tuple[float, float] = (0.38, 0.80)
    state_box_y: tuple[float, float] = (-0.35, 0.35)
    n_threads: Optional[int] = None  # rollout threads (None: the job's CPU allocation)


class PandaPush(BatchedEnv):
    nu = N_ARM
    entities = ("palm", "block")

    def __init__(self, cfg: Optional[PandaPushConfig] = None, **overrides):
        cfg = cfg or PandaPushConfig()
        for k, v in overrides.items():
            setattr(cfg, k, v)
        if cfg.fidelity not in ("plan", "real"):
            raise ValueError(f"unknown fidelity {cfg.fidelity!r}")
        self.cfg = c = cfg
        self.model = m = mujoco.MjModel.from_xml_path(str(SCENE))
        m.opt.timestep = c.dt_plan if c.fidelity == "plan" else c.dt_real
        if c.fidelity == "plan":
            off = {"link0", "link1", "link2", "link3", "link4", "link5"}
            for g in range(m.ngeom):
                body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g])
                if body in off or mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) == "floor":
                    m.geom_contype[g] = 0
                    m.geom_conaffinity[g] = 0
        self.n_sub = int(round(c.dt / m.opt.timestep))
        if abs(self.n_sub * m.opt.timestep - c.dt) > 1e-9:
            raise ValueError("dt must be a multiple of the physics timestep")
        self.dt = c.dt

        self.nstate = mujoco.mj_stateSize(m, FULLPHYSICS)
        if self.nstate != 1 + m.nq + m.nv:
            raise RuntimeError("unexpected physics state layout")
        self.nq, self.nv = m.nq, m.nv
        # x layout
        self.sl_qpos = slice(0, m.nq)
        self.sl_qvel = slice(m.nq, m.nq + m.nv)
        o = m.nq + m.nv
        self.sl_qref = slice(o, o + N_ARM)
        self.sl_palm = slice(o + N_ARM, o + N_ARM + 3)
        self.i_arm_table = o + N_ARM + 3
        self.i_palm_box = o + N_ARM + 4
        self.nx = o + N_ARM + 5
        self.sl_box_pos = slice(9, 12)
        self.sl_box_quat = slice(12, 16)

        self._sens = {}
        for s in range(m.nsensor):
            a, n = int(m.sensor_adr[s]), int(m.sensor_dim[s])
            self._sens[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, s)] = slice(a, a + n)

        rng = m.actuator_ctrlrange[:N_ARM]
        self.q_low = torch.tensor(rng[:, 0], dtype=torch.float32)
        self.q_high = torch.tensor(rng[:, 1], dtype=torch.float32)
        self.u_low = torch.full((N_ARM,), -c.u_max)
        self.u_high = torch.full((N_ARM,), c.u_max)
        self.q_home = torch.tensor(m.key_qpos[m.key("home").id, :N_ARM], dtype=torch.float32)

        self.nthread = c.n_threads or available_cpus()
        self._datas = [mujoco.MjData(m) for _ in range(self.nthread)]
        self._pool = rollout.Rollout(nthread=self.nthread)
        self._d = mujoco.MjData(m)  # scratch data for single-state queries

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # state <-> MuJoCo
    # ------------------------------------------------------------------ #
    def _physics(self, x: np.ndarray) -> np.ndarray:
        """x [N, nx] -> full physics states [N, nstate] (time = 0)."""
        s = np.zeros((len(x), self.nstate))
        s[:, 1:] = x[:, : self.nq + self.nv]
        return s

    def _features(self, sensordata: np.ndarray) -> np.ndarray:
        """palm, arm_table, palm_box from sensordata [N, nsens] -> [N, 5]."""
        S = self._sens
        palm = sensordata[:, S["hand_pos"]] + self.cfg.palm_offset * sensordata[:, S["hand_zaxis"]]
        arm_table = (sensordata[:, S["arm_table"]] > 0).astype(np.float64)
        palm_box = (sensordata[:, S["palm_box"]] > 0).astype(np.float64)
        return np.concatenate([palm, arm_table, palm_box], axis=1)

    def _assemble(self, phys: np.ndarray, qref: np.ndarray, sensordata: np.ndarray) -> np.ndarray:
        return np.concatenate([phys[:, 1:], qref, self._features(sensordata)], axis=1)

    def from_mjdata(self, d: mujoco.MjData) -> Tensor:
        """State x [nx] of an MjData (calls mj_forward for the sensors)."""
        m = self.model
        mujoco.mj_forward(m, d)
        s = np.empty(self.nstate)
        mujoco.mj_getState(m, d, s, FULLPHYSICS)
        x = self._assemble(s[None], d.ctrl[None, :N_ARM], d.sensordata[None])
        return torch.as_tensor(x[0], dtype=torch.float32)

    def to_mjdata(self, x: Tensor, d: Optional[mujoco.MjData] = None) -> mujoco.MjData:
        """Write x [nx] into an MjData (ctrl = q_ref, gripper closed) and run mj_forward."""
        d = d or mujoco.MjData(self.model)
        xn = x.detach().double().numpy().reshape(1, -1)
        mujoco.mj_setState(self.model, d, self._physics(xn)[0], FULLPHYSICS)
        d.ctrl[:N_ARM] = xn[0, self.sl_qref]
        d.ctrl[N_ARM] = self.cfg.gripper_ctrl
        mujoco.mj_forward(self.model, d)
        return d

    # ------------------------------------------------------------------ #
    # dynamics
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def step(self, x: Tensor, u: Tensor) -> Tensor:
        lead = x.shape[:-1]
        xf = x.reshape(-1, self.nx)
        uf = u.expand(*lead, self.nu).reshape(-1, self.nu)
        qref = torch.minimum(torch.maximum(xf[:, self.sl_qref] + self.dt * uf.clamp(-self.cfg.u_max, self.cfg.u_max),
                                           self.q_low), self.q_high)
        qref_np = qref.double().numpy()
        ctrl = np.empty((len(xf), 1, self.model.nu))
        ctrl[:, 0, :N_ARM] = qref_np
        ctrl[:, 0, N_ARM] = self.cfg.gripper_ctrl
        # sensordata[t] is measured *before* step t, so roll out one extra
        # substep to read the sensors of the state reached after n_sub steps.
        state, sens = self._pool.rollout(self.model, self._datas, self._physics(xf.double().numpy()), ctrl,
                                         nstep=self.n_sub + 1)
        xn = self._assemble(state[:, self.n_sub - 1], qref_np, sens[:, self.n_sub])
        return torch.as_tensor(xn, dtype=torch.float32).reshape(*lead, self.nx)

    # ------------------------------------------------------------------ #
    # entities and penalties used by the reward API
    # ------------------------------------------------------------------ #
    def entity_pos(self, x: Tensor, name: str) -> Tensor:
        if name == "palm":
            return x[..., self.sl_palm]
        if name == "block":
            return x[..., self.sl_box_pos]
        raise KeyError(f"unknown entity {name!r}; known: {self.entities}")

    def box_zaxis(self, x: Tensor) -> Tensor:
        q = x[..., self.sl_box_quat]
        q = q / q.norm(dim=-1, keepdim=True)
        w, a, b, c = q.unbind(-1)
        return torch.stack([2 * (a * c + w * b), 2 * (b * c - w * a), 1 - 2 * (a * a + b * b)], -1)

    def box_yaw(self, x: Tensor) -> Tensor:
        q = x[..., self.sl_box_quat]
        w, a, b, c = q.unbind(-1)
        return torch.atan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c))

    def tilt(self, x: Tensor) -> Tensor:
        """1 - cos(angle between the block z axis and the vertical)."""
        return 1.0 - self.box_zaxis(x)[..., 2].clamp(-1.0, 1.0)

    def penalty(self, x: Tensor, name: str) -> Tensor:
        if name == "tilt":  # in units of the success tolerance (1 at tol_tilt_deg), capped at 4:
            # a toppled block is a failure anyway, and an unbounded penalty makes
            # a few states dominate value regression
            return (self.tilt(x) / (1.0 - math.cos(math.radians(self.cfg.tol_tilt_deg)))).clamp(max=4.0)
        if name == "table_contact":
            return x[..., self.i_arm_table]
        if name == "palm_contact":
            return x[..., self.i_palm_box]
        raise KeyError(f"unknown penalty {name!r}")

    # ------------------------------------------------------------------ #
    # reward (task A)
    # ------------------------------------------------------------------ #
    @staticmethod
    def default_reward() -> Reward:
        """Task A reward terms, named after the L2R manipulation API.

        block_to_target  set_l2_distance_reward("block", target)   (LLM)
        palm_to_block    set_l2_distance_reward("palm", "block")   (LLM)
        upright, table_contact, effort                             (fixed regularisers)
        """
        return Reward({
            "block_to_target": PositionTarget("block", 3, norm="smooth_l2"),
            "palm_to_block": Distance("palm", "block", norm="smooth_l2"),
            "upright": Penalty("tilt", norm="smooth_l2"),
            "table_contact": Penalty("table_contact"),
            "effort": ControlEffort(),
        })

    def target_z(self) -> float:
        return self.cfg.table_z + self.cfg.box_half

    def make_psi(self, reward: Reward, target_xy, target_weight=5.0, palm_weight=0.0, upright_weight=5.0,
                 table_weight=5.0, effort_weight=0.01) -> Tensor:
        """psi [P] for one target [2], or psi [n, P] for targets [n, 2] (weights scalar or [n])."""
        t = torch.as_tensor(target_xy, dtype=torch.float32)
        z = torch.full((*t.shape[:-1], 1), self.target_z())
        spec = {"block_to_target": {"weight": target_weight, "target": torch.cat([t, z], -1)},
                "palm_to_block": {"weight": palm_weight},
                "upright": {"weight": upright_weight},
                "table_contact": {"weight": table_weight},
                "effort": {"weight": effort_weight}}
        return reward.pack(spec) if t.ndim == 1 else reward.pack_batch(len(t), spec)

    @staticmethod
    def target_from_psi(reward: Reward, psi: Tensor) -> Tensor:
        return reward.unpack(psi)["block_to_target"][1]["target"]

    # ------------------------------------------------------------------ #
    # value-function input
    # ------------------------------------------------------------------ #
    def value_features(self, x: Tensor, target: Tensor) -> Tensor:
        """Compact, task-relative input for V: [..., 33].

        block - target (3), palm - block (3), block z axis (3), block yaw as
        (cos 4y, sin 4y) (a square block repeats every 90 deg), block velocity (6),
        arm qdot (7), servo lag q_ref - q (7), contacts (2).

        Absolute joint angles and positions are left out on purpose: with them
        the network has room for spurious low-value pockets in arm-configuration
        space, and the short-horizon MPC steers the arm into them instead of
        towards the block.
        """
        box, palm = x[..., self.sl_box_pos], x[..., self.sl_palm]
        yaw4 = 4.0 * self.box_yaw(x)
        qv, q = x[..., self.sl_qvel], x[..., :N_ARM]
        return torch.cat([box - target, palm - box, self.box_zaxis(x),
                          torch.stack([torch.cos(yaw4), torch.sin(yaw4)], -1), qv[..., 9:15], qv[..., :N_ARM],
                          x[..., self.sl_qref] - q, x[..., self.i_arm_table: self.i_palm_box + 1]], -1)

    VALUE_FEATURE_DIM = 33

    # ------------------------------------------------------------------ #
    # hand-written shaping (planner-only extra cost)
    # ------------------------------------------------------------------ #
    def push_point(self, x: Tensor, target_xy: Tensor) -> Tensor:
        """HW4 push point: the point on the block's rear face, seen from the target.

        d = unit(target - block) in xy, r = h / |R(-yaw) d|_inf,
        push point = block - r * (d, 0).
        """
        box = x[..., self.sl_box_pos]
        d = target_xy - box[..., :2]
        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        yaw = self.box_yaw(x)
        c, s = torch.cos(yaw), torch.sin(yaw)
        dl = torch.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], -1)
        r = self.cfg.box_half / dl.abs().amax(-1).clamp_min(1e-6)
        p = box.clone()
        p[..., :2] = box[..., :2] - r[..., None] * d
        return p

    def push_point_shaping(self, x: Tensor, target_xy: Tensor, weight: float) -> Tensor:
        """weight * (|palm - p|_xy^2 + 5 (palm_z - p_z)^2)^(1/2) * dt (HW4 approach term, L2-normed)."""
        e = x[..., self.sl_palm] - self.push_point(x, target_xy)
        d2 = (e[..., :2] ** 2).sum(-1) + 5.0 * e[..., 2] ** 2
        return weight * (torch.sqrt(d2 + 0.05 ** 2) - 0.05) * self.dt

    # ------------------------------------------------------------------ #
    # sampling
    # ------------------------------------------------------------------ #
    def _u(self, shape, lo, hi, gen):
        return lo + (hi - lo) * torch.rand(shape, generator=gen)

    def _block_qpos(self, xy: Tensor, yaw: Tensor) -> Tensor:
        n = len(xy)
        z = torch.full((n, 1), self.target_z())
        quat = torch.stack([torch.cos(yaw / 2), torch.zeros(n), torch.zeros(n), torch.sin(yaw / 2)], -1)
        return torch.cat([xy, z, quat], -1)

    def _from_qpos(self, q_arm: Tensor, block: Tensor) -> Tensor:
        """States at rest: arm joints [n, 7], block qpos [n, 7]; fingers closed, q_ref = q_arm."""
        n = len(q_arm)
        qpos = torch.cat([q_arm, torch.zeros(n, 2), block], -1)
        x = torch.zeros(n, self.nx)
        x[:, self.sl_qpos] = qpos
        x[:, self.sl_qref] = q_arm
        return self.refresh(x)

    @torch.no_grad()
    def refresh(self, x: Tensor) -> Tensor:
        """Recompute the sensor features of states x [n, nx] (mj_forward each)."""
        out = x.clone()
        d = self._d
        for i in range(len(x)):
            out[i] = self.from_mjdata(self.to_mjdata(x[i], d))
            out[i, self.sl_qref] = x[i, self.sl_qref]
        return out

    def _penetration(self, x: Tensor) -> Tensor:
        """Deepest penetration [n] (>= 0) of each state, on this model's collision set."""
        d, out = self._d, torch.zeros(len(x))
        for i in range(len(x)):
            self.to_mjdata(x[i], d)
            if d.ncon:
                out[i] = max(0.0, -float(np.min(d.contact.dist[: d.ncon])))
        return out

    @torch.no_grad()
    def sample_states(self, n: int, generator: Optional[torch.Generator] = None) -> Tensor:
        """States for value iteration: arm near home (joint noise), block anywhere on the table.

        States whose geometry penetrates by more than 5 mm are rejected; the
        rest are settled for one control step with u = 0.
        """
        c = self.cfg
        out, have = [], 0
        std = torch.tensor(c.state_joint_std)
        while have < n:
            k = max(n - have, 16) * 2
            q = (self.q_home + std * torch.randn(k, N_ARM, generator=generator))
            q = torch.minimum(torch.maximum(q, self.q_low), self.q_high)
            xy = torch.stack([self._u(k, *c.state_box_x, generator), self._u(k, *c.state_box_y, generator)], -1)
            yaw = self._u(k, -math.pi, math.pi, generator)
            x = self._from_qpos(q, self._block_qpos(xy, yaw))
            ok = (self._penetration(x) < 0.005) & (x[:, self.sl_palm][:, 2] > c.table_z)
            out.append(x[ok])
            have += int(ok.sum())
        x = torch.cat(out)[:n]
        return self.step(x, torch.zeros(n, self.nu))

    @torch.no_grad()
    def sample_start_states(self, n: int, generator: Optional[torch.Generator] = None,
                            settle_steps: int = 10) -> Tensor:
        """Evaluation starts: arm at home, block in the start region, away from the palm."""
        c = self.cfg
        home_palm = self._from_qpos(self.q_home[None], self._block_qpos(torch.tensor([[0.0, 0.6]]),
                                                                         torch.zeros(1)))[0, self.sl_palm]
        out, have = [], 0
        while have < n:
            xy = torch.stack([self._u(n, *c.start_x, generator), self._u(n, *c.start_y, generator)], -1)
            ok = (xy - home_palm[:2]).norm(dim=-1) >= c.start_min_palm_dist
            out.append(xy[ok])
            have += int(ok.sum())
        xy = torch.cat(out)[:n]
        yaw = torch.zeros(n)
        x = self._from_qpos(self.q_home.expand(n, -1), self._block_qpos(xy, yaw))
        for _ in range(settle_steps):  # let the arm sag under gravity to its resting pose
            x = self.step(x, torch.zeros(n, self.nu))
        return x

    def sample_targets(self, block_xy: Tensor, generator: Optional[torch.Generator] = None,
                       region: Optional[dict] = None, exclude: Optional[dict] = None,
                       strict: bool = True) -> Tensor:
        """One target per block position [n, 2]: goal_dist away, inside ``region`` (default goal box).

        ``region`` / ``exclude`` are boxes ``{"x": [lo, hi], "y": [lo, hi]}``.  Blocks
        for which no target was found get NaN (strict=False) or raise (strict=True).
        """
        c = self.cfg
        rx, ry = (region["x"], region["y"]) if region else (c.goal_x, c.goal_y)
        n = len(block_xy)
        out = torch.full((n, 2), float("nan"))
        todo = torch.arange(n)
        for _ in range(200):
            k = len(todo)
            ang = self._u(k, -math.pi, math.pi, generator)
            r = self._u(k, *c.goal_dist, generator)
            g = block_xy[todo] + r[:, None] * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
            ok = (g[:, 0] >= rx[0]) & (g[:, 0] <= rx[1]) & (g[:, 1] >= ry[0]) & (g[:, 1] <= ry[1])
            if exclude:
                inside = ((g[:, 0] >= exclude["x"][0]) & (g[:, 0] <= exclude["x"][1])
                          & (g[:, 1] >= exclude["y"][0]) & (g[:, 1] <= exclude["y"][1]))
                ok &= ~inside
            out[todo[ok]] = g[ok]
            todo = todo[~ok]
            if not len(todo):
                return out
        if strict:
            raise RuntimeError("could not place targets: region too small for goal_dist")
        return out

    @torch.no_grad()
    def sample_episodes(self, n: int, generator: Optional[torch.Generator] = None,
                        region: Optional[dict] = None, exclude: Optional[dict] = None) -> tuple[Tensor, Tensor]:
        """n evaluation episodes: start states [n, nx] and targets [n, 2] (see sample_targets)."""
        xs, ts, have = [], [], 0
        while have < n:
            x = self.sample_start_states(2 * n, generator, settle_steps=0)
            t = self.sample_targets(x[:, self.sl_box_pos][:, :2], generator, region, exclude, strict=False)
            ok = ~t.isnan().any(-1)
            xs.append(x[ok])
            ts.append(t[ok])
            have += int(ok.sum())
        x0 = torch.cat(xs)[:n]
        for _ in range(10):  # settle
            x0 = self.step(x0, torch.zeros(n, self.nu))
        return x0, torch.cat(ts)[:n]

    @torch.no_grad()
    def place_block(self, x: Tensor, target_xy: Tensor) -> Tensor:
        """Copies of states x [n, nx] with the block resting upright at target_xy [n, 2], at rest.

        Used for the zero-cost anchor states of value iteration (the arm part
        comes from a pool of ``sample_states``; sensor features are not refreshed).
        """
        x = x.clone()
        x[:, self.sl_box_pos.start: self.sl_box_pos.start + 2] = target_xy
        x[:, self.sl_box_pos.start + 2] = self.target_z()
        x[:, self.sl_box_quat] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        x[:, self.sl_qvel] = 0.0
        return x

    # ------------------------------------------------------------------ #
    # success
    # ------------------------------------------------------------------ #
    def errors(self, x: Tensor, target_xy: Tensor) -> tuple[Tensor, Tensor]:
        """Block xy error [m] and tilt [deg]."""
        e = (x[..., self.sl_box_pos][..., :2] - target_xy).norm(dim=-1)
        tilt = torch.rad2deg(torch.arccos(self.box_zaxis(x)[..., 2].clamp(-1.0, 1.0)))
        return e, tilt

    def within_tol(self, x: Tensor, target_xy: Tensor) -> Tensor:
        e, tilt = self.errors(x, target_xy)
        return (e < self.cfg.tol_pos) & (tilt < self.cfg.tol_tilt_deg)

    def off_table(self, x: Tensor) -> Tensor:
        return x[..., self.sl_box_pos][..., 2] < self.cfg.table_z
