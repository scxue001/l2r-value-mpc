"""Task B: a Franka Panda opens a drawer by its handle (MuJoCo).

Built like task C (``panda_drawer_place.py``): batched dynamics through
``mujoco.rollout`` behind ``BatchedEnv``, a planner model and a "real"
model, and named entities for the L2R-style reward API, so the sampling MPC
and fitted value iteration work unchanged.

Scene: ``assets/panda_drawer_open.xml`` = table + Panda + the cabinet and
drawer of ``assets/drawer.xml`` (shared with task C), no block.  Episodes
start with the drawer closed.

Two stages: reach and grasp the handle, then pull.  The reward the LLM writes
("open the drawer") only says where the drawer should end up; nothing in it
says that the hand must first close around the handle.

Control.  As in task C: ``u = [q_ref_dot (7), grip (1)]``; joint-target
velocities in [-u_max, u_max] and a finger-opening rate in [-1, 1]
(+1 opens).  ``u = 0`` holds arm and gripper.  The servo targets ramp
linearly across the physics substeps of a control step.

State ``x`` (float32)::

    [ qpos (10) | qvel (10) | q_ref (7) | g_ref | palm (3) | hand z (3) | hand y (3) | handle (3) | flags (4) ]

* qpos = 7 arm joints, 2 fingers, drawer slide.  Indices are read from the model by joint name.
* g_ref = finger-opening target per finger, in [0, 0.04] m.
* palm = the point between the fingertips, hand_pos + palm_offset * hand_zaxis.
* hand z = approach axis of the hand, hand y = the axis the fingers close along.
* handle = centre of the handle bar (site ``handle``, moves with the drawer).
* contact flags (1 = touching): arm-table, arm-cabinet, left finger-handle, right finger-handle.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import mujoco
import numpy as np
import torch
from mujoco import rollout

from rloc.core.reward_api import ControlEffort, Distance, Penalty, PositionTarget, Reward
from rloc.envs.base import BatchedEnv
from rloc.runtime import available_cpus

Tensor = torch.Tensor
SCENE = Path(__file__).resolve().parents[2] / "assets" / "panda_drawer_open.xml"
FULLPHYSICS = mujoco.mjtState.mjSTATE_FULLPHYSICS
N_ARM = 7
GRIP_MAX = 0.04  # finger opening per finger at "fully open" [m]
GRIP_CTRL_MAX = 255.0  # actuator8 control range is [0, 255] for [0, GRIP_MAX]
FLAGS = ("arm_table", "arm_cabinet", "left_handle", "right_handle")


@dataclass
class PandaDrawerOpenConfig:
    fidelity: str = "plan"  # plan | real
    dt: float = 0.04  # control period [s]
    dt_plan: float = 0.005  # physics timestep of the planner model
    dt_real: float = 0.002  # physics timestep of the "real" model
    u_max: float = 1.0  # joint-target velocity bound [rad/s]
    grip_speed: float = 0.1  # finger-opening rate at |grip| = 1 [m/s]
    grip_kp: float = 1000.0  # finger servo stiffness, as task C (Menagerie: 100)
    palm_offset: float = 0.105  # palm point below the hand frame [m]
    table_z: float = 0.42
    drawer_max: float = 0.22  # range of the drawer slide [m] (assets/drawer.xml)
    # success: drawer at least target_open for t_hold, held by both fingers (require_grasp)
    target_open: float = 0.15  # [m]
    t_hold: float = 0.5
    require_grasp: bool = True  # the hand must hold the handle (``held``); False also counts a drawer pushed open
    hold_dist: float = 0.025  # palm within this of the handle centre counts as holding it [m]
    hold_grip: float = 0.4  # fingers closed to at most this fraction of fully open (the bar is 0.2)
    # episode starts: arm at home (plus joint noise), gripper open, drawer closed
    start_joint_std: float = 0.02  # [rad]
    # sample_states: joint noise around home [rad]
    state_joint_std: tuple[float, ...] = (0.4, 0.35, 0.4, 0.35, 0.3, 0.3, 0.4)
    n_threads: Optional[int] = None  # rollout threads (None: the job's CPU allocation)


class PandaDrawerOpen(BatchedEnv):
    nu = N_ARM + 1
    entities = ("palm", "handle", "gripper", "drawer_opening")

    def __init__(self, cfg: Optional[PandaDrawerOpenConfig] = None, **overrides):
        cfg = cfg or PandaDrawerOpenConfig()
        for k, v in overrides.items():
            setattr(cfg, k, v)
        if cfg.fidelity not in ("plan", "real"):
            raise ValueError(f"unknown fidelity {cfg.fidelity!r}")
        self.cfg = c = cfg
        self.model = m = mujoco.MjModel.from_xml_path(str(SCENE))
        m.opt.timestep = c.dt_plan if c.fidelity == "plan" else c.dt_real
        # gripper servo, as task C: force = kp * (ctrl / 255 * GRIP_MAX - tendon length) - kp / 10 * velocity
        a = m.actuator("actuator8").id
        m.actuator_gainprm[a, 0] = c.grip_kp * GRIP_MAX / GRIP_CTRL_MAX
        m.actuator_biasprm[a, 1] = -c.grip_kp
        m.actuator_biasprm[a, 2] = -c.grip_kp / 10
        if c.fidelity == "plan":  # the base links and the floor never matter here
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
        if [int(m.jnt_qposadr[m.joint(f"joint{i + 1}").id]) for i in range(N_ARM)] != list(range(N_ARM)):
            raise RuntimeError("expected the arm joints first in qpos")
        self.i_fingers = [int(m.jnt_qposadr[m.joint(f"finger_joint{i}").id]) for i in (1, 2)]
        self.i_drawer = int(m.jnt_qposadr[m.joint("drawer_slide").id])
        self.iv_drawer = int(m.jnt_dofadr[m.joint("drawer_slide").id])

        # x layout
        self.sl_qpos = slice(0, m.nq)
        self.sl_qvel = slice(m.nq, m.nq + m.nv)
        o = m.nq + m.nv
        self.sl_qref = slice(o, o + N_ARM)
        self.i_gref = o + N_ARM
        o += N_ARM + 1
        self.sl_palm, self.sl_hand_z, self.sl_hand_y, self.sl_handle = (slice(o + 3 * k, o + 3 * k + 3)
                                                                        for k in range(4))
        f0 = o + 12
        self.i_flag = {name: f0 + k for k, name in enumerate(FLAGS)}
        self.i_arm_table = self.i_flag["arm_table"]
        self.sl_flags = slice(f0, f0 + len(FLAGS))
        self.nx = f0 + len(FLAGS)

        self._sens = {}
        for s in range(m.nsensor):
            a, n = int(m.sensor_adr[s]), int(m.sensor_dim[s])
            self._sens[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, s)] = slice(a, a + n)

        rng = m.actuator_ctrlrange[:N_ARM]
        self.q_low = torch.tensor(rng[:, 0], dtype=torch.float32)
        self.q_high = torch.tensor(rng[:, 1], dtype=torch.float32)
        self.u_low = torch.tensor([-c.u_max] * N_ARM + [-1.0])
        self.u_high = torch.tensor([c.u_max] * N_ARM + [1.0])
        self.q_home = torch.tensor(m.key_qpos[m.key("home").id, :N_ARM], dtype=torch.float32)

        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self._handle0 = torch.tensor(d.site("handle").xpos, dtype=torch.float32)
        self._drawer_axis = torch.tensor(d.xaxis[m.joint("drawer_slide").id], dtype=torch.float32)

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
        s = np.zeros((len(x), self.nstate))
        s[:, 1:] = x[:, : self.nq + self.nv]
        return s

    def _features(self, sensordata: np.ndarray) -> np.ndarray:
        """palm, hand z, hand y, handle, contact flags from sensordata [N, nsens] -> [N, 16]."""
        S = self._sens
        z = sensordata[:, S["hand_zaxis"]]
        palm = sensordata[:, S["hand_pos"]] + self.cfg.palm_offset * z
        flags = [(sensordata[:, S[f]] > 0).astype(np.float64) for f in FLAGS]
        return np.concatenate([palm, z, sensordata[:, S["hand_yaxis"]], sensordata[:, S["handle"]], *flags], axis=1)

    @staticmethod
    def _grip_ctrl(gref: np.ndarray) -> np.ndarray:
        return gref * (GRIP_CTRL_MAX / GRIP_MAX)

    def _assemble(self, phys, qref, gref, sensordata) -> np.ndarray:
        return np.concatenate([phys[:, 1:], qref, gref[:, None], self._features(sensordata)], axis=1)

    def from_mjdata(self, d: mujoco.MjData) -> Tensor:
        """State x [nx] of an MjData (calls mj_forward for the sensors)."""
        m = self.model
        mujoco.mj_forward(m, d)
        s = np.empty(self.nstate)
        mujoco.mj_getState(m, d, s, FULLPHYSICS)
        gref = np.array([d.ctrl[N_ARM] * GRIP_MAX / GRIP_CTRL_MAX])
        x = self._assemble(s[None], d.ctrl[None, :N_ARM], gref, d.sensordata[None])
        return torch.as_tensor(x[0], dtype=torch.float32)

    def to_mjdata(self, x: Tensor, d: Optional[mujoco.MjData] = None) -> mujoco.MjData:
        """Write x [nx] into an MjData (ctrl = q_ref, g_ref) and run mj_forward."""
        d = d or mujoco.MjData(self.model)
        xn = x.detach().double().numpy().reshape(1, -1)
        mujoco.mj_setState(self.model, d, self._physics(xn)[0], FULLPHYSICS)
        d.ctrl[:N_ARM] = xn[0, self.sl_qref]
        d.ctrl[N_ARM] = self._grip_ctrl(xn[0, self.i_gref])
        mujoco.mj_forward(self.model, d)
        return d

    # ------------------------------------------------------------------ #
    # dynamics (as task C)
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def step(self, x: Tensor, u: Tensor) -> Tensor:
        lead = x.shape[:-1]
        xf = x.reshape(-1, self.nx)
        uf = u.expand(*lead, self.nu).reshape(-1, self.nu)
        if len(xf) == 0:
            return x.clone()
        c = self.cfg
        qref = torch.minimum(torch.maximum(xf[:, self.sl_qref] + self.dt * uf[:, :N_ARM].clamp(-c.u_max, c.u_max),
                                           self.q_low), self.q_high)
        gref = (xf[:, self.i_gref] + self.dt * c.grip_speed * uf[:, N_ARM].clamp(-1.0, 1.0)).clamp(0.0, GRIP_MAX)
        qref_np, gref_np = qref.double().numpy(), gref.double().numpy()
        n = self.n_sub
        ramp = np.minimum(np.arange(1, n + 2, dtype=np.float64) / n, 1.0)[None, :, None]
        q0 = xf[:, self.sl_qref].double().numpy()[:, None]
        g0 = xf[:, self.i_gref].double().numpy()[:, None]
        ctrl = np.empty((len(xf), n + 1, self.model.nu))
        ctrl[:, :, :N_ARM] = q0 + ramp * (qref_np[:, None] - q0)
        ctrl[:, :, N_ARM] = self._grip_ctrl(g0 + ramp[..., 0] * (gref_np[:, None] - g0))
        # sensordata[t] is measured before step t: roll out one extra substep for the sensors
        state, sens = self._pool.rollout(self.model, self._datas, self._physics(xf.double().numpy()), ctrl,
                                         nstep=self.n_sub + 1)
        xn = self._assemble(state[:, self.n_sub - 1], qref_np, gref_np, sens[:, self.n_sub])
        return torch.as_tensor(xn, dtype=torch.float32).reshape(*lead, self.nx)

    # ------------------------------------------------------------------ #
    # entities and penalties used by the reward API
    # ------------------------------------------------------------------ #
    def gripper_opening(self, x: Tensor) -> Tensor:
        """Finger opening as a fraction of fully open, [...] in [0, 1]."""
        return x[..., self.i_fingers].mean(-1) / GRIP_MAX

    def drawer_opening(self, x: Tensor) -> Tensor:
        """Drawer opening as a fraction of its travel, [...] in [0, 1]."""
        return x[..., self.i_drawer] / self.cfg.drawer_max

    def opening_m(self, x: Tensor) -> Tensor:
        return x[..., self.i_drawer]

    def entity_pos(self, x: Tensor, name: str) -> Tensor:
        """3-D positions of palm / handle; 1-D fractions of gripper / drawer_opening (as task C)."""
        if name == "palm":
            return x[..., self.sl_palm]
        if name == "handle":
            return x[..., self.sl_handle]
        if name == "gripper":
            return self.gripper_opening(x)[..., None]
        if name == "drawer_opening":
            return self.drawer_opening(x)[..., None]
        raise KeyError(f"unknown entity {name!r}; known: {self.entities}")

    def penalty(self, x: Tensor, name: str) -> Tensor:
        if name == "table_contact":
            return x[..., self.i_flag["arm_table"]]
        if name == "cabinet_contact":
            return x[..., self.i_flag["arm_cabinet"]]
        raise KeyError(f"unknown penalty {name!r}")

    # ------------------------------------------------------------------ #
    # reward (task B)
    # ------------------------------------------------------------------ #
    @staticmethod
    def default_reward() -> Reward:
        """Task B reward terms, named after the L2R manipulation API.

        drawer_opening   set_joint_fraction_reward("drawer", f)        (LLM)
        palm_to_handle   set_l2_distance_reward("palm", "handle")      (LLM)
        gripper          open (1) / close (0) the gripper              (LLM)
        table_contact, cabinet_contact, effort                         (fixed regularisers)
        """
        return Reward({
            "drawer_opening": PositionTarget("drawer_opening", 1),
            "palm_to_handle": Distance("palm", "handle", norm="smooth_l2"),
            "gripper": PositionTarget("gripper", 1),
            "table_contact": Penalty("table_contact"),
            "cabinet_contact": Penalty("cabinet_contact"),
            "effort": ControlEffort(),
        })

    @staticmethod
    def make_psi(reward: Reward, weights: Mapping[str, object], drawer_target=1.0, gripper_target=0.0,
                 n: Optional[int] = None) -> Tensor:
        """psi [P] (or [n, P]) from term weights ``{term: w}``; terms not listed are disabled.

        ``drawer_target`` / ``gripper_target`` are fractions in [0, 1] (scalar or [n]).
        """
        spec = {}
        for name, w in weights.items():
            spec[name] = {"weight": w}
            if name == "drawer_opening":
                spec[name]["target"] = drawer_target
            elif name == "gripper":
                spec[name]["target"] = gripper_target
        return reward.pack(spec) if n is None else reward.pack_batch(n, spec)

    # ------------------------------------------------------------------ #
    # value-function input
    # ------------------------------------------------------------------ #
    def value_features(self, x: Tensor) -> Tensor:
        """Task-relative input for V: [..., 32].

        palm - handle (3), its norm (1), hand z axis (3), hand y axis (3),
        drawer opening (1), drawer velocity (1), gripper opening (1),
        g_ref - opening (1), arm qdot (7), servo lag q_ref - q (7), handle
        contact flags (2), table / cabinet contact flags (2).  Absolute joint
        angles are left out, as in tasks A and C.
        """
        gap = x[..., self.sl_palm] - x[..., self.sl_handle]
        grip = self.gripper_opening(x)[..., None]
        q, qv = x[..., :N_ARM], x[..., self.sl_qvel]
        return torch.cat([gap, gap.norm(dim=-1, keepdim=True), x[..., self.sl_hand_z], x[..., self.sl_hand_y],
                          self.drawer_opening(x)[..., None], qv[..., self.iv_drawer, None], grip,
                          x[..., self.i_gref, None] / GRIP_MAX - grip, qv[..., :N_ARM],
                          x[..., self.sl_qref] - q, x[..., self.sl_flags]], -1)

    VALUE_FEATURE_DIM = 32

    # ------------------------------------------------------------------ #
    # geometry helpers
    # ------------------------------------------------------------------ #
    def handle_at(self, opening: Tensor) -> Tensor:
        """World position [..., 3] of the handle for drawer openings [...] [m]."""
        return self._handle0 + opening[..., None] * self._drawer_axis

    @torch.no_grad()
    def ik(self, palm_target, q0: Optional[Tensor] = None, iters: int = 200, damping: float = 1e-3,
           z_axis=(0.0, 0.0, -1.0), y_axis=None) -> Tensor:
        """Arm joints [7] that put the palm at ``palm_target`` [3] with the hand z axis along ``z_axis``.

        Damped least squares, as ``PandaDrawerPlace.ik``; with ``y_axis`` the
        fingers' closing axis is turned to it as well.  For the scripted
        controller and tests; not used by the MPC.
        """
        m, d = self.model, self._d
        target = np.asarray(palm_target, dtype=np.float64)
        zdes = np.asarray(z_axis, dtype=np.float64)
        ydes = None if y_axis is None else np.asarray(y_axis, dtype=np.float64)
        q = (self.q_home if q0 is None else q0).double().numpy().copy()
        lo, hi = self.q_low.double().numpy(), self.q_high.double().numpy()
        hand = m.body("hand").id
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:N_ARM] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.xmat[hand].reshape(3, 3)
            palm = d.xpos[hand] + self.cfg.palm_offset * R[:, 2]
            rot = np.cross(R[:, 2], zdes)
            if ydes is not None:
                rot = rot + np.cross(R[:, 1], ydes)
            e = np.concatenate([target - palm, rot])
            if np.linalg.norm(e) < 1e-5:
                break
            mujoco.mj_jac(m, d, jacp, jacr, palm, hand)
            J = np.vstack([jacp, jacr])[:, :N_ARM]
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            q = np.clip(q + dq, lo, hi)
        return torch.tensor(q, dtype=torch.float32)

    # ------------------------------------------------------------------ #
    # sampling
    # ------------------------------------------------------------------ #
    def _u(self, shape, lo, hi, gen):
        return lo + (hi - lo) * torch.rand(shape, generator=gen)

    def from_qpos(self, q_arm: Tensor, grip: Tensor, drawer: Tensor) -> Tensor:
        """States at rest [n, nx]: arm joints [n, 7], finger opening [n] (= g_ref) [m], drawer opening [n] [m]."""
        n = len(q_arm)
        x = torch.zeros(n, self.nx)
        x[:, :N_ARM] = q_arm
        x[:, self.i_fingers] = grip[:, None]
        x[:, self.i_drawer] = drawer
        x[:, self.sl_qref] = q_arm
        x[:, self.i_gref] = grip
        return self.refresh(x)

    @torch.no_grad()
    def refresh(self, x: Tensor) -> Tensor:
        """Recompute the sensor features of states x [n, nx] (mj_forward each)."""
        out = x.clone()
        d = self._d
        for i in range(len(x)):
            out[i] = self.from_mjdata(self.to_mjdata(x[i], d))
            out[i, self.sl_qref] = x[i, self.sl_qref]
            out[i, self.i_gref] = x[i, self.i_gref]
        return out

    def _penetration(self, x: Tensor) -> Tensor:
        d, out = self._d, torch.zeros(len(x))
        for i in range(len(x)):
            self.to_mjdata(x[i], d)
            if d.ncon:
                out[i] = max(0.0, -float(np.min(d.contact.dist[: d.ncon])))
        return out

    @torch.no_grad()
    def sample_states(self, n: int, generator: Optional[torch.Generator] = None) -> Tensor:
        """States for value iteration: arm near home, any gripper and drawer opening.

        Handle-grasping states are not sampled here; they come from
        demonstrations (as in tasks A and C).  States that penetrate by more
        than 5 mm are rejected; the rest are settled for one control step with u = 0.
        """
        c = self.cfg
        out, have = [], 0
        std = torch.tensor(c.state_joint_std)
        while have < n:
            k = max(n - have, 16) * 2
            q = torch.minimum(torch.maximum(self.q_home + std * torch.randn(k, N_ARM, generator=generator),
                                            self.q_low), self.q_high)
            x = self.from_qpos(q, self._u(k, 0.0, GRIP_MAX, generator), self._u(k, 0.0, c.drawer_max, generator))
            ok = (self._penetration(x) < 0.005) & (x[:, self.sl_palm][:, 2] > c.table_z)
            out.append(x[ok])
            have += int(ok.sum())
        x = torch.cat(out)[:n]
        return self.step(x, torch.zeros(n, self.nu))

    @torch.no_grad()
    def sample_start_states(self, n: int, generator: Optional[torch.Generator] = None,
                            settle_steps: int = 10) -> Tensor:
        """Episode starts: arm at home plus ``start_joint_std`` noise, gripper open, drawer closed."""
        c = self.cfg
        q = self.q_home + c.start_joint_std * torch.randn(n, N_ARM, generator=generator)
        q = torch.minimum(torch.maximum(q, self.q_low), self.q_high)
        x = self.from_qpos(q, torch.full((n,), GRIP_MAX), torch.zeros(n))
        for _ in range(settle_steps):  # let the arm sag under gravity to its resting pose
            x = self.step(x, torch.zeros(n, self.nu))
        return x

    @torch.no_grad()
    def open_drawer(self, x: Tensor, opening: Tensor) -> Tensor:
        """Copies of states x [n, nx] with the drawer at ``opening`` [n] [m] and at rest.

        For the zero-cost anchor states of value iteration (sensor features are
        not refreshed except the handle position).
        """
        x = x.clone()
        x[:, self.i_drawer] = opening
        x[:, self.sl_qvel] = 0.0
        x[:, self.sl_handle] = self.handle_at(opening)
        return x

    # ------------------------------------------------------------------ #
    # success
    # ------------------------------------------------------------------ #
    def grasped(self, x: Tensor) -> Tensor:
        """Both fingers touch the handle bar."""
        return (x[..., self.i_flag["left_handle"]] > 0) & (x[..., self.i_flag["right_handle"]] > 0)

    def touching(self, x: Tensor) -> Tensor:
        """At least one finger touches the handle bar."""
        return (x[..., self.i_flag["left_handle"]] > 0) | (x[..., self.i_flag["right_handle"]] > 0)

    def held(self, x: Tensor) -> Tensor:
        """The hand is closed around the handle bar.

        At least one finger touches the bar, the palm is within ``hold_dist`` of
        its centre and the fingers are closed to at most ``hold_grip`` of their
        opening.  While the drawer slides, the bar rests against the finger
        that pulls it and the other one often loses contact, so requiring both
        contact flags (``grasped``) would miss most of a real pull.
        """
        c = self.cfg
        return self.touching(x) & (self.palm_handle_dist(x) < c.hold_dist) & (self.gripper_opening(x) < c.hold_grip)

    def opened(self, x: Tensor) -> Tensor:
        """Success condition at one instant (an episode needs it for t_hold in a row)."""
        ok = self.opening_m(x) >= self.cfg.target_open
        if self.cfg.require_grasp:
            ok &= self.held(x)
        return ok

    def palm_handle_dist(self, x: Tensor) -> Tensor:
        return (x[..., self.sl_palm] - x[..., self.sl_handle]).norm(dim=-1)


def opening_fraction(cfg: PandaDrawerOpenConfig) -> float:
    """The success opening as the fraction the reward's drawer_opening target uses."""
    return cfg.target_open / cfg.drawer_max

