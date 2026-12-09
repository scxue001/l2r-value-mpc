"""Task C: a Franka Panda picks up a block and puts it in a drawer (MuJoCo).

The task-C environment.  It follows task A (``panda_push.py``):
batched dynamics through ``mujoco.rollout`` behind ``BatchedEnv``, a planner
model and a "real" model, and named entities for the L2R-style reward API, so
the sampling MPC and fitted value iteration work unchanged.

Scene: ``assets/panda_drawer_place.xml`` = table + Panda + a 5 cm block +
the cabinet and drawer of ``assets/drawer.xml`` (shared with task B).  By
default the drawer starts open (``drawer_open_init``), so the task is
"grasp, carry, release".  Starting with the drawer closed
(``drawer_open_init = 0``) chains task B in front of it.

Control.  ``u = [q_ref_dot (7), grip (1)]``.  As in task A, the first 7 are
joint-target velocities in [-u_max, u_max] that integrate the position-servo
targets q_ref.  ``grip`` in [-1, 1] integrates the finger-opening target
g_ref at ``grip_speed`` m/s (+1 opens, -1 closes).  ``u = 0`` holds both
arm and gripper.  Unlike task A, the servo targets ramp linearly across the
physics substeps of a control step instead of jumping at its start (see ``step``).

State ``x`` (float32)::

    [ qpos (17) | qvel (16) | q_ref (7) | g_ref | palm (3) | slot (3) | handle (3) | contact flags (5) ]

* qpos = 7 arm joints, 2 fingers, drawer slide, block free joint (pos 3, quat wxyz 4).
  The indices are read from the model by joint name.
* g_ref = finger-opening target per finger, in [0, 0.04] m.
* palm = the point between the fingertips (L2R's "palm"), hand_pos + palm_offset * hand_zaxis.
* slot = where the block should rest inside the drawer (site ``drawer_slot``, moves with the drawer).
* handle = centre of the drawer handle (site ``handle``).
* contact flags (1 = touching): arm-table, arm-cabinet, left finger-block,
  right finger-block, hand body-block.
"""

from __future__ import annotations

import math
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
SCENE = Path(__file__).resolve().parents[2] / "assets" / "panda_drawer_place.xml"
FULLPHYSICS = mujoco.mjtState.mjSTATE_FULLPHYSICS
N_ARM = 7
GRIP_MAX = 0.04  # finger opening per finger at "fully open" [m]
GRIP_CTRL_MAX = 255.0  # actuator8 control range is [0, 255] for [0, GRIP_MAX]
FLAGS = ("arm_table", "arm_cabinet", "left_box", "right_box", "hand_box")


@dataclass
class PandaDrawerPlaceConfig:
    fidelity: str = "plan"  # plan | real
    dt: float = 0.04  # control period [s]
    dt_plan: float = 0.005  # physics timestep of the planner model
    dt_real: float = 0.002  # physics timestep of the "real" model
    u_max: float = 1.0  # joint-target velocity bound [rad/s]
    grip_speed: float = 0.1  # finger-opening rate at |grip| = 1 [m/s]: open <-> closed in 0.4 s
    # Stiffness of the finger position servo [N/m of tendon length].  The Menagerie
    # value (100) squeezes a 5 cm block with only 2.5 N; 1000 gives 25 N, closer to a
    # real Panda hand.  Set on the loaded model, panda.xml stays unmodified.
    grip_kp: float = 1000.0
    palm_offset: float = 0.105  # palm point below the hand frame [m]
    table_z: float = 0.42
    box_half: float = 0.025
    drawer_max: float = 0.22  # range of the drawer slide [m] (assets/drawer.xml)
    drawer_open_init: float = 0.22  # drawer opening at the start of an episode (0 = closed: task B first)
    # block start region on the table (x, y boxes) [m], right of the cabinet
    start_x: tuple[float, float] = (0.40, 0.60)
    start_y: tuple[float, float] = (-0.30, -0.08)
    start_yaw: tuple[float, float] = (0.0, 0.0)  # [rad]
    # drawer interior relative to the drawer_slot site [m] (must match assets/drawer.xml);
    # a block resting on the drawer floor has its centre at z = 0 in this frame
    interior_x: tuple[float, float] = (-0.10, 0.19)
    interior_y: tuple[float, float] = (-0.145, 0.145)
    # success: block resting inside the drawer, upright, released, for t_hold
    tol_rest_z: float = 0.01  # block centre within this of the drawer-floor resting height [m]
    tol_tilt_deg: float = 10.0
    hand_tol_deg: float = 30.0  # hand tilt at which the "hand_tilt" penalty reaches 1
    t_hold: float = 0.5
    require_closed: bool = False  # also require the drawer to be closed again
    tol_closed: float = 0.01  # drawer opening counted as closed [m]
    # sample_states: joint noise around home [rad]; block on the table in this box, or in the drawer
    state_joint_std: tuple[float, ...] = (0.4, 0.35, 0.4, 0.35, 0.3, 0.3, 0.4)
    state_box_x: tuple[float, float] = (0.35, 0.85)
    state_box_y: tuple[float, float] = (-0.40, 0.02)
    state_in_drawer_prob: float = 0.3
    n_threads: Optional[int] = None  # rollout threads (None: the job's CPU allocation)


class PandaDrawerPlace(BatchedEnv):
    nu = N_ARM + 1
    entities = ("palm", "block", "drawer_slot", "handle", "gripper", "drawer_opening")

    def __init__(self, cfg: Optional[PandaDrawerPlaceConfig] = None, **overrides):
        cfg = cfg or PandaDrawerPlaceConfig()
        for k, v in overrides.items():
            setattr(cfg, k, v)
        if cfg.fidelity not in ("plan", "real"):
            raise ValueError(f"unknown fidelity {cfg.fidelity!r}")
        self.cfg = c = cfg
        self.model = m = mujoco.MjModel.from_xml_path(str(SCENE))
        m.opt.timestep = c.dt_plan if c.fidelity == "plan" else c.dt_real
        # gripper servo: force = kp * (ctrl / 255 * GRIP_MAX - tendon length) - kp / 10 * tendon velocity
        a = m.actuator("actuator8").id
        m.actuator_gainprm[a, 0] = c.grip_kp * GRIP_MAX / GRIP_CTRL_MAX
        m.actuator_biasprm[a, 1] = -c.grip_kp
        m.actuator_biasprm[a, 2] = -c.grip_kp / 10
        if c.fidelity == "plan":  # as in task A: the base links and the floor never matter here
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

        # qpos / qvel indices by joint name
        def qadr(name):
            return int(m.jnt_qposadr[m.joint(name).id])

        def vadr(name):
            return int(m.jnt_dofadr[m.joint(name).id])

        if [qadr(f"joint{i + 1}") for i in range(N_ARM)] != list(range(N_ARM)):
            raise RuntimeError("expected the arm joints first in qpos")
        self.i_fingers = [qadr("finger_joint1"), qadr("finger_joint2")]
        self.i_drawer = qadr("drawer_slide")
        b = qadr("box_joint")
        self.sl_box_pos, self.sl_box_quat = slice(b, b + 3), slice(b + 3, b + 7)
        self.iv_drawer = vadr("drawer_slide")
        bv = vadr("box_joint")
        self.slv_box = slice(bv, bv + 6)

        # x layout
        self.sl_qpos = slice(0, m.nq)
        self.sl_qvel = slice(m.nq, m.nq + m.nv)
        o = m.nq + m.nv
        self.sl_qref = slice(o, o + N_ARM)
        self.i_gref = o + N_ARM
        self.sl_palm = slice(o + N_ARM + 1, o + N_ARM + 4)
        self.sl_slot = slice(o + N_ARM + 4, o + N_ARM + 7)
        self.sl_handle = slice(o + N_ARM + 7, o + N_ARM + 10)
        f0 = o + N_ARM + 10
        self.i_flag = {name: f0 + k for k, name in enumerate(FLAGS)}
        self.i_arm_table = self.i_flag["arm_table"]  # same attribute name as task A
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

        # drawer_slot moves along the slide axis: slot(q) = slot0 + q * axis (world frame)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self._slot0 = torch.tensor(d.site("drawer_slot").xpos, dtype=torch.float32)
        self._drawer_axis = torch.tensor(d.xaxis[m.joint("drawer_slide").id], dtype=torch.float32)

        # Fixed body rotations along the chain world -> link0 -> ... -> link7 -> hand, for the
        # torch forward kinematics of the hand orientation (hand_rot).  Every arm joint is a
        # hinge about its body's z axis at the body origin (checked here).
        chain, b = [], m.body("hand").id
        while b != 0:
            chain.append(b)
            b = int(m.body_parentid[b])
        chain.reverse()
        joint_of = {int(m.jnt_bodyid[m.joint(f"joint{i + 1}").id]): i for i in range(N_ARM)}
        fixed, joints = [], []
        for b in chain:
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, m.body_quat[b])
            fixed.append(R.reshape(3, 3))
            joints.append(joint_of.get(b))
        for i in range(N_ARM):
            j = m.joint(f"joint{i + 1}").id
            if not (np.allclose(m.jnt_axis[j], [0, 0, 1]) and np.allclose(m.jnt_pos[j], 0)):
                raise RuntimeError("hand_rot expects every arm joint to be a hinge about z at its body origin")
        self._fk_fixed = torch.tensor(np.stack(fixed), dtype=torch.float32)
        self._fk_joint = joints  # arm joint index of each chain body (None: no joint)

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
        """palm, slot, handle, contact flags from sensordata [N, nsens] -> [N, 14]."""
        S = self._sens
        palm = sensordata[:, S["hand_pos"]] + self.cfg.palm_offset * sensordata[:, S["hand_zaxis"]]
        flags = [(sensordata[:, S[f]] > 0).astype(np.float64) for f in FLAGS]
        return np.concatenate([palm, sensordata[:, S["drawer_slot"]], sensordata[:, S["handle"]], *flags], axis=1)

    @staticmethod
    def _grip_ctrl(gref: np.ndarray) -> np.ndarray:
        return gref * (GRIP_CTRL_MAX / GRIP_MAX)

    def _assemble(self, phys: np.ndarray, qref: np.ndarray, gref: np.ndarray, sensordata: np.ndarray) -> np.ndarray:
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
    # dynamics
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def step(self, x: Tensor, u: Tensor) -> Tensor:
        lead = x.shape[:-1]
        xf = x.reshape(-1, self.nx)
        uf = u.expand(*lead, self.nu).reshape(-1, self.nu)
        c = self.cfg
        qref = torch.minimum(torch.maximum(xf[:, self.sl_qref] + self.dt * uf[:, :N_ARM].clamp(-c.u_max, c.u_max),
                                           self.q_low), self.q_high)
        gref = (xf[:, self.i_gref] + self.dt * c.grip_speed * uf[:, N_ARM].clamp(-1.0, 1.0)).clamp(0.0, GRIP_MAX)
        qref_np, gref_np = qref.double().numpy(), gref.double().numpy()
        # The servo targets move linearly from the old to the new value over the
        # substeps (as a real joint controller interpolates its setpoints).  A
        # jump once per control step would jolt the arm 25 times a second, and
        # each jolt lets a held block slip a little on the 5 ms planner model.
        n = self.n_sub
        ramp = np.minimum(np.arange(1, n + 2, dtype=np.float64) / n, 1.0)[None, :, None]  # [1, n+1, 1]
        q0 = xf[:, self.sl_qref].double().numpy()[:, None]
        g0 = xf[:, self.i_gref].double().numpy()[:, None]
        ctrl = np.empty((len(xf), n + 1, self.model.nu))
        ctrl[:, :, :N_ARM] = q0 + ramp * (qref_np[:, None] - q0)
        ctrl[:, :, N_ARM] = self._grip_ctrl(g0 + ramp[..., 0] * (gref_np[:, None] - g0))
        # sensordata[t] is measured *before* step t, so roll out one extra
        # substep to read the sensors of the state reached after n_sub steps.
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

    def entity_pos(self, x: Tensor, name: str) -> Tensor:
        """3-D positions of palm / block / drawer_slot / handle; 1-D fractions of gripper / drawer_opening.

        The 1-D entities let ``PositionTarget`` express L2R's gripper command and
        ``set_joint_fraction_reward("drawer", f)`` without new term types.
        """
        if name == "palm":
            return x[..., self.sl_palm]
        if name == "block":
            return x[..., self.sl_box_pos]
        if name == "drawer_slot":
            return x[..., self.sl_slot]
        if name == "handle":
            return x[..., self.sl_handle]
        if name == "gripper":
            return self.gripper_opening(x)[..., None]
        if name == "drawer_opening":
            return self.drawer_opening(x)[..., None]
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
        if name == "tilt":  # as in task A: 1 at tol_tilt_deg, capped at 4
            return (self.tilt(x) / (1.0 - math.cos(math.radians(self.cfg.tol_tilt_deg)))).clamp(max=4.0)
        if name == "table_contact":
            return x[..., self.i_flag["arm_table"]]
        if name == "cabinet_contact":
            return x[..., self.i_flag["arm_cabinet"]]
        if name == "hand_tilt":  # hand z axis away from straight down: 1 at hand_tol_deg, capped at 4
            cos = (-self.hand_rot(x)[..., 2, 2]).clamp(-1.0, 1.0)
            return ((1.0 - cos) / (1.0 - math.cos(math.radians(self.cfg.hand_tol_deg)))).clamp(max=4.0)
        raise KeyError(f"unknown penalty {name!r}")

    # ------------------------------------------------------------------ #
    # reward (task C)
    # ------------------------------------------------------------------ #
    @staticmethod
    def default_reward() -> Reward:
        """Task C reward terms, named after the L2R manipulation API.

        block_to_slot    set_l2_distance_reward("block", "drawer")          (LLM)
        palm_to_block    set_l2_distance_reward("palm", "block")            (LLM)
        gripper          open (1) / close (0) the gripper                   (LLM)
        drawer_opening   set_joint_fraction_reward("drawer", f)            (LLM; 0 when the drawer starts open)
        upright, table_contact, cabinet_contact, effort                    (fixed regularisers)
        """
        return Reward({
            "block_to_slot": Distance("block", "drawer_slot", norm="smooth_l2"),
            "palm_to_block": Distance("palm", "block", norm="smooth_l2"),
            "gripper": PositionTarget("gripper", 1),
            "drawer_opening": PositionTarget("drawer_opening", 1),
            "upright": Penalty("tilt", norm="smooth_l2"),
            "table_contact": Penalty("table_contact"),
            "cabinet_contact": Penalty("cabinet_contact"),
            "effort": ControlEffort(),
        })

    @staticmethod
    def make_psi(reward: Reward, weights: Mapping[str, object], gripper_target=1.0, drawer_target=1.0,
                 n: Optional[int] = None) -> Tensor:
        """psi [P] (or [n, P]) from term weights ``{term: w}``; terms not listed are disabled.

        ``gripper_target`` / ``drawer_target`` are fractions in [0, 1] (scalar or [n]).
        Weights may be scalars or [n] when n is given.
        """
        spec = {}
        for name, w in weights.items():
            spec[name] = {"weight": w}
            if name == "gripper":
                spec[name]["target"] = gripper_target
            elif name == "drawer_opening":
                spec[name]["target"] = drawer_target
        return reward.pack(spec) if n is None else reward.pack_batch(n, spec)

    # ------------------------------------------------------------------ #
    # hand orientation (torch forward kinematics, batched)
    # ------------------------------------------------------------------ #
    def hand_rot(self, x: Tensor) -> Tensor:
        """Rotation matrix [..., 3, 3] of the hand body in the world (columns = hand x, y, z axes).

        Rotation-only forward kinematics of the arm joints in x; matches MuJoCo's ``xmat``
        of the ``hand`` body.  Differentiable and batched, unlike ``hand_yaw``.
        """
        q = x[..., :N_ARM]
        R = None
        for k, j in enumerate(self._fk_joint):
            Rk = self._fk_fixed[k].to(q.dtype)
            if j is not None:
                c, s = torch.cos(q[..., j]), torch.sin(q[..., j])
                z, o = torch.zeros_like(c), torch.ones_like(c)
                Rz = torch.stack([c, -s, z, s, c, z, z, z, o], -1).reshape(*q.shape[:-1], 3, 3)
                Rk = Rk @ Rz
            R = Rk.expand(*q.shape[:-1], 3, 3) if R is None else R @ Rk
        return R

    # ------------------------------------------------------------------ #
    # value-function input
    # ------------------------------------------------------------------ #
    VALUE_FEATURE_VERSIONS = {"place_v1": 42, "place_v2": 49}
    VALUE_FEATURE_DIM = VALUE_FEATURE_VERSIONS["place_v1"]

    def value_features(self, x: Tensor, version: str = "place_v1") -> Tensor:
        """Task-relative input for V.

        ``place_v1`` [..., 42]: block - slot (3), palm - block (3), block z axis (3),
        block yaw as (cos 4y, sin 4y) (2), gripper opening (1), g_ref - opening (1),
        drawer opening (1), palm - handle (3), block velocity (6), arm qdot (7),
        servo lag q_ref - q (7), contact flags (5).  Absolute joint angles are
        left out for the reason given in ``PandaPush.value_features``.

        ``place_v2`` [..., 49]: v1 plus the hand orientation, which v1 cannot see at all
        (turning the hand 45 degrees about the vertical changes v1 by ~3e-5):

        * hand z axis (3): hand tilt.  Every r35 "V + goal only" failure tilted the hand
          beyond 45 degrees (up to palm up) before grasping; no success went past 38.
        * hand yaw relative to the block, (cos 4d, sin 4d) (2): fingers lined up with the
          block's faces (fingers symmetric under a half turn, block under a quarter turn).
        * hand yaw in the world, (cos 2h, sin 2h) (2): which way the 20 cm wide hand lies.
          Lowering a block that is not deep enough in the drawer with the hand across the
          drawer front leaves the hand resting on the front panel (r35 "V + L2R" failures).
        """
        if version not in self.VALUE_FEATURE_VERSIONS:
            raise ValueError(f"unknown value feature version {version!r}; known: {list(self.VALUE_FEATURE_VERSIONS)}")
        box, palm = x[..., self.sl_box_pos], x[..., self.sl_palm]
        box_yaw = self.box_yaw(x)
        yaw4 = 4.0 * box_yaw
        grip = self.gripper_opening(x)[..., None]
        qv, q = x[..., self.sl_qvel], x[..., :N_ARM]
        parts = [box - x[..., self.sl_slot], palm - box, self.box_zaxis(x),
                 torch.stack([torch.cos(yaw4), torch.sin(yaw4)], -1),
                 grip, x[..., self.i_gref, None] / GRIP_MAX - grip, self.drawer_opening(x)[..., None],
                 palm - x[..., self.sl_handle], qv[..., self.slv_box], qv[..., :N_ARM],
                 x[..., self.sl_qref] - q, x[..., self.sl_flags]]
        if version == "place_v2":
            R = self.hand_rot(x)
            hand_yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
            rel4, abs2 = 4.0 * (hand_yaw - box_yaw), 2.0 * hand_yaw
            parts += [R[..., :, 2], torch.stack([torch.cos(rel4), torch.sin(rel4)], -1),
                      torch.stack([torch.cos(abs2), torch.sin(abs2)], -1)]
        return torch.cat(parts, -1)

    # ------------------------------------------------------------------ #
    # geometry helpers
    # ------------------------------------------------------------------ #
    def slot_at(self, opening: Tensor) -> Tensor:
        """World position [..., 3] of drawer_slot for drawer openings [...] [m]."""
        return self._slot0 + opening[..., None] * self._drawer_axis

    @torch.no_grad()
    def ik(self, palm_target, q0: Optional[Tensor] = None, iters: int = 200, damping: float = 1e-3,
           yaw: Optional[float] = None) -> Tensor:
        """Arm joints [7] that put the palm at ``palm_target`` [3] with the hand pointing straight down.

        Damped least squares on the palm position and the hand z axis.  Without
        ``yaw`` the hand yaw is left free and stays near q0 (default home); with
        ``yaw`` [rad] the hand x axis is turned to that yaw.  For the scripted
        controller and tests; not used by the MPC.
        """
        m, d = self.model, self._d
        target = np.asarray(palm_target, dtype=np.float64)
        q = (self.q_home if q0 is None else q0).double().numpy().copy()
        lo, hi = self.q_low.double().numpy(), self.q_high.double().numpy()
        hand = m.body("hand").id
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        down = np.array([0.0, 0.0, -1.0])
        xdes = None if yaw is None else np.array([math.cos(yaw), math.sin(yaw), 0.0])
        for _ in range(iters):
            d.qpos[:N_ARM] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            R = d.xmat[hand].reshape(3, 3)
            z = R[:, 2]
            palm = d.xpos[hand] + self.cfg.palm_offset * z
            rot = np.cross(z, down)
            if xdes is not None:
                rot = rot + np.cross(R[:, 0], xdes)
            e = np.concatenate([target - palm, rot])
            if np.linalg.norm(e) < 1e-5:
                break
            mujoco.mj_jac(m, d, jacp, jacr, palm, hand)
            J = np.vstack([jacp, jacr])[:, :N_ARM]
            dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), e)
            q = np.clip(q + dq, lo, hi)
        return torch.tensor(q, dtype=torch.float32)

    def hand_yaw(self, x: Tensor) -> Tensor:
        """Yaw [...] of the hand x axis in the world xy plane (block yaw that lines up with the fingers)."""
        out = torch.zeros(x.shape[:-1])
        xf, of = x.reshape(-1, self.nx), out.reshape(-1)
        hand = self.model.body("hand").id
        for i in range(len(xf)):
            R = self.to_mjdata(xf[i], self._d).xmat[hand].reshape(3, 3)
            of[i] = math.atan2(R[1, 0], R[0, 0])
        return out

    # ------------------------------------------------------------------ #
    # sampling
    # ------------------------------------------------------------------ #
    def _u(self, shape, lo, hi, gen):
        return lo + (hi - lo) * torch.rand(shape, generator=gen)

    @staticmethod
    def _yaw_quat(yaw: Tensor) -> Tensor:
        z = torch.zeros_like(yaw)
        return torch.stack([torch.cos(yaw / 2), z, z, torch.sin(yaw / 2)], -1)

    def _block_qpos(self, pos: Tensor, yaw: Tensor) -> Tensor:
        return torch.cat([pos, self._yaw_quat(yaw)], -1)

    def from_qpos(self, q_arm: Tensor, grip: Tensor, drawer: Tensor, block: Tensor) -> Tensor:
        """States at rest [n, nx]: arm joints [n, 7], finger opening [n] (= g_ref) [m],
        drawer opening [n] [m], block qpos [n, 7]; q_ref = q_arm.  Sensor features are recomputed."""
        n = len(q_arm)
        x = torch.zeros(n, self.nx)
        x[:, :N_ARM] = q_arm
        x[:, self.i_fingers] = grip[:, None]
        x[:, self.i_drawer] = drawer
        x[:, self.sl_box_pos.start: self.sl_box_quat.stop] = block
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
        """Deepest penetration [n] (>= 0) of each state, on this model's collision set."""
        d, out = self._d, torch.zeros(len(x))
        for i in range(len(x)):
            self.to_mjdata(x[i], d)
            if d.ncon:
                out[i] = max(0.0, -float(np.min(d.contact.dist[: d.ncon])))
        return out

    def _block_in_drawer(self, opening: Tensor, generator) -> Tensor:
        """Block positions [n, 3] resting at random places on the drawer floor."""
        c, n, h = self.cfg, len(opening), self.cfg.box_half
        rel = torch.stack([self._u(n, c.interior_x[0] + h, c.interior_x[1] - h, generator),
                           self._u(n, c.interior_y[0] + h, c.interior_y[1] - h, generator),
                           torch.zeros(n)], -1)
        return self.slot_at(opening) + rel

    @torch.no_grad()
    def sample_states(self, n: int, generator: Optional[torch.Generator] = None) -> Tensor:
        """States for value iteration: arm near home, any gripper and drawer opening, block on the
        table or (with probability ``state_in_drawer_prob``) on the drawer floor.

        Block-in-hand states are not sampled here; they will come from
        demonstrations (as in task A).  States whose geometry penetrates by more
        than 5 mm are rejected; the rest are settled for one control step with u = 0.
        """
        c = self.cfg
        out, have = [], 0
        std = torch.tensor(c.state_joint_std)
        while have < n:
            k = max(n - have, 16) * 2
            q = torch.minimum(torch.maximum(self.q_home + std * torch.randn(k, N_ARM, generator=generator),
                                            self.q_low), self.q_high)
            grip = self._u(k, 0.0, GRIP_MAX, generator)
            drawer = self._u(k, 0.0, c.drawer_max, generator)
            on_table = torch.stack([self._u(k, *c.state_box_x, generator), self._u(k, *c.state_box_y, generator),
                                    torch.full((k,), c.table_z + c.box_half)], -1)
            in_drawer = torch.rand(k, generator=generator) < c.state_in_drawer_prob
            pos = torch.where(in_drawer[:, None], self._block_in_drawer(drawer, generator), on_table)
            yaw = self._u(k, -math.pi, math.pi, generator)
            x = self.from_qpos(q, grip, drawer, self._block_qpos(pos, yaw))
            ok = (self._penetration(x) < 0.005) & (x[:, self.sl_palm][:, 2] > c.table_z)
            out.append(x[ok])
            have += int(ok.sum())
        x = torch.cat(out)[:n]
        return self.step(x, torch.zeros(n, self.nu))

    @torch.no_grad()
    def sample_start_states(self, n: int, generator: Optional[torch.Generator] = None,
                            settle_steps: int = 10) -> Tensor:
        """Episode starts: arm at home, gripper open, drawer at drawer_open_init, block in the start region."""
        c = self.cfg
        pos = torch.stack([self._u(n, *c.start_x, generator), self._u(n, *c.start_y, generator),
                           torch.full((n,), c.table_z + c.box_half)], -1)
        yaw = self._u(n, *c.start_yaw, generator)
        x = self.from_qpos(self.q_home.expand(n, -1), torch.full((n,), GRIP_MAX),
                           torch.full((n,), c.drawer_open_init), self._block_qpos(pos, yaw))
        for _ in range(settle_steps):  # let the arm sag under gravity to its resting pose
            x = self.step(x, torch.zeros(n, self.nu))
        return x

    @torch.no_grad()
    def place_in_drawer(self, x: Tensor) -> Tensor:
        """Copies of states x [n, nx] with the block resting upright at drawer_slot, everything at rest.

        For the zero-cost anchor states of value iteration (as ``PandaPush.place_block``;
        sensor features are not refreshed).
        """
        x = x.clone()
        x[:, self.sl_box_pos] = self.slot_at(x[:, self.i_drawer])
        x[:, self.sl_box_quat] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        x[:, self.sl_qvel] = 0.0
        return x

    # ------------------------------------------------------------------ #
    # success
    # ------------------------------------------------------------------ #
    def block_rel_slot(self, x: Tensor) -> Tensor:
        """Block centre in the drawer_slot frame [..., 3] (axis-aligned with the world)."""
        return x[..., self.sl_box_pos] - x[..., self.sl_slot]

    def in_drawer(self, x: Tensor) -> Tensor:
        """Block resting on the drawer floor, inside the walls."""
        c, h = self.cfg, self.cfg.box_half
        r = self.block_rel_slot(x)
        return ((r[..., 0] > c.interior_x[0] + 0.5 * h) & (r[..., 0] < c.interior_x[1] - 0.5 * h)
                & (r[..., 1] > c.interior_y[0] + 0.5 * h) & (r[..., 1] < c.interior_y[1] - 0.5 * h)
                & (r[..., 2].abs() < c.tol_rest_z))

    def released(self, x: Tensor) -> Tensor:
        """Neither finger nor the hand touches the block."""
        f = self.i_flag
        return (x[..., f["left_box"]] + x[..., f["right_box"]] + x[..., f["hand_box"]]) == 0

    def grasped(self, x: Tensor) -> Tensor:
        """Both fingers touch the block."""
        return (x[..., self.i_flag["left_box"]] > 0) & (x[..., self.i_flag["right_box"]] > 0)

    def tilt_deg(self, x: Tensor) -> Tensor:
        return torch.rad2deg(torch.arccos(self.box_zaxis(x)[..., 2].clamp(-1.0, 1.0)))

    def placed(self, x: Tensor) -> Tensor:
        """Success condition at one instant (an episode needs it for t_hold in a row)."""
        ok = self.in_drawer(x) & self.released(x) & (self.tilt_deg(x) < self.cfg.tol_tilt_deg)
        if self.cfg.require_closed:
            ok &= x[..., self.i_drawer] < self.cfg.tol_closed
        return ok

    def errors(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Block distance to drawer_slot [m] and tilt [deg]."""
        return self.block_rel_slot(x).norm(dim=-1), self.tilt_deg(x)

    def dropped(self, x: Tensor) -> Tensor:
        """Block fell off the table (episode failed)."""
        return x[..., self.sl_box_pos][..., 2] < self.cfg.table_z - 0.05
