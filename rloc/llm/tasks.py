"""What the LLM may write for each task, and how that becomes psi.

A task lists the functions the LLM may call (named after the L2R
manipulation API), turns parsed calls into a ``Reading`` (term weights and
targets, in the task's own words), says where a reading falls outside the
psi distribution the value was trained on, and builds psi.

Three outcomes of a reply (``check``):

* ``invalid``: no psi can be built (unknown function, wrong arguments,
  unknown object, a term set twice, a fraction outside [0, 1], ...);
* ``out_of_support``: psi can be built, but the value never saw it (a weight
  or target outside the training ranges, a term the value was trained
  without).  V would be extrapolating there, so these are not run;
* ``ok``: psi inside the training distribution: no retraining needed.

The support comes from the ``value`` section of the task's config, the same
numbers ``make_value_psi_sampler`` draws from, so prompt, validator and
training cannot drift apart.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

from rloc.llm.parse import ParseError, RawCall, parse_calls

Tensor = torch.Tensor
EPS = 1e-6


class InvalidReward(ValueError):
    """Calls that do not describe a reward of this task."""


@dataclass
class Reading:
    """A reward in the task's own terms: weights of the LLM-set terms (missing = off) and their targets."""

    weights: dict[str, float] = field(default_factory=dict)
    targets: dict[str, float] = field(default_factory=dict)  # by term; "term.part" for a term with several numbers

    def key(self) -> tuple:
        """Rounded, order-free form, to count how often samples agree."""
        return (tuple(sorted((k, round(v, 1)) for k, v in self.weights.items() if v != 0)),
                tuple(sorted((k, round(v, 2)) for k, v in self.targets.items()
                             if self.weights.get(k.split(".")[0], 0) != 0)))

    def to_dict(self) -> dict:
        return {"weights": dict(self.weights), "targets": dict(self.targets)}

    @classmethod
    def from_dict(cls, d: dict) -> "Reading":
        return cls(dict(d["weights"]), dict(d["targets"]))


@dataclass
class Check:
    status: str  # ok | out_of_support | invalid
    errors: list[str]
    reading: Optional[Reading]
    calls: list[str]  # the parsed calls, normalised


@dataclass
class Function:
    """One function the LLM may call: its signature (from a stub) and its description."""

    stub: Callable
    doc: str

    @property
    def name(self) -> str:
        return self.stub.__name__

    @property
    def signature(self) -> inspect.Signature:
        return inspect.signature(self.stub, eval_str=True)

    def bind(self, call: RawCall) -> dict:
        try:
            bound = self.signature.bind(*call.args, **call.kwargs)
        except TypeError as e:
            raise InvalidReward(f"{call}: {e}") from None
        bound.apply_defaults()
        return dict(bound.arguments)

    def usage(self) -> str:
        return f"{self.name}{self.signature}"


def _number(call: RawCall, name: str, v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise InvalidReward(f"{call}: {name} must be a number, got {v!r}")
    return float(v)


def _string(call: RawCall, name: str, v) -> str:
    if not isinstance(v, str):
        raise InvalidReward(f"{call}: {name} must be a string, got {v!r}")
    return v


def _in(x: float, lo: float, hi: float) -> bool:
    return lo - EPS <= x <= hi + EPS


class Task:
    """Base class.  Subclasses define the scene, the functions, the motion template and the mapping."""

    name: str = ""
    palm_term: str = ""  # the term L2R's template adds ("the palm should move close to ...")
    scene: str = ""
    motion_template: str = ""  # the L2R Motion Descriptor's template (l2r prompt only)
    call_rule: str = "each one at most once; leave a term out to switch it off"  # in the coder prompt
    functions: tuple[Function, ...] = ()

    def function(self, name: str) -> Optional[Function]:
        return next((f for f in self.functions if f.name == name), None)

    def api_text(self, show_ranges: bool = True) -> str:
        lines = []
        for f in self.functions:
            lines.append(f"{f.usage()}\n    {f.doc}")
        text = "\n".join(lines)
        if show_ranges:
            text += "\n\nAllowed values (the controller only works inside these):\n" + self.ranges_text()
        return text

    # -- to be defined by a task -------------------------------------------- #
    def ranges_text(self) -> str:
        raise NotImplementedError

    def interpret(self, calls: list[RawCall]) -> Reading:
        raise NotImplementedError

    def support_violations(self, reading: Reading) -> list[str]:
        raise NotImplementedError

    def summary_columns(self, truth: dict, modal: Optional[Reading], ok: list[Reading]) -> tuple[dict, dict, dict]:
        """Task-specific columns of a translation summary: (truth, modal target, error over ok samples)."""
        raise NotImplementedError

    def short(self, s: dict) -> str:
        """The task-specific part of a summary row, for the console."""
        raise NotImplementedError

    def extra_columns(self, entry: dict) -> dict:
        """More task-specific summary columns that need every sample of an entry (default: none)."""
        return {}

    # -- shared ------------------------------------------------------------- #
    def check(self, text: str) -> Check:
        """Parse an LLM reply and place it: ok, out_of_support or invalid."""
        try:
            calls = parse_calls(text)
        except ParseError as e:
            return Check("invalid", [str(e)], None, [])
        shown = [str(c) for c in calls]
        try:
            reading = self.interpret(calls)
        except InvalidReward as e:
            return Check("invalid", [str(e)], None, shown)
        violations = self.support_violations(reading)
        return Check("out_of_support" if violations else "ok", violations, reading, shown)


# --------------------------------------------------------------------------- #
# task B: open the drawer
# --------------------------------------------------------------------------- #
def set_joint_fraction_reward(joint: str, fraction: float, weight: float = 5.0):
    """stub"""


def set_l2_distance_reward(a: str, b: str, weight: float = 5.0):
    """stub"""


def set_gripper_reward(state: str, weight: float = 5.0):
    """stub"""


class OpenDrawerTask(Task):
    """Task B.  LLM terms: ``drawer_opening`` (target fraction), ``palm_to_handle``, ``gripper``.

    The value was trained with the gripper term off, the drawer weight and
    target uniform in ``value.drawer_weight_range`` / ``drawer_target_range``,
    and ``palm_to_handle`` either exactly 0 or uniform in ``palm_weight_range``.
    """

    name = "open"
    palm_term = "palm_to_handle"
    scene = (
        "A Franka Panda arm with a parallel gripper stands at a table. On the table is a cabinet with one "
        "drawer, which starts closed. A horizontal handle bar is mounted on the drawer front. The drawer "
        "slides straight out; fully open it is 22 cm out.\n"
        "Objects you can name: \"palm\" (the point between the two fingertips), \"handle\" (the centre of "
        "the handle bar) and the joint \"drawer\" (0 = closed, 1 = fully open, 22 cm)."
    )
    motion_template = (
        "[start of description]\n"
        "* This is a task to {CHOICE: open, close, leave} the drawer.\n"
        "* To complete the task, the palm should move close to the {CHOICE: handle}.\n"
        "* The drawer should end up {NUM: 0.0} of the way open (0 = closed, 1 = fully open, 22 cm).\n"
        "* The gripper should be {CHOICE: open, closed, either}.\n"
        "[end of description]"
    )
    functions = (
        Function(set_joint_fraction_reward,
                 "Reward moving the joint (only \"drawer\") to `fraction` of its travel: 0 = closed, "
                 "1 = fully open (22 cm)."),
        Function(set_l2_distance_reward,
                 "Reward bringing object `a` close to object `b` (only \"palm\" and \"handle\")."),
        Function(set_gripper_reward,
                 "Reward the gripper being \"open\" or \"closed\"."),
    )

    def __init__(self, cfg: dict):
        self.cfg = cfg
        vc = cfg["value"]
        self.drawer_weight = tuple(vc["drawer_weight_range"])
        self.drawer_target = tuple(vc["drawer_target_range"])
        self.palm_weight = tuple(vc["palm_weight_range"])
        # fixed regularisers: what goal_only sets besides the LLM's terms
        self.fixed = {k: v for k, v in cfg["reward"]["goal_only"].items()
                      if k not in ("drawer_opening", "palm_to_handle", "gripper")}

    def ranges_text(self) -> str:
        (dw0, dw1), (dt0, dt1), (pw0, pw1) = self.drawer_weight, self.drawer_target, self.palm_weight
        return (f"- set_joint_fraction_reward(\"drawer\", ...): required; weight {dw0:g}-{dw1:g}, "
                f"fraction {dt0:g}-{dt1:g}\n"
                f"- set_l2_distance_reward(\"palm\", \"handle\", ...): optional; if used, weight {pw0:g}-{pw1:g}\n"
                f"- set_gripper_reward: not available in this task; leave it out")

    def interpret(self, calls: list[RawCall]) -> Reading:
        reading = Reading()

        def put(term: str, call: RawCall, weight: float, target: Optional[float] = None):
            if term in reading.weights:
                raise InvalidReward(f"{call}: the {term} term is set twice")
            if weight < 0:
                raise InvalidReward(f"{call}: weights must be >= 0")
            reading.weights[term] = weight
            if target is not None:
                reading.targets[term] = target

        for call in calls:
            f = self.function(call.name)
            if f is None:
                known = ", ".join(g.name for g in self.functions)
                raise InvalidReward(f"{call}: unknown function {call.name!r} (available: {known})")
            a = f.bind(call)
            w = _number(call, "weight", a["weight"])
            if f.name == "set_joint_fraction_reward":
                if _string(call, "joint", a["joint"]) != "drawer":
                    raise InvalidReward(f"{call}: the only joint is \"drawer\"")
                frac = _number(call, "fraction", a["fraction"])
                if not _in(frac, 0.0, 1.0):
                    raise InvalidReward(f"{call}: fraction must be in [0, 1]")
                put("drawer_opening", call, w, frac)
            elif f.name == "set_l2_distance_reward":
                pair = {_string(call, "a", a["a"]), _string(call, "b", a["b"])}
                if pair != {"palm", "handle"}:
                    raise InvalidReward(f"{call}: the only distance in this task is between \"palm\" and \"handle\"")
                put("palm_to_handle", call, w)
            elif f.name == "set_gripper_reward":
                state = _string(call, "state", a["state"])
                if state not in ("open", "closed"):
                    raise InvalidReward(f"{call}: state must be \"open\" or \"closed\"")
                put("gripper", call, w, 1.0 if state == "open" else 0.0)
        return reading

    def support_violations(self, reading: Reading) -> list[str]:
        v = []
        w = reading.weights.get("drawer_opening", 0.0)
        if w == 0:
            v.append("set_joint_fraction_reward(\"drawer\", ...) is required (with a weight > 0)")
        else:
            if not _in(w, *self.drawer_weight):
                v.append(f"drawer weight {w:g} is outside {self.drawer_weight[0]:g}-{self.drawer_weight[1]:g}")
            f = reading.targets["drawer_opening"]
            if not _in(f, *self.drawer_target):
                v.append(f"drawer fraction {f:g} is outside {self.drawer_target[0]:g}-{self.drawer_target[1]:g}")
        p = reading.weights.get("palm_to_handle", 0.0)
        if p != 0 and not _in(p, *self.palm_weight):
            v.append(f"palm-handle weight {p:g} is outside {self.palm_weight[0]:g}-{self.palm_weight[1]:g} "
                     f"(or leave the term out)")
        if reading.weights.get("gripper", 0.0) != 0:
            v.append("set_gripper_reward is not available in this task")
        return v

    def psi(self, reading: Reading, n: int) -> Tensor:
        from rloc.envs.panda_drawer_open import PandaDrawerOpen

        spec = {**self.fixed, **{k: w for k, w in reading.weights.items() if w != 0}}
        return PandaDrawerOpen.make_psi(PandaDrawerOpen.default_reward(), spec,
                                        drawer_target=reading.targets.get("drawer_opening", 0.0),
                                        gripper_target=reading.targets.get("gripper", 0.0), n=n)

    def oracle(self, fraction: float) -> Reading:
        """The hand-written goal-only reward for an instruction whose intended opening is ``fraction``."""
        return Reading({"drawer_opening": float(self.cfg["reward"]["goal_only"]["drawer_opening"])},
                       {"drawer_opening": float(fraction)})

    def summary_columns(self, truth, modal, ok):
        return open_summary_columns(truth, modal, ok)

    def short(self, s: dict) -> str:
        return f"fraction {s['modal_fraction']} (truth {s['truth_fraction']})"


def open_summary_columns(truth: dict, modal: Optional[Reading], ok: list[Reading]) -> tuple[dict, dict, dict]:
    t = truth.get("fraction")
    errs = [abs(r.targets["drawer_opening"] - t) for r in ok if t is not None and "drawer_opening" in r.targets]
    return ({"truth_fraction": t},
            {"modal_fraction": modal.targets.get("drawer_opening") if modal else None},
            {"mean_abs_fraction_error": sum(errs) / len(errs) if errs else None})


# --------------------------------------------------------------------------- #
# task A: push the block
# --------------------------------------------------------------------------- #
def set_block_target_offset(dx_cm: float, dy_cm: float, weight: float = 5.0):
    """stub"""


class PushTask(Task):
    """Task A.  LLM terms: ``block_to_target`` (an offset from where the block starts) and ``palm_to_block``.

    The instruction does not depend on the episode but the block's start
    does, so the LLM writes the target relative to the block's start
    (``targets["block_to_target.dx"/".dy"]``, cm, robot frame) and each
    episode's target is block start + offset.  The value was trained with
    targets uniform in the goal box minus ``value.holdout_box`` (whether a
    target lies there depends on the episode: ``target_in_support``), the
    target weight uniform in ``value.target_weight_range`` and
    ``palm_to_block`` either exactly 0 or uniform in ``palm_weight_range``.
    The push distance must lie in ``env.goal_dist``: that is not a limit of
    the value's psi but of the task as trained and evaluated (the
    demonstrations and every evaluation episode push 10-25 cm).
    """

    name = "push"
    palm_term = "palm_to_block"
    scene = (
        "A Franka Panda arm stands at a table, with its base at the origin. On the table in front of it is "
        "an 8 cm cube (the block). The arm can only push the block; it cannot pick it up.\n"
        "Directions are the robot's: x points away from the robot (forward), y points to the robot's left. "
        "So +x is forward / away from the robot, -x is back / toward the robot, +y is left and -y is right.\n"
        "Objects you can name: \"palm\" (the point between the two fingertips) and \"block\" (the centre of "
        "the cube). The block's position changes from episode to episode, so the target is given relative to "
        "where the block starts."
    )
    motion_template = (
        "[start of description]\n"
        "* This is a task to {CHOICE: push, lift, leave} the block.\n"
        "* To complete the task, the palm should move close to the {CHOICE: block}.\n"
        "* The block should end up {NUM: 0.0} cm along x (forward) and {NUM: 0.0} cm along y (left) "
        "from where it starts.\n"
        "[end of description]"
    )
    functions = (
        Function(set_block_target_offset,
                 "Reward moving the block to the point `dx_cm` centimetres along x (forward) and `dy_cm` "
                 "centimetres along y (left) from where it starts."),
        Function(set_l2_distance_reward,
                 "Reward bringing object `a` close to object `b` (only \"palm\" and \"block\")."),
    )

    def __init__(self, cfg: dict):
        from dataclasses import fields as dc_fields

        from rloc.envs.panda_push import PandaPushConfig

        self.cfg = cfg
        vc = cfg["value"]
        names = {f.name for f in dc_fields(PandaPushConfig)}
        env = PandaPushConfig(**{k: tuple(v) if isinstance(v, list) else v
                                 for k, v in cfg.get("env", {}).items() if k in names})
        self.distance = tuple(100 * d for d in env.goal_dist)  # cm
        self.target_z = env.table_z + env.box_half  # PandaPush.target_z()
        self.goal_box = {"x": tuple(env.goal_x), "y": tuple(env.goal_y)}  # m
        self.holdout_box = {k: tuple(v) for k, v in vc["holdout_box"].items()}
        self.target_weight = tuple(vc["target_weight_range"])
        self.palm_weight = tuple(vc["palm_weight_range"])
        self.fixed = {k: v for k, v in cfg["reward"]["goal_only"].items()
                      if k not in ("block_to_target", "palm_to_block")}

    def ranges_text(self) -> str:
        (tw0, tw1), (d0, d1), (pw0, pw1) = self.target_weight, self.distance, self.palm_weight
        return (f"- set_block_target_offset(...): required; weight {tw0:g}-{tw1:g}; the offset's length "
                f"sqrt(dx_cm^2 + dy_cm^2) {d0:g}-{d1:g} cm\n"
                f"- set_l2_distance_reward(\"palm\", \"block\", ...): optional; if used, weight {pw0:g}-{pw1:g}")

    def interpret(self, calls: list[RawCall]) -> Reading:
        reading = Reading()
        for call in calls:
            f = self.function(call.name)
            if f is None:
                known = ", ".join(g.name for g in self.functions)
                raise InvalidReward(f"{call}: unknown function {call.name!r} (available: {known})")
            a = f.bind(call)
            w = _number(call, "weight", a["weight"])
            if w < 0:
                raise InvalidReward(f"{call}: weights must be >= 0")
            if f.name == "set_block_target_offset":
                term = "block_to_target"
                dx, dy = _number(call, "dx_cm", a["dx_cm"]), _number(call, "dy_cm", a["dy_cm"])
                targets = {f"{term}.dx": round(dx, 1), f"{term}.dy": round(dy, 1)}
            else:
                pair = {_string(call, "a", a["a"]), _string(call, "b", a["b"])}
                if pair != {"palm", "block"}:
                    raise InvalidReward(f"{call}: the only distance in this task is between \"palm\" and \"block\"")
                term, targets = "palm_to_block", {}
            if term in reading.weights:
                raise InvalidReward(f"{call}: the {term} term is set twice")
            reading.weights[term] = w
            reading.targets.update(targets)
        return reading

    @staticmethod
    def offset_cm(reading: Reading) -> tuple[float, float]:
        return reading.targets["block_to_target.dx"], reading.targets["block_to_target.dy"]

    def support_violations(self, reading: Reading) -> list[str]:
        v = []
        w = reading.weights.get("block_to_target", 0.0)
        if w == 0:
            v.append("set_block_target_offset(...) is required (with a weight > 0)")
        else:
            if not _in(w, *self.target_weight):
                v.append(f"target weight {w:g} is outside {self.target_weight[0]:g}-{self.target_weight[1]:g}")
            d = math.hypot(*self.offset_cm(reading))
            if not _in(d, *self.distance):
                v.append(f"offset length {d:.1f} cm is outside {self.distance[0]:g}-{self.distance[1]:g} cm")
        p = reading.weights.get("palm_to_block", 0.0)
        if p != 0 and not _in(p, *self.palm_weight):
            v.append(f"palm-block weight {p:g} is outside {self.palm_weight[0]:g}-{self.palm_weight[1]:g} "
                     f"(or leave the term out)")
        return v

    def targets_xy(self, reading: Reading, block_xy: Tensor) -> Tensor:
        """Each episode's target [n, 2] (m): block start [n, 2] + the reading's offset."""
        dx, dy = self.offset_cm(reading)
        return block_xy + torch.tensor([dx, dy], dtype=block_xy.dtype) / 100

    @staticmethod
    def _inside(xy: Tensor, box: dict) -> Tensor:
        return ((xy[:, 0] >= box["x"][0]) & (xy[:, 0] <= box["x"][1])
                & (xy[:, 1] >= box["y"][0]) & (xy[:, 1] <= box["y"][1]))

    def target_in_support(self, targets: Tensor) -> Tensor:
        """[n] bool: targets [n, 2] on the part of the table the value was trained on (goal box minus held-out box)."""
        return self._inside(targets, self.goal_box) & ~self._inside(targets, self.holdout_box)

    def psi(self, reading: Reading, block_xy: Tensor) -> Tensor:  # type: ignore[override]
        """psi [n, P] for episodes whose blocks start at block_xy [n, 2]."""
        from rloc.envs.panda_push import PandaPush

        t = self.targets_xy(reading, block_xy)
        reward = PandaPush.default_reward()
        z = torch.full((len(t), 1), self.target_z)
        spec = {"block_to_target": {"weight": reading.weights["block_to_target"], "target": torch.cat([t, z], -1)},
                "palm_to_block": {"weight": reading.weights.get("palm_to_block", 0.0)},
                **{k: {"weight": float(v)} for k, v in self.fixed.items()}}
        return reward.pack_batch(len(t), spec)

    def oracle(self, dx_cm: float, dy_cm: float) -> Reading:
        """The hand-written goal-only reward with the intended offset."""
        return Reading({"block_to_target": float(self.cfg["reward"]["goal_only"]["block_to_target"])},
                       {"block_to_target.dx": float(dx_cm), "block_to_target.dy": float(dy_cm)})

    def summary_columns(self, truth, modal, ok):
        t = (truth.get("dx"), truth.get("dy"))
        has = None not in t
        cols_t = {"truth_dx_cm": t[0], "truth_dy_cm": t[1]}
        m = self.offset_cm(modal) if modal and "block_to_target.dx" in modal.targets else (None, None)
        cols_m = {"modal_dx_cm": m[0], "modal_dy_cm": m[1]}
        errs = [offset_errors(self.offset_cm(r), t) for r in ok if has and "block_to_target.dx" in r.targets]
        mean = lambda k: sum(e[k] for e in errs) / len(errs) if errs else None  # noqa: E731
        return cols_t, cols_m, {"mean_target_error_cm": mean("target"), "mean_distance_error_cm": mean("distance"),
                                "mean_direction_error_deg": mean("direction")}

    def short(self, s: dict) -> str:
        return (f"offset ({s['modal_dx_cm']}, {s['modal_dy_cm']}) cm "
                f"(truth ({s['truth_dx_cm']}, {s['truth_dy_cm']}), mean error {s['mean_target_error_cm']})")


def offset_errors(got: tuple[float, float], want: tuple[float, float]) -> dict:
    """Target error (cm), error in the push distance (cm, signed: + = too far) and in direction (deg)."""
    target = math.hypot(got[0] - want[0], got[1] - want[1])
    distance = math.hypot(*got) - math.hypot(*want)
    a = math.degrees(math.atan2(got[1], got[0]) - math.atan2(want[1], want[0]))
    direction = abs((a + 180) % 360 - 180)
    return {"target": target, "distance": distance, "direction": direction}


# --------------------------------------------------------------------------- #
# task C: put the block in the drawer
# --------------------------------------------------------------------------- #
DRAWER_NAME_ERROR = '"drawer" is the joint; the spot in the drawer where the block should rest is "drawer_slot"'


def place_supported(truth: dict) -> bool:
    """An instruction the task-C reward can express: putting the block in the drawer, with no extra constraint.

    ``truth.task`` is "place" for that task ("other" for a different one, e.g. "hand me the block");
    ``truth.needs`` lists requirements the reward cannot express (a location in the drawer, a lift
    height, closing the drawer).  Stages the instruction spells out (``truth.stages``: grasp, lift,
    carry, release) are part of placing and do not make it unsupported.
    """
    return truth.get("task", "place") == "place" and not truth.get("needs")


class PlaceTask(Task):
    """Task C.  LLM terms: ``block_to_slot``, ``palm_to_block``, ``gripper``, ``drawer_opening``.

    The value's psi holds only term weights: ``drawer_slot`` is a fixed site
    (it moves with the drawer, but no term sets where it is), so the LLM
    chooses terms, not targets.  The value was trained with ``block_to_slot``
    uniform in ``value.slot_weight_range``, ``palm_to_block`` either exactly 0
    or uniform in ``palm_weight_range``, and the gripper and drawer terms off:
    one fixed gripper target cannot say "close, then open again", which is
    the multi-stage part the value is meant to supply.

    Object names: ``"drawer_slot"`` is the spatial target, ``"drawer"`` only
    the joint.  ``set_l2_distance_reward("block", "drawer")`` is invalid (not
    an alias), so how often the names are confused can be counted.
    """

    name = "place"
    palm_term = "palm_to_block"
    # set_l2_distance_reward names two terms here (block-drawer_slot and palm-block)
    call_rule = "each term at most once; leave a term out to switch it off"
    scene = (
        "A Franka Panda arm with a parallel gripper stands at a table. On the table, to the right of a "
        "cabinet, is a 5 cm cube (the block). The cabinet has one drawer, which is already fully open "
        "(22 cm out); a horizontal handle bar is mounted on the drawer front. The block's position on the "
        "table changes from episode to episode.\n"
        "Objects you can name: \"palm\" (the point between the two fingertips), \"block\" (the centre of the "
        "cube), \"drawer_slot\" (the spot on the drawer floor where the block should rest; it moves with the "
        "drawer, and its place in the drawer cannot be changed) and the joint \"drawer\" (0 = closed, "
        "1 = fully open, 22 cm)."
    )
    motion_template = (
        "[start of description]\n"
        "* This is a task to {CHOICE: place, push, lift, leave} the block.\n"
        "* To complete the task, the palm should move close to the {CHOICE: block}.\n"
        "* The block should end up {CHOICE: in the drawer, on the table, in the hand}.\n"
        "* The gripper should be {CHOICE: open, closed, either}.\n"
        "* The drawer should end up {NUM: 0.0} of the way open (0 = closed, 1 = fully open, 22 cm).\n"
        "[end of description]"
    )
    functions = (
        Function(set_l2_distance_reward,
                 "Reward bringing object `a` close to object `b` (only \"block\" and \"drawer_slot\", or "
                 "\"palm\" and \"block\")."),
        Function(set_gripper_reward,
                 "Reward the gripper being \"open\" or \"closed\"."),
        Function(set_joint_fraction_reward,
                 "Reward moving the joint (only \"drawer\") to `fraction` of its travel: 0 = closed, "
                 "1 = fully open (22 cm)."),
    )
    PAIRS = {frozenset({"block", "drawer_slot"}): "block_to_slot", frozenset({"palm", "block"}): "palm_to_block"}
    LLM_TERMS = ("block_to_slot", "palm_to_block", "gripper", "drawer_opening")

    def __init__(self, cfg: dict):
        self.cfg = cfg
        vc = cfg["value"]
        self.slot_weight = tuple(vc["slot_weight_range"])
        self.palm_weight = tuple(vc["palm_weight_range"])
        self.fixed = {k: v for k, v in cfg["reward"]["goal_only"].items() if k not in self.LLM_TERMS}

    def ranges_text(self) -> str:
        (sw0, sw1), (pw0, pw1) = self.slot_weight, self.palm_weight
        return (f"- set_l2_distance_reward(\"block\", \"drawer_slot\", ...): required; weight {sw0:g}-{sw1:g}\n"
                f"- set_l2_distance_reward(\"palm\", \"block\", ...): optional; if used, weight {pw0:g}-{pw1:g}\n"
                f"- set_gripper_reward: not available in this task; leave it out\n"
                f"- set_joint_fraction_reward: not available in this task; leave it out")

    def interpret(self, calls: list[RawCall]) -> Reading:
        reading = Reading()
        for call in calls:
            f = self.function(call.name)
            if f is None:
                known = ", ".join(g.name for g in self.functions)
                raise InvalidReward(f"{call}: unknown function {call.name!r} (available: {known})")
            a = f.bind(call)
            w = _number(call, "weight", a["weight"])
            if w < 0:
                raise InvalidReward(f"{call}: weights must be >= 0")
            target = None
            if f.name == "set_l2_distance_reward":
                pair = frozenset({_string(call, "a", a["a"]), _string(call, "b", a["b"])})
                if "drawer" in pair:
                    raise InvalidReward(f"{call}: {DRAWER_NAME_ERROR}")
                if pair not in self.PAIRS:
                    raise InvalidReward(f"{call}: the distances in this task are between \"block\" and "
                                        f"\"drawer_slot\", and between \"palm\" and \"block\"")
                term = self.PAIRS[pair]
            elif f.name == "set_gripper_reward":
                state = _string(call, "state", a["state"])
                if state not in ("open", "closed"):
                    raise InvalidReward(f"{call}: state must be \"open\" or \"closed\"")
                term, target = "gripper", 1.0 if state == "open" else 0.0
            else:
                joint = _string(call, "joint", a["joint"])
                if joint != "drawer":
                    raise InvalidReward(f"{call}: the only joint is \"drawer\"")
                frac = _number(call, "fraction", a["fraction"])
                if not _in(frac, 0.0, 1.0):
                    raise InvalidReward(f"{call}: fraction must be in [0, 1]")
                term, target = "drawer_opening", frac
            if term in reading.weights:
                raise InvalidReward(f"{call}: the {term} term is set twice")
            reading.weights[term] = w
            if target is not None:
                reading.targets[term] = target
        return reading

    def support_violations(self, reading: Reading) -> list[str]:
        v = []
        w = reading.weights.get("block_to_slot", 0.0)
        if w == 0:
            v.append("set_l2_distance_reward(\"block\", \"drawer_slot\", ...) is required (with a weight > 0)")
        elif not _in(w, *self.slot_weight):
            v.append(f"block-drawer_slot weight {w:g} is outside {self.slot_weight[0]:g}-{self.slot_weight[1]:g}")
        p = reading.weights.get("palm_to_block", 0.0)
        if p != 0 and not _in(p, *self.palm_weight):
            v.append(f"palm-block weight {p:g} is outside {self.palm_weight[0]:g}-{self.palm_weight[1]:g} "
                     f"(or leave the term out)")
        if reading.weights.get("gripper", 0.0) != 0:
            v.append("set_gripper_reward is not available in this task")
        if reading.weights.get("drawer_opening", 0.0) != 0:
            v.append("set_joint_fraction_reward is not available in this task")
        return v

    def weights(self, reading: Reading) -> dict[str, float]:
        """Every term weight of the reward: the fixed regularisers plus the reading's nonzero terms."""
        return {**{k: float(v) for k, v in self.fixed.items()},
                **{k: float(w) for k, w in reading.weights.items() if w != 0}}

    def psi(self, reading: Reading, n: int) -> Tensor:
        from rloc.envs.panda_drawer_place import PandaDrawerPlace

        return PandaDrawerPlace.make_psi(PandaDrawerPlace.default_reward(), self.weights(reading),
                                         gripper_target=reading.targets.get("gripper", 1.0),
                                         drawer_target=reading.targets.get("drawer_opening", 1.0), n=n)

    def _reading(self, name: str) -> Reading:
        spec = self.cfg["reward"][name]
        return Reading({k: float(spec[k]) for k in ("block_to_slot", "palm_to_block") if spec.get(k)})

    def oracle(self) -> Reading:
        """The hand-written goal-only reward: the same for every supported instruction (psi has no target)."""
        return self._reading("goal_only")

    def l2r(self) -> Reading:
        """The hand-written L2R reward (goal-only plus the palm term)."""
        return self._reading("l2r")

    def summary_columns(self, truth, modal, ok):
        w = modal.weights if modal else {}
        return ({"truth_task": truth.get("task", "place"), "truth_needs": ",".join(truth.get("needs") or []),
                 "supported": place_supported(truth)},
                {"modal_slot_weight": w.get("block_to_slot") if modal else None,
                 "modal_palm_weight": w.get("palm_to_block", 0.0) if modal else None},
                {})

    def extra_columns(self, entry: dict) -> dict:
        samples = entry["samples"]
        n = len(samples)
        with_reading = [s["reading"]["weights"] for s in samples if s["reading"]]
        rate = lambda term: (sum(w.get(term, 0) != 0 for w in with_reading) / len(with_reading)  # noqa: E731
                             if with_reading else None)
        ok = sum(s["status"] == "ok" for s in samples)
        return {
            # an ok reward for an instruction it cannot express: a dropped constraint or a substituted task
            "false_acceptance": ok / n if not place_supported(entry.get("truth", {}) or {}) else None,
            "gripper_term_rate": rate("gripper"),
            "drawer_term_rate": rate("drawer_opening"),
            "drawer_name_confusion": sum(any(DRAWER_NAME_ERROR in e for e in s["errors"]) for s in samples) / n,
        }

    def short(self, s: dict) -> str:
        tag = "supported" if s["supported"] else f"unsupported: {s['truth_task']} {s['truth_needs']}".strip()
        return f"slot {s['modal_slot_weight']} palm {s['modal_palm_weight']} ({tag})"


TASKS = {"open": OpenDrawerTask, "push": PushTask, "place": PlaceTask}


def make_task(name: str, cfg: dict) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    return TASKS[name](cfg)
