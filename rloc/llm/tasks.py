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
    targets: dict[str, float] = field(default_factory=dict)

    def key(self) -> tuple:
        """Rounded, order-free form, to count how often samples agree."""
        return (tuple(sorted((k, round(v, 1)) for k, v in self.weights.items() if v != 0)),
                tuple(sorted((k, round(v, 2)) for k, v in self.targets.items()
                             if self.weights.get(k, 0) != 0)))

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
    scene: str = ""
    motion_template: str = ""  # the L2R Motion Descriptor's template (l2r prompt only)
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

    def psi(self, reading: Reading, n: int) -> Tensor:
        raise NotImplementedError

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


TASKS = {"open": OpenDrawerTask}


def make_task(name: str, cfg: dict) -> Task:
    if name not in TASKS:
        raise KeyError(f"unknown task {name!r}; choose from {sorted(TASKS)}")
    return TASKS[name](cfg)
