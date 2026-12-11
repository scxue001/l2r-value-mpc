"""Prompt templates for the reward translator.

* ``direct``: one stage.  The instruction goes straight to a reward coder
  that writes the calls.
* ``l2r``: two stages, following the structure of Language to Rewards
  (Yu et al., 2023): a Motion Descriptor fills in a fixed motion template,
  then a Reward Coder turns only that description into calls.  As in L2R,
  the template always has the line "the palm should move close to ...".
  The wording here is ours; the paper's prompts are for its own robots.

Both coders see the same API description (``Task.api_text``).  With
``show_ranges`` the API also lists the values the learned value was trained
on; without it the LLM only sees the functions.
"""

from __future__ import annotations

import hashlib

from rloc.llm.tasks import Task

TEMPLATES = ("direct", "l2r")

_CODER = """You write reward functions for a robot controller. A sampling model-predictive controller \
minimises the sum of the reward terms you set, so each term says what the robot should achieve, not how \
to move.

Scene:
{scene}

Reward functions you can call (each one at most once; leave a term out to switch it off):
{api}

Answer with a single Python code block that contains only calls to these functions, with literal \
arguments, and nothing else in the block. Write no other code."""

_CODER_USER_DIRECT = "Instruction: {instruction}"
_CODER_USER_L2R = "Write the reward for this motion description:\n\n{description}"

_MOTION = """You describe the motion a robot should make to follow an instruction, by filling in a template.

Scene:
{scene}

Template:
{template}

Rules:
* Replace every {{CHOICE: ...}} with exactly one of its options and every {{NUM: ...}} with a number.
* Keep every line of the template, in order, and add no other lines.
* Answer with the filled template only, from [start of description] to [end of description]."""

_RETRY = """{user}

Your previous answer was:
```python
{calls}
```
It was rejected:
{errors}
Write the corrected reward as a single Python code block."""


def coder_system(task: Task, show_ranges: bool = True) -> str:
    return _CODER.format(scene=task.scene, api=task.api_text(show_ranges))


def motion_system(task: Task) -> str:
    return _MOTION.format(scene=task.scene, template=task.motion_template)


def coder_user(template: str, instruction: str = "", description: str = "") -> str:
    if template == "direct":
        return _CODER_USER_DIRECT.format(instruction=instruction)
    if template == "l2r":
        return _CODER_USER_L2R.format(description=description.strip())
    raise ValueError(f"unknown template {template!r}; choose from {TEMPLATES}")


def retry_user(user: str, calls: list[str], reply: str, errors: list[str]) -> str:
    shown = "\n".join(calls) if calls else reply.strip() or "(empty)"
    return _RETRY.format(user=user, calls=shown, errors="\n".join(f"- {e}" for e in errors))


def systems(task: Task, template: str, show_ranges: bool = True) -> dict[str, str]:
    """The system prompts of a template, by stage."""
    if template not in TEMPLATES:
        raise ValueError(f"unknown template {template!r}; choose from {TEMPLATES}")
    out = {"coder": coder_system(task, show_ranges)}
    if template == "l2r":
        out = {"motion": motion_system(task), **out}
    return out


def prompt_hash(prompts: dict[str, str]) -> str:
    h = hashlib.sha256()
    for k in sorted(prompts):
        h.update(k.encode() + b"\0" + prompts[k].encode() + b"\0")
    return h.hexdigest()[:12]
