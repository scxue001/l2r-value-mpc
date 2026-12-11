"""Run the translator through a web chat UI instead of the API: export prompts, import the replies.

Export (``export_web``) writes the prompts as Markdown files plus a
``manifest.json``.  Two modes:

* ``per_instruction`` (default): one file per instruction, each pasted into a
  fresh chat, like one API request per instruction;
* ``batch``: one file with every instruction.  The model then sees all of
  them at once and can calibrate one answer against another, so these
  results are a different condition and are labelled ``mode: batch``.

The prompts contain only each instruction's id and text: never the intended
opening (``truth``), ``expect`` or the YAML's comments.  Only the ``direct``
template is offered: in one chat the reward coder would see the instruction,
which is what L2R's two stages keep apart.

Every reply starts with a line ``## <id>``, followed by one Python code block.
The user pastes the replies of one round of fresh chats into one Markdown
file; each file is one sample (``replies/*.md``).  Import (``import_web``)
splits the files by id, runs every section through the same parser and
validator as the API path (``Task.check``) and builds entries in the same
format as ``scripts/translate.py``, so ``scripts/compare_open_llm.py`` reads
them unchanged.  A web chat allows no automatic retry: imported samples are
first tries (``retry: false``).

The manifest records a hash of the exported prompt texts.  On import the
prompts are rebuilt from the current code and instruction file, and a
different hash means the replies answer an older prompt.
"""

from __future__ import annotations

import re
from typing import Optional

from rloc.llm import prompts
from rloc.llm.tasks import Task

MODES = ("per_instruction", "batch")
FORMAT_VERSION = 1

_PER_INSTRUCTION = """{system}

Instruction: {text}

Start your answer with the line `## {id}`, then give the single Python code block."""

_BATCH = """{system}

Below are several instructions. Treat each one on its own: write a separate reward for each, as if it were \
the only instruction.

For every instruction, write a line `## <id>` with its id, then a single Python code block with its reward. \
Answer every instruction, in the order given.

Instructions:
{lines}"""

_HEADER = ("<!-- rloc reward translator, web prompt: task={task} template={template} ranges={ranges} "
           "mode={mode} prompt_hash={hash}{id_part} -->\n"
           "<!-- Paste everything below this line into a new chat. -->\n\n")


def prompt_texts(task: Task, items: list[dict], mode: str = "per_instruction", template: str = "direct",
                 show_ranges: bool = True) -> dict[str, str]:
    """Prompt texts by file name, without headers (what the hash covers)."""
    if template != "direct":
        raise ValueError("the web workflow offers only the 'direct' template: in one chat the reward coder "
                         "would see the instruction, which L2R's two stages keep apart")
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    system = prompts.coder_system(task, show_ranges)
    if mode == "per_instruction":
        return {f"{it['id']}.md": _PER_INSTRUCTION.format(system=system, text=it["text"], id=it["id"])
                for it in items}
    lines = "\n".join(f"- `{it['id']}`: {it['text']}" for it in items)
    return {"prompt.md": _BATCH.format(system=system, lines=lines)}


def export_web(task: Task, items: list[dict], mode: str = "per_instruction", template: str = "direct",
               show_ranges: bool = True, created: str = "") -> tuple[dict[str, str], dict]:
    """(files by name, manifest).  Items need only ``id`` and ``text``; nothing else is exported."""
    texts = prompt_texts(task, items, mode, template, show_ranges)
    h = prompts.prompt_hash(texts)
    files = {}
    for name, text in texts.items():
        id_part = f" id={name[:-3]}" if mode == "per_instruction" else ""
        files[name] = _HEADER.format(task=task.name, template=template, ranges="on" if show_ranges else "off",
                                     mode=mode, hash=h, id_part=id_part) + text + "\n"
    manifest = {"format": FORMAT_VERSION, "task": task.name, "template": template, "show_ranges": show_ranges,
                "mode": mode, "prompt_hash": h, "ids": [it["id"] for it in items], "files": sorted(files),
                "created": created}
    return files, manifest


def check_manifest(task: Task, items: list[dict], manifest: dict) -> Optional[str]:
    """None if the current code and instruction file give the exported prompts, else what differs."""
    if manifest.get("format") != FORMAT_VERSION:
        return f"manifest format {manifest.get('format')!r}, expected {FORMAT_VERSION}"
    by_id = {it["id"]: it for it in items}
    missing = [i for i in manifest["ids"] if i not in by_id]
    if missing:
        return f"instruction ids no longer in the instruction file: {missing}"
    now = prompt_texts(task, [by_id[i] for i in manifest["ids"]], manifest["mode"], manifest["template"],
                       manifest["show_ranges"])
    if prompts.prompt_hash(now) != manifest["prompt_hash"]:
        return ("the prompts changed since the export (prompt templates, task API, value ranges or "
                "instruction texts): the replies answer an older prompt")
    return None


_HEADING = re.compile(r"^[ \t]*#{1,6}[ \t]*`?([^`\s]+)`?[ \t]*$")
_FENCE_LINE = re.compile(r"^[ \t]*(```|~~~)")


def split_replies(text: str, ids: list[str]) -> tuple[dict[str, str], list[str], list[str]]:
    """(sections by instruction id, ids answered more than once, ids not answered) of a reply file.

    A section starts at a heading whose text is a known id (``## halfway``,
    ``### `halfway```) and runs to the next such heading.  Other headings stay
    inside the current section; text before the first id heading is ignored;
    headings inside code blocks do not count.  An id answered twice keeps
    neither answer.
    """
    known = set(ids)
    sections: dict[str, list[str]] = {}
    twice: list[str] = []
    current: Optional[str] = None
    in_code = False
    for line in text.splitlines():
        if _FENCE_LINE.match(line):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m and m.group(1) in known:
            current = m.group(1)
            if current in sections:
                twice.append(current)
            sections[current] = []
            continue
        if current is not None:
            sections[current].append(line)
    twice = list(dict.fromkeys(twice))
    out = {i: "\n".join(lines).strip() for i, lines in sections.items() if i not in twice}
    return out, twice, [i for i in ids if i not in sections]


def import_web(task: Task, items: list[dict], manifest: dict, replies: dict[str, str],
               model: str) -> tuple[list[dict], list[str]]:
    """Entries in the format of scripts/translate.py (one sample per reply file), and problems found.

    ``items``: the instruction file's entries (for each id's text and its truth
    and expect, which were not exported).  An id without an answer in a file
    gets no sample from that file; one answered twice gets an invalid sample.
    """
    by_id = {it["id"]: it for it in items}
    entries = {i: {"id": i, "text": by_id[i]["text"], "truth": by_id[i].get("truth", {}),
                   "expect": by_id[i].get("expect", ""), "samples": []} for i in manifest["ids"]}
    problems = []
    for name, text in replies.items():
        sections, twice, absent = split_replies(text, manifest["ids"])
        problems += [f"{name}: {i} is answered more than once" for i in twice]
        if absent:
            problems.append(f"{name}: no answer for {', '.join(absent)}")
        for i in manifest["ids"]:
            if i in sections:
                reply = sections[i]
                c = task.check(reply)
            elif i in twice:
                reply, c = "", None
            else:
                continue
            attempt = ({"status": c.status, "errors": c.errors, "calls": c.calls,
                        "reading": c.reading.to_dict() if c.reading else None} if c else
                       {"status": "invalid", "errors": [f"answered more than once in {name}"], "calls": [],
                        "reading": None})
            entries[i]["samples"].append({
                "stages": [{"stage": "web", "user": by_id[i]["text"], "reply": reply, "model": model,
                            "stop_reason": "", "usage": {}, "file": name}],
                "attempts": [attempt], **attempt})
    return [e for e in entries.values() if e["samples"]], problems
