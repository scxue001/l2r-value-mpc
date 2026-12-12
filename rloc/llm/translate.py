"""One instruction through a prompt template, the validator and at most one retry; summaries over samples."""

from __future__ import annotations

from collections import Counter
from typing import Optional

from rloc.llm import prompts
from rloc.llm.tasks import Reading, Task


def translate(task: Task, client, instruction: str, template: str = "direct", show_ranges: bool = True,
              retry: bool = True) -> dict:
    """One sample: {"stages": [...], "attempts": [...], "status", "errors", "calls", "reading"}.

    ``stages`` records every request (stage name, user message, reply, model,
    stop reason); the system prompts are the same for every sample and are
    stored once by the caller.  The final status is the last attempt's.
    """
    sys_prompts = prompts.systems(task, template, show_ranges)
    stages = []

    def ask(stage: str, user: str) -> str:
        r = client.complete(sys_prompts[stage if stage != "retry" else "coder"], user)
        stages.append({"stage": stage, "user": user, "reply": r.text, "model": r.model,
                       "stop_reason": r.stop_reason, "usage": r.usage})
        return r.text

    if template == "l2r":
        description = ask("motion", instruction)
        user = prompts.coder_user("l2r", description=description)
    else:
        user = prompts.coder_user(template, instruction=instruction)
    reply = ask("coder", user)
    attempts = [task.check(reply)]
    if retry and attempts[-1].status != "ok":
        c = attempts[-1]
        reply = ask("retry", prompts.retry_user(user, c.calls, reply, c.errors))
        attempts.append(task.check(reply))
    final = attempts[-1]
    return {
        "stages": stages,
        "attempts": [{"status": a.status, "errors": a.errors, "calls": a.calls,
                      "reading": a.reading.to_dict() if a.reading else None} for a in attempts],
        "status": final.status,
        "errors": final.errors,
        "calls": final.calls,
        "reading": final.reading.to_dict() if final.reading else None,
    }


def modal_reading(samples: list[dict], status: str = "ok") -> tuple[Optional[Reading], float]:
    """The most common reading among samples with ``status`` and its share of all samples."""
    readings = [Reading.from_dict(s["reading"]) for s in samples if s["status"] == status]
    if not readings:
        return None, 0.0
    counts = Counter(r.key() for r in readings)
    key, n = counts.most_common(1)[0]
    return next(r for r in readings if r.key() == key), n / len(samples)


def summarize(entry: dict, task: Optional[Task] = None) -> dict:
    """Per-instruction numbers over its samples: parse and support rates, agreement, target error.

    The truth, modal-target and error columns come from the task (task B's when ``task`` is None).
    """
    from rloc.llm.tasks import open_summary_columns

    samples = entry["samples"]
    n = len(samples)
    status = Counter(s["status"] for s in samples)
    first = Counter(s["attempts"][0]["status"] for s in samples)
    modal, agree = modal_reading(samples)
    ok = [Reading.from_dict(s["reading"]) for s in samples if s["status"] == "ok"]
    columns = task.summary_columns if task is not None else open_summary_columns
    truth_cols, modal_cols, err_cols = columns(entry.get("truth", {}) or {}, modal, ok)
    palm_term = task.palm_term if task is not None else "palm_to_handle"
    palm = [s["reading"]["weights"].get(palm_term, 0) != 0 for s in samples if s["reading"]]
    return {
        "id": entry["id"],
        **truth_cols,
        "samples": n,
        "ok": status["ok"] / n,
        "out_of_support": status["out_of_support"] / n,
        "invalid": status["invalid"] / n,
        "ok_first_try": first["ok"] / n,
        "agreement": agree,
        **modal_cols,
        "modal_weights": modal.weights if modal else None,
        **err_cols,
        "palm_term_rate": sum(palm) / len(palm) if palm else None,
        **(task.extra_columns(entry) if task is not None else {}),
    }
