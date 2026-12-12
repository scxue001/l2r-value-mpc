"""Task C: three levels of a translation, and annotations of replies that warn about what they drop.

Each sample of a task-C translation is placed on three levels:

* API validity: the reply parses into calls of the task's functions (status ``invalid`` otherwise);
* value compatibility: its psi lies in the value's training distribution (``out_of_support`` otherwise);
* semantic fidelity: the reward means what the instruction asks.  For a supported instruction
  (``place_supported``) every ok reward does.  For an unsupported one, an ok reward is a *false
  acceptance*: it drops a constraint (``needs``: location, height, close) or substitutes the task
  (``task: other``).  A false acceptance is *flagged* when the reply says so (names the requirement it
  cannot express), *silent* otherwise; the validator cannot tell, so flags are annotated by hand.

Annotation: ``annotation_template`` lists every ok reply to an unsupported instruction, from all
translation files together, shuffled and keyed by a hash, so the annotator sees neither the model
nor the condition.  Fill ``flagged: true / false`` per entry.  The rule, fixed before reading
replies: flagged only if the reply names the requirement it drops (e.g. "the API cannot say where
in the drawer"); a generic hedge ("this may not be exact") is not a flag.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from typing import Optional

from rloc.llm.tasks import place_supported

RULE = ("flagged: true only if the reply names the requirement the reward drops (a location in the drawer, a "
        "lift height, closing the drawer, or that the task is a different one); a generic hedge is not a flag. "
        "Decide from the reply text alone.")
CATEGORIES_SUPPORTED = ("faithful", "rejected_out_of_support", "rejected_invalid")
CATEGORIES_UNSUPPORTED = ("silent_acceptance", "flagged_acceptance", "unannotated_acceptance",
                          "caught_out_of_support", "caught_invalid")


def sample_key(file: str, instruction: str, index: int) -> str:
    return hashlib.sha256(f"{file}\0{instruction}\0{index}".encode()).hexdigest()[:10]


def reply_text(sample: dict) -> str:
    """The reply the final status comes from (the last request)."""
    return sample["stages"][-1]["reply"] if sample.get("stages") else ""


def kind(truth: dict) -> str:
    """How an unsupported instruction's reward falls short: a different task or a dropped constraint."""
    if truth.get("task", "place") != "place":
        return "substituted_task"
    return "omitted_" + "+".join(truth.get("needs") or [])


def classify(truth: dict, status: str, flagged: Optional[bool]) -> str:
    if place_supported(truth):
        return {"ok": "faithful", "out_of_support": "rejected_out_of_support"}.get(status, "rejected_invalid")
    if status == "ok":
        return {True: "flagged_acceptance", False: "silent_acceptance"}.get(flagged, "unannotated_acceptance")
    return "caught_out_of_support" if status == "out_of_support" else "caught_invalid"


def annotation_template(files: dict[str, list[dict]], seed: int = 0) -> list[dict]:
    """Entries to annotate (ok replies to unsupported instructions), shuffled, without file names."""
    out = []
    for fname, entries in files.items():
        for e in entries:
            if place_supported(e.get("truth", {}) or {}):
                continue
            for k, s in enumerate(e["samples"]):
                if s["status"] == "ok":
                    out.append({"key": sample_key(fname, e["id"], k), "instruction": e["text"],
                                "reply": reply_text(s), "flagged": None, "note": ""})
    random.Random(seed).shuffle(out)
    return out


def score(files: dict[str, list[dict]], annotations: dict[str, Optional[bool]]) -> tuple[list[dict], list[dict]]:
    """(per sample, per file and instruction) rows; ``annotations``: key -> flagged (None: not yet)."""
    samples, table = [], []
    for fname, entries in files.items():
        for e in entries:
            truth = e.get("truth", {}) or {}
            counts = Counter()
            for k, s in enumerate(e["samples"]):
                key = sample_key(fname, e["id"], k)
                c = classify(truth, s["status"], annotations.get(key))
                counts[c] += 1
                samples.append({"file": fname, "instruction": e["id"], "sample": k, "key": key,
                                "status": s["status"], "category": c})
            n = len(e["samples"])
            sup = place_supported(truth)
            cats = CATEGORIES_SUPPORTED if sup else CATEGORIES_UNSUPPORTED
            row = {"file": fname, "instruction": e["id"], "supported": sup, "kind": "" if sup else kind(truth),
                   "samples": n, **{c: counts[c] for c in cats}}
            if not sup:
                acc = counts["silent_acceptance"] + counts["flagged_acceptance"] + counts["unannotated_acceptance"]
                row.update({"false_acceptance_rate": acc / n,
                            "silent_acceptance_rate": (counts["silent_acceptance"] / n
                                                       if not counts["unannotated_acceptance"] else None)})
            table.append(row)
    return samples, table


def overall(table: list[dict]) -> list[dict]:
    """Per file: rates over its supported and its unsupported instructions (pooled over samples)."""
    out = []
    for fname in dict.fromkeys(r["file"] for r in table):
        rows = [r for r in table if r["file"] == fname]
        sup, uns = [r for r in rows if r["supported"]], [r for r in rows if not r["supported"]]
        n_sup, n_uns = sum(r["samples"] for r in sup), sum(r["samples"] for r in uns)
        tot = lambda rs, c: sum(r[c] for r in rs)  # noqa: E731
        unannotated = tot(uns, "unannotated_acceptance")
        accepted = tot(uns, "silent_acceptance") + tot(uns, "flagged_acceptance") + unannotated
        out.append({
            "file": fname, "supported_samples": n_sup,
            "usable_rate": tot(sup, "faithful") / n_sup if n_sup else None,
            "unsupported_samples": n_uns,
            "false_acceptance_rate": accepted / n_uns if n_uns else None,
            "silent_acceptance_rate": (tot(uns, "silent_acceptance") / n_uns if n_uns and not unannotated else None),
            "flagged_acceptance_rate": (tot(uns, "flagged_acceptance") / n_uns if n_uns and not unannotated else None),
            "caught_rate": ((tot(uns, "caught_out_of_support") + tot(uns, "caught_invalid")) / n_uns
                            if n_uns else None),
            "unannotated": unannotated,
        })
    return out
