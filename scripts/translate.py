"""Translate instructions into rewards with an LLM, and check them against the value's support.

For every instruction of the task's instruction file, draws --samples replies
through a prompt template (``direct`` or ``l2r``, rloc/llm/prompts.py), parses
the reward calls, checks them (ok / out_of_support / invalid, rloc/llm/tasks.py)
and, with --retry (default), asks once more with the validator's message when
a reply is not ok.  The learned value is not touched: an ok reward lies inside
the psi distribution it was trained on.

Experiments read the saved translations, never the API, so they are
reproducible and CI needs no credentials (scripts/compare_open_llm.py).

Which model answers is a profile of configs/llm.yaml (--llm; Anthropic models, or any
OpenAI-compatible API such as OpenAI, Gemini, OpenRouter or a local vLLM / Ollama server);
--provider, --model, --base-url, --api-key-env, --effort, --max-tokens and
--fallbacks / --no-fallbacks override its fields.

Outputs (--out, default data/translations/<task>_<template>[_noranges][_noretry]_<model>[_nofallbacks].json):
  the .json holds the settings, the system prompts, every request and reply,
  and the parsed reward of every sample; the .csv next to it has one row per
  instruction (rates, agreement between samples, error of the drawer target).

Usage:
  python scripts/translate.py --dry-run                       # print the prompts, call nothing
  python scripts/translate.py --template direct --samples 5
  python scripts/translate.py --template l2r --samples 5 --no-ranges
  python scripts/translate.py --only halfway,crack --samples 1
  python scripts/translate.py --llm sonnet --no-fallbacks
  python scripts/translate.py --llm openai --model <model name>          # needs OPENAI_API_KEY
  python scripts/translate.py --llm local --model <model name> --base-url http://localhost:11434/v1

Needs  pip install -e '.[llm]'  and credentials: for Anthropic  ant auth login  (or set
ANTHROPIC_API_KEY); for other providers the variable the profile's api_key_env names.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import datetime
import json
import re

import yaml

from rloc.eval.common import ROOT, load_config
from rloc.llm import prompts
from rloc.llm.client import load_profile, make_client
from rloc.llm.tasks import make_task
from rloc.llm.translate import summarize, translate

CONFIGS = {"open": "configs/panda_drawer_open.yaml"}


def default_out(args, profile) -> Path:
    model = re.sub(r"[^A-Za-z0-9.\-]+", "-", profile.model).strip("-")
    parts = [args.task, args.template] + (["noranges"] if not args.ranges else []) + \
            (["noretry"] if not args.retry else []) + [model] + \
            (["nofallbacks"] if profile.provider == "anthropic" and not profile.fallbacks else [])
    return ROOT / "data/translations" / ("_".join(parts) + ".json")


def write_summary(entries: list[dict], path: Path) -> list[dict]:
    rows = [summarize(e) for e in entries]
    for r, e in zip(rows, entries):
        r["expect"] = e.get("expect", "")
        r["modal_weights"] = json.dumps(r["modal_weights"]) if r["modal_weights"] is not None else ""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default="open", choices=sorted(CONFIGS))
    ap.add_argument("--config", default=None, help="task config (default: the task's config in configs/)")
    ap.add_argument("--instructions", default=None, help="default: data/instructions/<task>.yaml")
    ap.add_argument("--only", default=None, help="comma-separated instruction ids")
    ap.add_argument("--template", default="direct", choices=prompts.TEMPLATES)
    ap.add_argument("--ranges", action=argparse.BooleanOptionalAction, default=True,
                    help="list the value's training ranges in the prompt")
    ap.add_argument("--retry", action=argparse.BooleanOptionalAction, default=True,
                    help="ask once more with the validator's message when a reply is not ok")
    ap.add_argument("--samples", type=int, default=5, help="replies per instruction")
    ap.add_argument("--llm", default=None, help="model profile in --llm-config (default: its 'default')")
    ap.add_argument("--llm-config", default=str(ROOT / "configs/llm.yaml"))
    ap.add_argument("--provider", default=None, choices=["anthropic", "openai"], help="overrides the profile")
    ap.add_argument("--model", default=None, help="overrides the profile's model")
    ap.add_argument("--base-url", default=None, help="overrides the profile's API endpoint")
    ap.add_argument("--api-key-env", default=None, help="environment variable holding the API key")
    ap.add_argument("--effort", default=None, help="overrides the profile's effort ('none': not sent)")
    ap.add_argument("--max-tokens", type=int, default=None, help="overrides the profile's output limit")
    ap.add_argument("--fallbacks", action=argparse.BooleanOptionalAction, default=None,
                    help="Anthropic server-side refusal fallbacks (default: the profile's setting)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the prompts for the first instruction and stop")
    args = ap.parse_args()

    cfg = load_config(args.config or ROOT / CONFIGS[args.task])
    task = make_task(args.task, cfg)
    with open(args.instructions or ROOT / f"data/instructions/{args.task}.yaml") as f:
        items = yaml.safe_load(f)["instructions"]
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        missing = keep - {it["id"] for it in items}
        if missing:
            sys.exit(f"unknown instruction ids: {sorted(missing)}")
        items = [it for it in items if it["id"] in keep]
    sys_prompts = prompts.systems(task, args.template, args.ranges)

    if args.dry_run:
        for stage, text in sys_prompts.items():
            print(f"===== system ({stage}) =====\n{text}\n")
        first = items[0]["text"]
        if args.template == "l2r":
            print(f"===== user (motion) =====\n{first}\n")
            print(f"===== user (coder) =====\n{prompts.coder_user('l2r', description='<the motion description>')}")
        else:
            print(f"===== user (coder) =====\n{prompts.coder_user('direct', instruction=first)}")
        return

    with open(args.llm_config) as f:
        profiles = yaml.safe_load(f)
    try:
        profile = load_profile(profiles, args.llm, provider=args.provider, model=args.model, base_url=args.base_url,
                               api_key_env=args.api_key_env, max_tokens=args.max_tokens, fallbacks=args.fallbacks,
                               effort=args.effort)
    except (KeyError, ValueError) as e:
        sys.exit(f"model profile: {e}")
    if profile.effort == "none":
        profile.effort = None
    client = make_client(profile)
    out = Path(args.out) if args.out else default_out(args, profile)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"task": args.task, "template": args.template, "show_ranges": args.ranges, "retry": args.retry,
            "samples": args.samples, "model": profile.model, "llm": profile.to_dict(),
            "prompt_hash": prompts.prompt_hash(sys_prompts), "system_prompts": sys_prompts,
            "config": str(args.config or CONFIGS[args.task]),
            "created": datetime.datetime.now().isoformat(timespec="seconds")}
    entries = []
    for it in items:
        samples = [translate(task, client, it["text"], args.template, args.ranges, args.retry)
                   for _ in range(args.samples)]
        entries.append({"id": it["id"], "text": it["text"], "truth": it.get("truth", {}),
                        "expect": it.get("expect", ""), "samples": samples})
        s = summarize(entries[-1])
        print(f"{it['id']:15s} ok {s['ok']:.2f} (first try {s['ok_first_try']:.2f})  out {s['out_of_support']:.2f}  "
              f"invalid {s['invalid']:.2f}  agree {s['agreement']:.2f}  fraction {s['modal_fraction']}  "
              f"(truth {s['truth_fraction']}, expect {it.get('expect', '')})", flush=True)
        with open(out, "w") as f:  # after every instruction, so an interrupted run keeps what it has
            json.dump({"meta": meta, "entries": entries}, f, indent=1)
    write_summary(entries, out.with_suffix(".csv"))
    print(f"wrote {out} and {out.with_suffix('.csv').name}")


if __name__ == "__main__":
    main()
