"""Translate instructions into rewards with an LLM, and check them against the value's support.

For every instruction of the task's instruction file, draws --samples replies
through a prompt template (``direct`` or ``l2r``, rloc/llm/prompts.py), parses
the reward calls, checks them (ok / out_of_support / invalid, rloc/llm/tasks.py)
and, with --retry (default), asks once more with the validator's message when
a reply is not ok.  The learned value is not touched: an ok reward lies inside
the psi distribution it was trained on.

Experiments read the saved translations, never the API, so they are
reproducible and CI needs no credentials (scripts/compare_open_llm.py for task B,
scripts/compare_push_llm.py for task A, --task push, scripts/compare_place_llm.py for task C,
--task place).

Which model answers is a profile of configs/llm.yaml (--llm; Anthropic models, or any
OpenAI-compatible API such as OpenAI, Gemini, OpenRouter or a local vLLM / Ollama server);
--provider, --model, --base-url, --api-key-env, --effort, --max-tokens and
--fallbacks / --no-fallbacks override its fields.

Outputs (--out, default data/translations/<task>_<template>[_noranges][_noretry]_<model>[_nofallbacks].json):
  the .json holds the settings, the system prompts, every request and reply,
  and the parsed reward of every sample; the .csv next to it has one row per
  instruction (rates, agreement between samples, error of the target: drawer fraction or block offset).

Usage:
  python scripts/translate.py --dry-run                       # print the prompts, call nothing
  python scripts/translate.py --template direct --samples 5
  python scripts/translate.py --template l2r --samples 5 --no-ranges
  python scripts/translate.py --only halfway,crack --samples 1
  python scripts/translate.py --task push --dry-run                 # task A: push the block by an offset
  python scripts/translate.py --task place --dry-run                # task C: put the block in the drawer
  python scripts/translate.py --llm sonnet --no-fallbacks
  python scripts/translate.py --llm openai --model <model name>          # needs OPENAI_API_KEY
  python scripts/translate.py --llm local --model <model name> --base-url http://localhost:11434/v1

Needs  pip install -e '.[llm]'  and credentials: for Anthropic  ant auth login  (or set
ANTHROPIC_API_KEY); for other providers the variable the profile's api_key_env names.

Without an API: a web chat UI (rloc/llm/web.py)
  python scripts/translate.py --export-web                    # writes data/web/open_direct_per_instruction/
  #   paste each <id>.md into a fresh chat; collect one round of replies (each starts
  #   with "## <id>") in one file, replies/round1.md; another round of fresh chats
  #   is replies/round2.md, and so on: one file = one sample
  python scripts/translate.py --import-web data/web/open_direct_per_instruction --model "<model the UI showed>"
  --web-mode batch exports all instructions in one prompt (a different condition: the model
  sees them together).  Only the direct template; imported samples are first tries (no retry).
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
from rloc.llm.web import MODES, check_manifest, export_web, import_web

CONFIGS = {"open": "configs/panda_drawer_open.yaml", "push": "configs/panda_push.yaml",
           "place": "configs/panda_drawer_place.yaml"}


def default_out(args, profile) -> Path:
    model = slug(profile.model)
    parts = [args.task, args.template] + (["noranges"] if not args.ranges else []) + \
            (["noretry"] if not args.retry else []) + [model] + \
            (["nofallbacks"] if profile.provider == "anthropic" and not profile.fallbacks else [])
    return ROOT / "data/translations" / ("_".join(parts) + ".json")


def slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.\-]+", "-", text).strip("-")


def print_summary(entry: dict, task) -> None:
    s = summarize(entry, task)
    print(f"{entry['id']:15s} ok {s['ok']:.2f} (first try {s['ok_first_try']:.2f})  out {s['out_of_support']:.2f}  "
          f"invalid {s['invalid']:.2f}  agree {s['agreement']:.2f}  {task.short(s)}  "
          f"(expect {entry.get('expect', '')}, {s['samples']} samples)", flush=True)


def save_translations(meta: dict, entries: list[dict], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"meta": meta, "entries": entries}, f, indent=1)


def run_export(args, task, items: list[dict]) -> None:
    mode = args.web_mode
    d = Path(args.export_web) if args.export_web else \
        ROOT / "data/web" / f"{args.task}_{args.template}{'' if args.ranges else '_noranges'}_{mode}"
    try:
        files, manifest = export_web(task, items, mode, args.template, args.ranges,
                                     created=datetime.datetime.now().isoformat(timespec="seconds"))
    except ValueError as e:
        sys.exit(str(e))
    old = d / "manifest.json"
    replies = sorted((d / "replies").glob("*.md"))
    if old.exists() and replies and json.loads(old.read_text())["prompt_hash"] != manifest["prompt_hash"] \
            and not args.force:
        sys.exit(f"{d} holds replies to a different prompt; export elsewhere (--export-web DIR) or pass --force")
    (d / "replies").mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (d / name).write_text(text)
    old.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {len(files)} prompt file(s) and manifest.json to {d}")
    print("paste each prompt into a fresh chat; save one round of replies (each starts with '## <id>') as "
          f"{d / 'replies'}/<round>.md, then run --import-web {d} --model \"<model the UI showed>\"")


def run_import(args, task, items: list[dict]) -> None:
    d = Path(args.import_web)
    manifest = json.loads((d / "manifest.json").read_text())
    if manifest["task"] != args.task:
        sys.exit(f"{d} was exported for task {manifest['task']!r}; pass --task {manifest['task']}")
    unknown = [i for i in manifest["ids"] if i not in {it["id"] for it in items}]
    if unknown:
        sys.exit(f"instruction ids of the export are not in the instruction file: {unknown}")
    problem = check_manifest(task, items, manifest)
    if problem:
        if not args.force:
            sys.exit(f"{problem}; pass --force to import anyway (recorded in the output)")
        print(f"warning: {problem}")
    if not args.model:
        sys.exit("--model: name the model that answered, as the web UI showed it")
    paths = [Path(p) for p in args.replies] if args.replies else sorted((d / "replies").glob("*.md"))
    if not paths:
        sys.exit(f"no reply files: save them as {d / 'replies'}/<round>.md or pass --replies")
    entries, problems = import_web(task, items, manifest, {p.name: p.read_text() for p in paths}, args.model)
    for msg in problems:
        print(f"note: {msg}")
    if not entries:
        sys.exit("no answers found: every reply must start with a line '## <id>'")
    meta = {"task": args.task, "template": manifest["template"], "show_ranges": manifest["show_ranges"],
            "retry": False, "samples": len(paths), "model": args.model,
            "llm": {"provider": "web", "model": args.model, "mode": manifest["mode"]},
            "source": "web", "mode": manifest["mode"], "prompt_hash": manifest["prompt_hash"],
            "prompt_changed_since_export": problem, "system_prompts": prompts.systems(task, "direct", manifest["show_ranges"]),
            "export_dir": str(d), "exported": manifest.get("created", ""), "reply_files": [p.name for p in paths],
            "import_problems": problems, "config": str(args.config or CONFIGS[args.task]),
            "created": datetime.datetime.now().isoformat(timespec="seconds")}
    parts = [args.task, manifest["template"]] + ([] if manifest["show_ranges"] else ["noranges"]) + \
            ["web", slug(args.model)] + (["batch"] if manifest["mode"] == "batch" else [])
    out = Path(args.out) if args.out else ROOT / "data/translations" / ("_".join(parts) + ".json")
    save_translations(meta, entries, out)
    for e in entries:
        print_summary(e, task)
    write_summary(entries, out.with_suffix(".csv"), task)
    print(f"wrote {out} and {out.with_suffix('.csv').name}")


def write_summary(entries: list[dict], path: Path, task) -> list[dict]:
    rows = [summarize(e, task) for e in entries]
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
    web = ap.add_argument_group("web chat UI instead of the API")
    web.add_argument("--export-web", nargs="?", const="", default=None, metavar="DIR",
                     help="write the prompts as Markdown (default DIR: data/web/<task>_<template>[_noranges]_<mode>)")
    web.add_argument("--web-mode", default="per_instruction", choices=MODES,
                     help="per_instruction: one prompt per fresh chat; batch: all instructions in one prompt")
    web.add_argument("--import-web", default=None, metavar="DIR",
                     help="read the replies of an export (DIR/replies/*.md, one file per sample); needs --model")
    web.add_argument("--replies", nargs="+", default=None, help="reply files instead of DIR/replies/*.md")
    web.add_argument("--force", action="store_true",
                     help="import although the prompts changed since the export / export over other replies")
    args = ap.parse_args()
    if args.export_web is not None and args.import_web is not None:
        sys.exit("--export-web and --import-web are separate steps")

    cfg = load_config(args.config or ROOT / CONFIGS[args.task])
    task = make_task(args.task, cfg)
    with open(args.instructions or ROOT / f"data/instructions/{args.task}.yaml") as f:
        items = yaml.safe_load(f)["instructions"]
    if args.import_web is not None:
        return run_import(args, task, items)
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        missing = keep - {it["id"] for it in items}
        if missing:
            sys.exit(f"unknown instruction ids: {sorted(missing)}")
        items = [it for it in items if it["id"] in keep]
    if args.export_web is not None:
        return run_export(args, task, items)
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
        print_summary(entries[-1], task)
        save_translations(meta, entries, out)  # after every instruction, so an interrupted run keeps what it has
    write_summary(entries, out.with_suffix(".csv"), task)
    print(f"wrote {out} and {out.with_suffix('.csv').name}")


if __name__ == "__main__":
    main()
