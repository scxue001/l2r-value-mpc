"""Task C translations on three levels: API validity, value compatibility, semantic fidelity.

Reads translation files of scripts/translate.py --task place (rloc/llm/fidelity.py
has the definitions).  False acceptances (ok rewards for instructions the reward
cannot express) are split into flagged and silent ones by hand annotation:

  1. python scripts/place_fidelity.py --translations data/translations/place_*.json \\
         --write-template data/annotations/place_flags.yaml
     lists every ok reply to an unsupported instruction, from all files, shuffled,
     without model or file names.  Fill in  flagged: true / false  (the rule is at
     the top of the file).
  2. python scripts/place_fidelity.py --translations data/translations/place_*.json \\
         --annotations data/annotations/place_flags.yaml
     writes results/place_fidelity/{samples,instructions,overall}.csv.  Without
     --annotations, or with entries left at null, silent acceptance is not reported.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json

import yaml

from rloc.eval.common import ROOT
from rloc.llm.fidelity import RULE, annotation_template, overall, score


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--translations", nargs="+", required=True, type=Path)
    ap.add_argument("--write-template", type=Path, default=None, help="write the annotation file and exit")
    ap.add_argument("--annotations", type=Path, default=None, help="a filled-in annotation file")
    ap.add_argument("--out", type=Path, default=ROOT / "results/place_fidelity")
    ap.add_argument("--seed", type=int, default=0, help="shuffle of the annotation template")
    args = ap.parse_args()

    files = {}
    for p in args.translations:
        tr = json.loads(p.read_text())
        if tr["meta"]["task"] != "place":
            sys.exit(f"{p} is for task {tr['meta']['task']!r}, not 'place'")
        files[p.name] = tr["entries"]

    if args.write_template:
        if args.write_template.exists():
            sys.exit(f"{args.write_template} exists; annotations are not overwritten")
        entries = annotation_template(files, args.seed)
        args.write_template.parent.mkdir(parents=True, exist_ok=True)
        with open(args.write_template, "w") as f:
            # no file names: they hold the model and the condition, which the annotator should not see
            f.write(f"# Rule: {RULE}\n# {len(entries)} replies from {len(files)} translation file(s), shuffled\n")
            yaml.safe_dump({"entries": entries}, f, sort_keys=False, allow_unicode=True, width=110)
        print(f"{len(entries)} replies to annotate -> {args.write_template}")
        return

    annotations = {}
    if args.annotations:
        for e in yaml.safe_load(args.annotations.read_text())["entries"]:
            if e.get("flagged") not in (True, False, None):
                sys.exit(f"{args.annotations}: flagged must be true, false or null (key {e['key']})")
            annotations[e["key"]] = e.get("flagged")
    samples, table = score(files, annotations)
    summary = overall(table)
    write_csv(samples, args.out / "samples.csv")
    write_csv(table, args.out / "instructions.csv")
    write_csv(summary, args.out / "overall.csv")
    for r in summary:
        fmt = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"{r['file']}: usable {fmt(r['usable_rate'])}  false acceptance {fmt(r['false_acceptance_rate'])} "
              f"(silent {fmt(r['silent_acceptance_rate'])}, flagged {fmt(r['flagged_acceptance_rate'])}, "
              f"{r['unannotated']} not annotated)  caught {fmt(r['caught_rate'])}")


if __name__ == "__main__":
    main()
