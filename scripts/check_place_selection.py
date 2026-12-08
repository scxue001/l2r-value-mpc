"""Check task-C selection runs against r35, paired on the same seed-900 starts.

Finds every ``selection_seed900_*.csv`` under the given directories (with the ``.episodes.csv`` and
``.manifest.json`` that eval_place_snapshots.py writes next to it), e.g. the outputs of
hpc/train_place_v2.sbatch in results/place_v2.  For each candidate and each "V + ..." controller at
--horizon it prints the successes with a 95% Wilson interval, and the paired change against the
baseline on the same start states: episodes won and lost, and the exact two-sided McNemar p-value.

Training folders (with history.csv) also get a check line: rounds done, the last loss, the last
5-round check, the features / regularizers / demo starts actually used, and which snapshots
(--rounds) still have no selection run.

Usage: python scripts/check_place_selection.py results/place_v2
       [--baseline results/place_hpc/selection.csv --baseline-round 35 --horizon 10]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from merge_place_compare import wilson

CONTROLLERS = ("V + L2R", "V + goal only")


def mcnemar_p(won: int, lost: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = won + lost
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(won, lost) + 1)) / 2**n)


def load(path: Path, horizon: int, round_: int | None = None) -> dict:
    """{controller: {"n": episodes, "k": successes, "row": summary, "ok": {episode_id: success}}}."""
    out = {}
    eps = path.with_suffix(".episodes.csv")
    if not eps.is_file():
        sys.exit(f"{path}: no {eps.name} next to it")
    keep = (lambda r: int(r["H"]) == horizon and (round_ is None or int(r["round"]) == round_))
    for r in csv.DictReader(path.open()):
        if keep(r):
            out[r["controller"]] = {"row": r, "ok": {}}
    for e in csv.DictReader(eps.open()):
        if keep(e) and e["controller"] in out:
            out[e["controller"]]["ok"][e["episode_id"]] = e["success"] == "True"
    for c in out.values():
        c["n"], c["k"] = len(c["ok"]), sum(c["ok"].values())
    return out


def planner(path: Path) -> str:
    m = path.with_suffix(".manifest.json")
    if not m.is_file():
        return "?"
    man = json.loads(m.read_text())["manifest"]
    parts = [f"{k}={v:g}" for k, v in (man.get("regularizers") or {}).items()]
    if man.get("value_kappa") is not None:
        parts.append(f"kappa={man['value_kappa']:g}")
    return ", ".join(parts) or "-"


def cell(c: dict | None, base: dict | None) -> tuple[str, str]:
    if c is None:
        return "-", "-"
    lo, hi = wilson(c["k"], c["n"])
    s = f"{c['k']}/{c['n']} [{100 * lo:.0f}-{100 * hi:.0f}%]"
    if base is None:
        return s, "-"
    if set(c["ok"]) != set(base["ok"]):
        return s, "different starts"
    won = sum(c["ok"][i] and not base["ok"][i] for i in c["ok"])
    lost = sum(base["ok"][i] and not c["ok"][i] for i in c["ok"])
    return s, f"+{won} / -{lost}, p = {mcnemar_p(won, lost):.2f}"


def check_training(root: Path, rounds: list[int]) -> str:
    hist = list(csv.DictReader((root / "history.csv").open()))
    done = max((int(r["iteration"]) for r in hist), default=0)
    loss = [float(r["loss"]) for r in hist if r.get("loss")]
    bad = any(not math.isfinite(x) for x in loss)
    evals = [r for r in hist if r.get("success")]
    cfg = json.loads((root / "training_config.json").read_text()) if (root / "training_config.json").is_file() else {}
    c = cfg.get("config", {})
    setup = [c.get("value", {}).get("features", "place_v1")]
    setup += [f"{k}={v:g}" for k, v in (c.get("regularizers") or {}).items()]
    if cfg.get("demo_starts"):
        setup.append(f"demo starts {cfg['demo_starts']['frac']:g} x {len(cfg['demo_starts']['phases'])} phases")
    line = f"{root.name}: {done} rounds, loss {loss[-1]:.4f}" if loss else f"{root.name}: {done} rounds"
    if bad:
        line += ", NON-FINITE LOSS"
    if evals:
        e = evals[-1]
        line += (f"; check r{e['iteration']} (8 ep., H=5): success {float(e['success']):.2f}, "
                 f"lifted {float(e['lifted']):.2f}, demo corr {float(e['demo_corr']):.3f}")
    missing = [r for r in rounds if not (root / f"selection_seed900_r{r}.csv").is_file()]
    if missing:
        line += f"; no selection yet for r{', r'.join(map(str, missing))}"
    return line + f"  [{', '.join(setup)}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="directories (searched recursively) or summary CSVs")
    ap.add_argument("--baseline", type=Path, default=Path("results/place_hpc/selection.csv"))
    ap.add_argument("--baseline-round", type=int, default=35)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--rounds", type=int, nargs="*", default=[25, 30, 35, 40], help="snapshots each arm should have")
    args = ap.parse_args()

    files, arms = [], []
    for p in args.inputs:
        if p.is_file():
            files.append(p)
            continue
        files += [f for f in p.rglob("selection_seed900_*.csv") if not f.name.endswith(".episodes.csv")]
        arms += [h.parent for h in p.rglob("history.csv")]
    base = load(args.baseline, args.horizon, args.baseline_round) if args.baseline.is_file() else {}
    if not base:
        print(f"no baseline (round {args.baseline_round}, H = {args.horizon}) in {args.baseline}: no paired test")

    if arms:
        print("Training:")
        for root in sorted(set(arms)):
            print("  " + check_training(root, args.rounds))
        print()

    rows = []
    for f in sorted(set(files)):
        runs = load(f, args.horizon)
        if not runs:
            continue
        label = f"{f.parent.name} {f.stem.removeprefix('selection_seed900_')}"
        rows.append((label, planner(f), runs))
    rows.sort(key=lambda r: tuple(-r[2][c]["k"] if c in r[2] else 1 for c in CONTROLLERS))

    head = "| candidate | planner | " + " | ".join(f"{c} | vs r{args.baseline_round}" for c in CONTROLLERS) + " |"
    print(f"Selection, seed 900, H = {args.horizon} (sorted by {CONTROLLERS[0]}):\n")
    print(head)
    print("|---" * (2 + 2 * len(CONTROLLERS)) + "|")
    if base:
        print(f"| r{args.baseline_round} (baseline) | - | "
              + " | ".join(f"{cell(base.get(c), None)[0]} | -" for c in CONTROLLERS) + " |")
    for label, plan, runs in rows:
        cells = [cell(runs.get(c), base.get(c)) for c in CONTROLLERS]
        print(f"| {label} | {plan} | " + " | ".join(f"{s} | {d}" for s, d in cells) + " |")
    if not rows:
        print("(no selection_seed900_*.csv found)")


if __name__ == "__main__":
    main()
