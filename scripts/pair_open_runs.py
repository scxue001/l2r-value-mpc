"""Paired comparison of task-B runs (compare_open.py), episode by episode.

Reads every episodes.csv below the given folders (for instance the parts/ of
hpc/eval_open_seeds.sbatch).  A cell is (controller, H, value); the value is
named by its training seed, read from the checkpoint path: s0 for
checkpoints/value_open*.pt, s<k> for results/open_value_s<k>/....  Cells pair
when they ran with the same --seed and number of episodes: they then start
from the same states, so episode i of one cell is episode i of the other.

Prints two markdown tables:
  * every cell: successes with a 95% Wilson interval, handle held, mean final opening;
  * every value cell against each --ref cell: episodes only one side solved
    (+a / -b) and the exact two-sided McNemar p-value on them.

  python scripts/pair_open_runs.py results/open_seeds/parts
  python scripts/pair_open_runs.py results/open_seeds/parts --ref "goal only@3" "goal only@10" "L2R@3"
  python scripts/pair_open_runs.py results/open_seeds/parts --metric grasped
  python scripts/pair_open_runs.py results/open_seeds/parts --plot results/open_seeds/seeds.png

Only the standard library, except --plot (matplotlib): it runs anywhere the CSV files are.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from collections import defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval of k successes in n trials."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test: b and c are the episodes only one side solved."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def value_label(ckpt: str) -> str:
    """Training seed of a value checkpoint, as s<k>; '' for controllers without a value."""
    if not ckpt:
        return ""
    m = re.search(r"open_value_s(\d+)", ckpt)
    return f"s{m.group(1)}" if m else "s0"


def cell_name(controller: str, H: int, value: str) -> str:
    return f"{controller}@{H}" + (f" [{value}]" if value else "")


def load(folders: list[str]) -> dict[tuple, dict]:
    """{(controller, H, value): {"seed", "episodes": {i: row}}} from every episodes.csv below folders."""
    cells: dict[tuple, dict] = {}
    files = sorted({f for d in folders for f in Path(d).rglob("episodes.csv")})
    if not files:
        sys.exit(f"no episodes.csv below {folders}")
    for f in files:
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["controller"], int(row["H"]), value_label(row.get("ckpt", "")))
                cell = cells.setdefault(key, {"seed": row["seed"], "episodes": {}, "files": set()})
                if cell["seed"] != row["seed"]:
                    sys.exit(f"{cell_name(*key)} ran with seeds {cell['seed']} and {row['seed']}; "
                             "pass the folders of one --seed at a time")
                i = int(row["episode"])
                if i in cell["episodes"]:
                    if cell["episodes"][i] == row:  # the same cell run twice with the same seed: identical, keep one
                        continue
                    sys.exit(f"{cell_name(*key)} episode {i} differs between {f} and {sorted(cell['files'])}")
                cell["episodes"][i] = row
                cell["files"].add(str(f))
    return cells


def parse_ref(text: str) -> tuple[str, int, str]:
    """'goal only@10' or 'V + L2R@5 [s1]' -> (controller, H, value)."""
    m = re.fullmatch(r"\s*(.+?)@(\d+)\s*(?:\[(s\d+)\])?\s*", text)
    if not m:
        sys.exit(f"--ref {text!r}: expected 'controller@H' or 'controller@H [s<k>]'")
    return m.group(1), int(m.group(2)), m.group(3) or ""


# the colours of compare_open.py's horizon sweep
COLORS = {"goal only": "tab:gray", "L2R": "tab:orange", "staged shaping": "tab:green",
          "V + goal only": "tab:blue", "V + L2R": "tab:purple"}
MARKERS = {"": "o", "s0": "o", "s1": "s", "s2": "^"}


def plot(cells: dict[tuple, dict], metric: str, path: Path, dt_ms: float = 40.0) -> None:
    """Metric against H for every cell, one line per value seed, with 95% Wilson intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = sorted({(c, v) for c, _, v in cells}, key=lambda k: (bool(k[1]), k[0].lower(), k[1]))
    horizons = sorted({h for _, h, _ in cells})
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for j, (controller, value) in enumerate(lines):
        hs = [h for h in horizons if (controller, h, value) in cells]
        rate, lo, hi = [], [], []
        for h in hs:
            eps = cells[(controller, h, value)]["episodes"].values()
            k, n = sum(int(r[metric]) for r in eps), len(eps)
            a, b = wilson(k, n)
            rate.append(k / n), lo.append(k / n - a), hi.append(b - k / n)
        shift = [h * 1.035 ** (j - len(lines) / 2) for h in hs]  # spread overlapping points
        ax.errorbar(shift, rate, yerr=[lo, hi], fmt=MARKERS.get(value, "o") + "-", ms=4, lw=1.2, capsize=2,
                    color=COLORS.get(controller), alpha=1.0 if not value else 0.8,
                    label=controller + (f" (value seed {value[1:]})" if value else ""))
    ax.set_xscale("log")
    ax.set_xticks(horizons)
    ax.set_xticklabels([str(h) for h in horizons])
    ax.minorticks_off()
    ax.set(xlabel=f"horizon H (steps of {dt_ms:.0f} ms)", ylabel=f"{metric} rate (95% interval)", ylim=(-0.05, 1.05))
    n = sorted({len(c["episodes"]) for c in cells.values()})
    ax.set_title(f"task B: three training seeds of the value, {'/'.join(map(str, n))} episodes per point")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+", help="folders searched for episodes.csv")
    ap.add_argument("--ref", nargs="*", default=None,
                    help="cells every value cell is compared with, e.g. 'goal only@3' 'L2R@10' "
                         "(default: every cell without a value at the same H)")
    ap.add_argument("--metric", default="success", choices=("success", "grasped", "opened"),
                    help="per-episode outcome to count (default: success)")
    ap.add_argument("--plot", type=Path, default=None, help="also save the metric against H as this image")
    args = ap.parse_args()

    cells = load(args.folders)
    if args.plot:
        plot(cells, args.metric, args.plot)
    order = sorted(cells, key=lambda k: (k[1], bool(k[2]), k[0].lower(), k[2]))  # per H: baselines, then values
    sizes = {len(c["episodes"]) for c in cells.values()}
    seeds = {c["seed"] for c in cells.values()}
    if len(seeds) > 1:
        sys.exit(f"cells ran with different --seed values {sorted(seeds)}; they do not pair")
    print(f"{len(cells)} cells, start seed {seeds.pop()}, episodes per cell {sorted(sizes)}\n")

    def outcome(key) -> dict[int, int]:
        return {i: int(r[args.metric]) for i, r in cells[key]["episodes"].items()}

    print(f"| cell | {args.metric} | 95% CI | handle held | mean final opening (cm) |")
    print("|---|---:|---:|---:|---:|")
    for key in order:
        eps = cells[key]["episodes"].values()
        n = len(eps)
        k = sum(int(r[args.metric]) for r in eps)
        lo, hi = wilson(k, n)
        held = sum(int(r["grasped"]) for r in eps)
        open_cm = sum(float(r["final_open_cm"]) for r in eps) / n
        print(f"| {cell_name(*key)} | {k}/{n} | {100 * lo:.0f}–{100 * hi:.0f}% | {held}/{n} | {open_cm:.1f} |")

    value_cells = [k for k in order if k[2]]
    if not value_cells:
        return
    if args.ref is None:
        pairs = [(v, b) for v in value_cells for b in order if not b[2] and b[1] == v[1]]
    else:
        refs = [parse_ref(r) for r in args.ref]
        missing = [cell_name(*r) for r in refs if r not in cells]
        if missing:
            sys.exit(f"--ref cells not found: {missing}; found {[cell_name(*k) for k in order]}")
        pairs = [(v, r) for v in value_cells for r in refs]

    print(f"\n| value cell | against | {args.metric} | only value / only other | McNemar p |")
    print("|---|---|---:|---:|---:|")
    for v, r in pairs:
        a, b = outcome(v), outcome(r)
        if a.keys() != b.keys():
            print(f"| {cell_name(*v)} | {cell_name(*r)} | – | episodes differ, not paired | – |")
            continue
        only_v = sum(1 for i in a if a[i] and not b[i])
        only_r = sum(1 for i in a if b[i] and not a[i])
        p = mcnemar_p(only_v, only_r)
        print(f"| {cell_name(*v)} | {cell_name(*r)} | {sum(a.values())} vs {sum(b.values())} "
              f"| +{only_v} / −{only_r} | {p:.3g} |")


if __name__ == "__main__":
    main()
