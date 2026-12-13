"""Paired comparison of task-A runs (compare_push.py), episode by episode.

Reads every episodes.csv below the given folders (for instance the parts/ of
hpc/eval_push_seeds.sbatch).  A cell is (set, controller, H, value); the value
is named by its training seed, read from the checkpoint path: s0 for
checkpoints/value_push*.pt, s<k> for results/push_value_s<k>/....  Cells of
one set pair when they ran with the same --seed and number of episodes: they
then start from the same states with the same targets.

Prints, per set (held-out, unseen), three markdown tables:
  * every cell: successes with a 95% Wilson interval, block moved, median final error;
  * every value cell against each --ref cell (default: every cell without a value at
    the same H): episodes only one side solved (+a / -b) and the exact two-sided
    McNemar p-value on them;
  * per "V + ..." controller and H with more than one value seed: each seed's
    successes, their mean over seeds, and every pair of seeds against each other.

  python scripts/pair_push_runs.py results/push_seeds/parts
  python scripts/pair_push_runs.py results/push_seeds/parts --ref "push-point@10" "goal only@10"
  python scripts/pair_push_runs.py results/push_seeds/parts --plot results/push_seeds/seeds.png

Only the standard library, except --plot (matplotlib): it runs anywhere the CSV files are.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import csv
import re
import statistics

from pair_open_runs import mcnemar_p, parse_ref, wilson

COLORS = {"goal only": "tab:gray", "L2R": "tab:orange", "push-point": "tab:green",
          "V + goal only": "tab:blue", "V + L2R": "tab:purple"}
MARKERS = {"": "o", "s0": "o", "s1": "s", "s2": "^"}


def value_label(ckpt: str) -> str:
    """Training seed of a value checkpoint, as s<k>; '' for controllers without a value."""
    if not ckpt:
        return ""
    m = re.search(r"push_value_s(\d+)", ckpt)
    return f"s{m.group(1)}" if m else "s0"


def cell_name(controller: str, H: int, value: str) -> str:
    return f"{controller}@{H}" + (f" [{value}]" if value else "")


def load(folders: list[str]) -> dict[str, dict[tuple, dict]]:
    """{set: {(controller, H, value): {"seed", "episodes": {i: row}}}} from every episodes.csv below folders."""
    sets: dict[str, dict[tuple, dict]] = {}
    files = sorted({f for d in folders for f in Path(d).rglob("episodes.csv")})
    if not files:
        sys.exit(f"no episodes.csv below {folders}")
    for f in files:
        with open(f, newline="") as fh:
            for row in csv.DictReader(fh):
                key = (row["controller"], int(row["H"]), value_label(row.get("ckpt", "")))
                cells = sets.setdefault(row["set"], {})
                cell = cells.setdefault(key, {"seed": row["seed"], "episodes": {}, "files": set()})
                if cell["seed"] != row["seed"]:
                    sys.exit(f"{row['set']} {cell_name(*key)} ran with seeds {cell['seed']} and {row['seed']}; "
                             "pass the folders of one --seed at a time")
                i = int(row["episode"])
                if i in cell["episodes"]:
                    if cell["episodes"][i] == row:
                        continue
                    sys.exit(f"{row['set']} {cell_name(*key)} episode {i} differs between {f} "
                             f"and {sorted(cell['files'])}")
                cell["episodes"][i] = row
                cell["files"].add(str(f))
    return sets


def plot(sets: dict[str, dict[tuple, dict]], path: Path, dt_ms: float = 40.0) -> None:
    """Success against H, one panel per set, one line per (controller, value seed), with 95% Wilson intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted(sets, key=lambda s: s != "held-out")
    fig, axs = plt.subplots(1, len(names), figsize=(6.5 * len(names), 3.8), squeeze=False)
    for ax, set_name in zip(axs[0], names):
        cells = sets[set_name]
        lines = sorted({(c, v) for c, _, v in cells}, key=lambda k: (bool(k[1]), k[0].lower(), k[1]))
        horizons = sorted({h for _, h, _ in cells})
        for j, (controller, value) in enumerate(lines):
            hs = [h for h in horizons if (controller, h, value) in cells]
            rate, lo, hi = [], [], []
            for h in hs:
                eps = cells[(controller, h, value)]["episodes"].values()
                k, n = sum(int(r["success"]) for r in eps), len(eps)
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
        n = sorted({len(c["episodes"]) for c in cells.values()})
        ax.set(xlabel=f"horizon H (steps of {dt_ms:.0f} ms)", ylabel="success rate (95% interval)",
               ylim=(-0.05, 1.05),
               title=f"task A, {set_name} targets: three value seeds, {'/'.join(map(str, n))} episodes per point")
        ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def report(set_name: str, cells: dict[tuple, dict], refs: list[str] | None) -> None:
    order = sorted(cells, key=lambda k: (k[1], bool(k[2]), k[0].lower(), k[2]))  # per H: baselines, then values
    seeds = {c["seed"] for c in cells.values()}
    if len(seeds) > 1:
        sys.exit(f"{set_name}: cells ran with different --seed values {sorted(seeds)}; they do not pair")
    sizes = sorted({len(c["episodes"]) for c in cells.values()})
    print(f"## {set_name} targets: {len(cells)} cells, seed {seeds.pop()}, episodes per cell {sizes}\n")

    def outcome(key) -> dict[int, int]:
        return {i: int(r["success"]) for i, r in cells[key]["episodes"].items()}

    print("| cell | success | 95% CI | block moved | median final error (cm) |")
    print("|---|---:|---:|---:|---:|")
    for key in order:
        eps = list(cells[key]["episodes"].values())
        n = len(eps)
        k = sum(int(r["success"]) for r in eps)
        lo, hi = wilson(k, n)
        moved = sum(int(r["moved"]) for r in eps)
        err = statistics.median(float(r["final_err_cm"]) for r in eps)
        print(f"| {cell_name(*key)} | {k}/{n} | {100 * lo:.0f}–{100 * hi:.0f}% | {moved}/{n} | {err:.1f} |")

    value_cells = [k for k in order if k[2]]
    if not value_cells:
        print()
        return
    if refs is None:
        pairs = [(v, b) for v in value_cells for b in order if not b[2] and b[1] == v[1]]
    else:
        ref_keys = [parse_ref(r) for r in refs]
        missing = [cell_name(*r) for r in ref_keys if r not in cells]
        if missing:
            sys.exit(f"{set_name}: --ref cells not found: {missing}; found {[cell_name(*k) for k in order]}")
        pairs = [(v, r) for v in value_cells for r in ref_keys]

    print("\n| value cell | against | success | only value / only other | McNemar p |")
    print("|---|---|---:|---:|---:|")
    for v, r in pairs:
        a, b = outcome(v), outcome(r)
        if a.keys() != b.keys():
            print(f"| {cell_name(*v)} | {cell_name(*r)} | – | episodes differ, not paired | – |")
            continue
        only_v = sum(1 for i in a if a[i] and not b[i])
        only_r = sum(1 for i in a if b[i] and not a[i])
        print(f"| {cell_name(*v)} | {cell_name(*r)} | {sum(a.values())} vs {sum(b.values())} "
              f"| +{only_v} / −{only_r} | {mcnemar_p(only_v, only_r):.3g} |")
    print()
    seed_table(cells, outcome)


def seed_table(cells: dict[tuple, dict], outcome) -> None:
    """Each value seed's successes, their mean, and the seeds paired against each other (McNemar)."""
    groups: dict[tuple, list[str]] = {}
    for c, h, v in cells:
        if v:
            groups.setdefault((c, h), []).append(v)
    groups = {k: sorted(v) for k, v in groups.items() if len(v) > 1}
    if not groups:
        return
    print("| controller@H | successes per value seed | mean over seeds | seed pairs: a vs b (+only a / −only b), McNemar p |")
    print("|---|---|---:|---|")
    for (c, h), seeds in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0].lower())):
        out = {v: outcome((c, h, v)) for v in seeds}
        n = len(next(iter(out.values())))
        ks = [sum(o.values()) for o in out.values()]
        per = ", ".join(f"{v} {k}/{n}" for v, k in zip(seeds, ks))
        mean = sum(ks) / len(ks)
        pairs = []
        for i, a in enumerate(seeds):
            for b in seeds[i + 1:]:
                x, y = out[a], out[b]
                if x.keys() != y.keys():
                    pairs.append(f"{a} vs {b}: not paired")
                    continue
                pa = sum(1 for e in x if x[e] and not y[e])
                pb = sum(1 for e in x if y[e] and not x[e])
                pairs.append(f"{a} vs {b}: +{pa} / −{pb}, p = {mcnemar_p(pa, pb):.3g}")
        print(f"| {c}@{h} | {per} | {mean:.1f}/{n} ({mean / n:.0%}) | {'; '.join(pairs)} |")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+", help="folders searched for episodes.csv")
    ap.add_argument("--ref", nargs="*", default=None,
                    help="cells every value cell is compared with, e.g. 'push-point@10' 'goal only@10' "
                         "(default: every cell without a value at the same H)")
    ap.add_argument("--plot", type=Path, default=None, help="also save success against H as this image")
    args = ap.parse_args()

    sets = load(args.folders)
    if args.plot:
        plot(sets, args.plot)
    for set_name in sorted(sets, key=lambda s: s != "held-out"):
        report(set_name, sets[set_name], args.ref)


if __name__ == "__main__":
    main()
