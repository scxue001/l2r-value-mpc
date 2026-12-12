"""Paired comparison of task-B runs with LLM-written rewards (compare_open_llm.py).

Reads results/open_llm/oracle/ (oracle and V + oracle) and every other folder
below results/open_llm/ (LLM and V + LLM for one translation file).  All cells
ran with the same --seed and number of episodes, so episode i of one cell
starts from the same state as episode i of any other.

Instructions that get the same reward (the same intended opening and the same
modal LLM reading) give identical episodes, so only the first of them is
counted: the pairs are over distinct rewards, not instructions.

For every translation file and H it prints, on --metric (on_target or success):
  * V + LLM against V + oracle;
  * LLM against V + LLM, over all distinct rewards and over those with the palm term;
as "a/n vs b/n (+only first / -only second, exact McNemar p)".

With --palm0 DIR (the diagnostic run of hpc/compare_open_llm.sbatch, same
sub-folders), it also compares "V(palm 0) + LLM" (the value fed psi with the
palm weight at 0) with V + LLM and LLM, over the rewards with the palm term.

  python scripts/pair_open_llm.py
  python scripts/pair_open_llm.py --metric success
  python scripts/pair_open_llm.py --palm0 results/open_llm_palm0

Only the standard library: it runs anywhere the CSV files are.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pair_open_runs import mcnemar_p  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(folder: Path):
    res = {(r["instruction"], int(r["H"]), r["controller"]): r for r in csv.DictReader(open(folder / "results.csv"))}
    ep: dict = defaultdict(dict)
    for r in csv.DictReader(open(folder / "episodes.csv")):
        ep[(r["instruction"], int(r["H"]), r["controller"])][int(r["episode"])] = r
    return res, ep


def compare(a, b, ep_a, ep_b, instructions, H, metric) -> str:
    won = lost = na = nb = n = 0
    for i in instructions:
        for e, ra in ep_a[(i, H, a)].items():
            x, y = int(ra[metric]), int(ep_b[(i, H, b)][e][metric])
            n, na, nb = n + 1, na + x, nb + y
            won += x and not y
            lost += y and not x
    if n == 0:
        return "-"
    return f"{na}/{n} vs {nb}/{n} (+{won}/-{lost}, p={mcnemar_p(won, lost):.2g})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default=str(ROOT / "results/open_llm"))
    ap.add_argument("--metric", default="on_target", choices=["on_target", "success", "grasped"])
    ap.add_argument("--palm0", default=None, help="folder of the V(palm 0) + LLM run")
    args = ap.parse_args()
    base = Path(args.dir)
    _, oracle_ep = load(base / "oracle")
    for folder in sorted(p for p in base.iterdir() if p.is_dir() and p.name != "oracle"):
        res, ep = load(folder)
        horizons = sorted({k[1] for k in res})
        seen, distinct = set(), []
        for i in sorted({k[0] for k in res}):
            r = res[(i, horizons[0], "LLM")]
            key = (r["truth_fraction"], json.dumps(json.loads(r["reading"]), sort_keys=True))
            if key not in seen:
                seen.add(key)
                distinct.append(i)
        palm = [i for i in distinct if "palm_to_handle" in json.loads(res[(i, horizons[0], "LLM")]["reading"])["weights"]]
        print(f"\n{folder.name}: {len(distinct)} distinct rewards, {len(palm)} with the palm term ({', '.join(palm) or 'none'})")
        for H in horizons:
            line = (f"  H={H:<3d} V + LLM vs V + oracle {compare('V + LLM', 'V + oracle', ep, oracle_ep, distinct, H, args.metric)}"
                    f" | LLM vs V + LLM {compare('LLM', 'V + LLM', ep, ep, distinct, H, args.metric)}")
            if palm and len(palm) < len(distinct):
                line += f" | palm term only: {compare('LLM', 'V + LLM', ep, ep, palm, H, args.metric)}"
            print(line)
        extra = Path(args.palm0) / folder.name if args.palm0 else None
        if extra and (extra / "episodes.csv").exists() and palm:
            _, ep0 = load(extra)
            ep.update(ep0)
            for H in horizons:
                print(f"  H={H:<3d} palm term only: V(palm 0) + LLM vs V + LLM "
                      f"{compare('V(palm 0) + LLM', 'V + LLM', ep, ep, palm, H, args.metric)}"
                      f" | vs LLM {compare('V(palm 0) + LLM', 'LLM', ep, ep, palm, H, args.metric)}")


if __name__ == "__main__":
    main()
