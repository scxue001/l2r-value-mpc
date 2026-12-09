"""Paired comparison of task-C runs (compare_place.py), episode by episode.

Two runs pair when their episodes place the block at the same positions and plan with the same MPPI
seed: the same start seed, the same number of episodes and the same controller seed.  The rest of
the start may differ (where task B left the arm, how far the drawer is open), which changes the
episode ids, so episodes pair by their index.  Each run is a folder; every
``horizon_sweep.manifest.json`` below it is read (a cells folder or a single compare run).  A cell
is (controller, H, MPPI samples).

  # every cell found in both runs, A against B (for instance own starts against task B's end states)
  python scripts/pair_place_runs.py results/place_final/cells results/place_handoff/cells

  # one cell of A against every cell of B (B may be A, to compare within one run)
  python scripts/pair_place_runs.py results/place_final/cells results/place_budget/cells --cell "V + L2R@5" \\
      --timing results/place_final/timing_latency.csv

Prints a markdown table: successes with 95% Wilson intervals, episodes placed only by one side, and
the exact two-sided McNemar p-value on those.  ``--timing`` CSVs (scripts/time_place.py) add ms per
control step, matched on controller, H and samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from merge_place_compare import mcnemar_p, wilson

from rloc.eval.place import PLACE_CONTROLLERS  # noqa: E402  (merge_place_compare puts the repo on the path)

PAIRING = ("seed", "controller_seed", "episodes", "max_steps", "fidelity")
DEFAULT_SAMPLES = 256


def load_run(folder: Path) -> tuple[dict, dict]:
    """({pairing key: value}, {(controller, H, samples): [success of episode 0, 1, ...]})."""
    files = sorted(folder.rglob("horizon_sweep.manifest.json"))
    if not files:
        sys.exit(f"{folder}: no horizon_sweep.manifest.json below it")
    ref, cells = None, {}
    for f in files:
        saved = json.loads(f.read_text())
        m = saved["manifest"]
        key = {k: m.get(k) for k in PAIRING}
        if ref is None:
            ref = key
        elif key != ref:
            diff = sorted(k for k in key if key[k] != ref[k])
            sys.exit(f"{f}: differs from the other runs in {folder} in {diff}")
        samples = m["mppi"]["num_samples"]
        for run in saved["results"].values():
            s = run["summary"]
            cell = (s["controller"], s["H"], None if s["H"] is None else samples)
            if cell in cells:
                sys.exit(f"{f}: {label(cell)} appears twice in {folder}")
            eps = sorted(run["episodes"], key=lambda e: int(e["episode_index"]))
            if [int(e["episode_index"]) for e in eps] != list(range(m["episodes"])):
                sys.exit(f"{f}: {label(cell)} does not have episodes 0..{m['episodes'] - 1}")
            cells[cell] = [bool(e["success"]) for e in eps]
    return ref, cells


def label(cell: tuple) -> str:
    name, H, samples = cell
    if H is None:
        return name
    return f"{name} H={H}" + ("" if samples == DEFAULT_SAMPLES else f" ({samples} samples)")


def order(cell: tuple) -> tuple:
    name, H, samples = cell
    rank = PLACE_CONTROLLERS.index(name) if name in PLACE_CONTROLLERS else 99
    return rank, H or 0, -(samples or 0)


def parse_cell(text: str) -> tuple[str, int, int]:
    """"V + L2R@5" or "L2R@10/128" -> (controller, H, samples)."""
    name, _, rest = text.rpartition("@")
    h, _, n = rest.partition("/")
    if not name or not h.isdigit() or (n and not n.isdigit()):
        raise argparse.ArgumentTypeError(f"cell {text!r}: write controller@H or controller@H/samples")
    return name.strip(), int(h), int(n) if n else DEFAULT_SAMPLES


def load_timing(paths: list[Path]) -> dict:
    ms = {}
    for path in paths:
        for r in csv.DictReader(path.open()):
            cell = (r["controller"], int(r["H"]), int(r.get("num_samples") or DEFAULT_SAMPLES))
            ms[cell] = float(r["ms_per_step"])
    return ms


def fmt(ok: list[bool]) -> str:
    k, n = sum(ok), len(ok)
    lo, hi = wilson(k, n)
    return f"{k}/{n} [{100 * lo:.0f}, {100 * hi:.0f}]%"


def paired(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    won = sum(x and not y for x, y in zip(a, b))
    lost = sum(y and not x for x, y in zip(a, b))
    return won, lost, mcnemar_p(won, lost)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", type=Path, help="run folder A")
    ap.add_argument("b", type=Path, help="run folder B (may be A with --cell)")
    ap.add_argument("--cell", type=parse_cell, help='a cell of A, "controller@H" or "controller@H/samples", '
                                                     "to compare against every cell of B")
    ap.add_argument("--names", nargs=2, default=None, metavar=("A", "B"), help="column names (default: folders)")
    ap.add_argument("--timing", type=Path, nargs="*", default=[], help="time_place.py CSVs for ms per step")
    args = ap.parse_args()

    key_a, cells_a = load_run(args.a)
    key_b, cells_b = load_run(args.b)
    if key_a != key_b:
        diff = sorted(k for k in key_a if key_a[k] != key_b[k])
        sys.exit(f"the runs do not pair: they differ in {diff} ({key_a} vs {key_b})")
    names = args.names or [str(args.a), str(args.b)]
    ms = load_timing(args.timing)

    def with_ms(cell: tuple) -> str:
        return label(cell) + (f", {ms[cell]:.0f} ms" if cell in ms else "")

    print(f"seed {key_a['seed']}, MPPI seed {key_a['controller_seed']}, {key_a['episodes']} episodes; "
          f"A = {names[0]}, B = {names[1]}\n")
    if args.cell is None:
        common = sorted(set(cells_a) & set(cells_b), key=order)
        if not common:
            sys.exit("no cell is in both runs")
        print(f"| cell | {names[0]} | {names[1]} | placed only in A / only in B | p |")
        print("|---|---:|---:|---:|---:|")
        total_a = total_b = 0
        for cell in common:
            won, lost, p = paired(cells_a[cell], cells_b[cell])
            total_a += sum(cells_a[cell])
            total_b += sum(cells_b[cell])
            print(f"| {with_ms(cell)} | {fmt(cells_a[cell])} | {fmt(cells_b[cell])} | {won} / {lost} | {p:.3f} |")
        print(f"| all {len(common)} cells | {total_a} | {total_b} | | |")
        for side, cells in (("A", cells_a), ("B", cells_b)):
            alone = sorted(set(cells) - set(common), key=order)
            if alone:
                print(f"\nonly in {side}: {', '.join(label(c) for c in alone)}")
        return

    ref = args.cell
    if ref not in cells_a:
        sys.exit(f"{label(ref)} is not in {args.a}; it has {', '.join(label(c) for c in sorted(cells_a, key=order))}")
    print(f"A cell: {with_ms(ref)}, {fmt(cells_a[ref])}\n")
    print(f"| B cell | {names[1]} | A cell placed only / B cell placed only | p |")
    print("|---|---:|---:|---:|")
    for cell in sorted(cells_b, key=order):
        if args.a.resolve() == args.b.resolve() and cell == ref:
            continue
        won, lost, p = paired(cells_a[ref], cells_b[cell])
        print(f"| {with_ms(cell)} | {fmt(cells_b[cell])} | +{won} / -{lost} | {p:.4f} |")


if __name__ == "__main__":
    main()
