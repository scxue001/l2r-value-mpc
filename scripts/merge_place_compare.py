"""Merge task-C comparison runs (compare_place.py outputs) into one table and the horizon-sweep figure.

Each input directory is searched (recursively) for ``*.manifest.json`` files written by
compare_place.py, e.g. the per-cell outputs of ``RLOC_COMPARE_MODE=cells hpc/compare_place.sbatch``.
Runs are merged only if they share the experiment: start states (episode ids), seeds, episodes,
step limit, fidelity, sampler settings, regularizers and value pessimism, and source code
(``--allow-source-mismatch`` relaxes the last one, e.g. for baselines run before a later commit).

The optional ``--timing`` CSV (scripts/time_place.py) adds ms per control step, measured one
episode at a time as for tasks A and B.

Outputs in --out: horizon_sweep.csv, horizon_sweep.episodes.csv, horizon_sweep.merge.json,
horizon_sweep.png; a summary table is printed.

Usage: python scripts/merge_place_compare.py results/place_compare/cells --out results/place_compare
       [--timing results/place_compare/timing.csv]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rloc.eval.place import PLACE_CONTROLLERS

COLORS = {"goal only": "tab:gray", "L2R": "tab:orange", "staged shaping": "tab:green",
          "V + goal only": "tab:blue", "V + L2R": "tab:purple", "scripted": "black"}
SHARED = ("mode", "seed", "controller_seed", "episodes", "max_steps", "fidelity", "planner_fidelity", "mppi",
          "knot_spacing", "regularizers", "value_kappa", "config_sha256")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load_runs(dirs: list[Path], allow_source_mismatch: bool) -> tuple[list[dict], list[dict], list[dict]]:
    files = sorted({p for d in dirs for p in ([d] if d.is_file() else d.rglob("*.manifest.json"))})
    if not files:
        sys.exit("no *.manifest.json found")
    ref, ref_ids, sources = None, None, []
    summaries, episodes, seen = [], [], {}
    for f in files:
        saved = json.loads(f.read_text())
        m = saved["manifest"]
        if m.get("mode") != "heldout":
            sys.exit(f"{f}: not a compare_place.py run (mode {m.get('mode')!r})")
        key = {k: m.get(k) for k in SHARED}
        if not allow_source_mismatch:
            key["source_sha256"] = m.get("source_sha256")
        if ref is None:
            ref = key
        elif key != ref:
            diff = sorted(k for k in key if key[k] != ref.get(k))
            sys.exit(f"{f}: experiment differs from {sources[0]['path']} in {diff}")
        sources.append({"path": str(f), "checkpoints": m.get("checkpoint_sha256", {})})
        for run in saved["results"].values():
            s = run["summary"]
            ids = [e["episode_id"] for e in run["episodes"]]
            if ref_ids is None:
                ref_ids = ids
            elif ids != ref_ids:
                sys.exit(f"{f}: start states differ from the other runs")
            cell = (s["controller"], s["H"])
            if cell in seen:
                if seen[cell] != s.get("ckpt"):
                    sys.exit(f"{f}: {cell} also in another run with a different checkpoint")
                continue  # the same cell twice (e.g. a resumed copy): keep the first
            seen[cell] = s.get("ckpt")
            summaries.append(s)
            episodes.extend(run["episodes"])
    return summaries, episodes, [{"shared": ref}, *sources]


def write_csv(rows: list[dict], path: Path) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def plot(rows: list[dict], out: Path, dt: float, timing: bool) -> None:
    names = [c for c in PLACE_CONTROLLERS if c != "scripted" and any(r["controller"] == c for r in rows)]
    horizons = sorted({r["H"] for r in rows if r["H"]})
    second = ("ms_per_step", "ms per control step", "computation (one episode)") if timing else \
        ("lifted_rate", "lifted rate", "block lifted at some point")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name in names:
        r = sorted((x for x in rows if x["controller"] == name), key=lambda x: x["H"])
        hs = [x["H"] for x in r]
        p = [x["success_rate"] for x in r]
        lo = [p_ - x["success_ci_low"] for p_, x in zip(p, r)]
        hi = [x["success_ci_high"] - p_ for p_, x in zip(p, r)]
        ax[0].errorbar(hs, p, yerr=[lo, hi], fmt="o-", color=COLORS[name], label=name, capsize=2, lw=1.2,
                       elinewidth=0.7, alpha=0.95)
        vals = [(x["H"], x.get(second[0])) for x in r if x.get(second[0]) not in (None, "")]
        if vals:
            ax[1].plot(*zip(*vals), "o-", color=COLORS[name], label=name)
    for x in rows:
        if x["controller"] == "scripted":
            ax[0].axhline(x["success_rate"], color="black", ls="--", lw=1, label="scripted")
    if timing:
        ax[1].axhline(1e3 * dt, color="red", ls=":", lw=1, label=f"control period ({1e3 * dt:.0f} ms)")
    for a in ax:
        a.set_xscale("log")
        a.minorticks_off()
        a.set_xticks(horizons)
        a.set_xticklabels([str(h) for h in horizons])
        a.set_xlabel(f"horizon H (steps of {dt * 1e3:.0f} ms)")
    n = rows[0]["episodes"]
    ax[0].set(ylabel="success rate", ylim=(-0.05, 1.05), title=f"task C, held-out starts ({n} episodes, 95% CI)")
    ax[1].set(ylabel=second[1], title=second[2])
    if not timing:
        ax[1].set_ylim(-0.05, 1.05)
    ax[0].legend(fontsize=8)
    if timing:
        ax[1].set_yscale("log")
        ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "horizon_sweep.png", dpi=120)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="directories (searched recursively) or manifest files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timing", type=Path, help="CSV with controller, H, ms_per_step (scripts/time_place.py)")
    ap.add_argument("--dt", type=float, default=0.04, help="control period [s] for the axis labels")
    ap.add_argument("--allow-source-mismatch", action="store_true")
    args = ap.parse_args()

    summaries, episodes, provenance = load_runs(args.inputs, args.allow_source_mismatch)
    timing = {}
    if args.timing:
        for r in csv.DictReader(args.timing.open()):
            timing[(r["controller"], int(r["H"]) if r["H"] else None)] = float(r["ms_per_step"])
    rows = []
    for s in summaries:
        n = s["episodes"]
        k = round(s["success_rate"] * n)
        lo, hi = wilson(k, n)
        row = {**s, "n_success": k, "success_ci_low": lo, "success_ci_high": hi}
        if timing:
            row["ms_per_step"] = timing.get((s["controller"], s["H"]))
        rows.append(row)
    order = {c: i for i, c in enumerate(PLACE_CONTROLLERS)}
    rows.sort(key=lambda r: (order.get(r["controller"], 99), r["H"] or 0))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "horizon_sweep.csv")
    write_csv(episodes, args.out / "horizon_sweep.episodes.csv")
    (args.out / "horizon_sweep.merge.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    plot(rows, args.out, args.dt, bool(timing))

    horizons = sorted({r["H"] for r in rows if r["H"]})
    names = list(dict.fromkeys(r["controller"] for r in rows))
    cell = {(r["controller"], r["H"]): r for r in rows}
    print("| controller | " + " | ".join(f"H={h}" for h in horizons) + " | shortest H >= 50% | >= 90% |")
    print("|---|" + "---|" * (len(horizons) + 2))
    for name in names:
        if name == "scripted":
            r = cell[(name, None)]
            print(f"| scripted | {r['n_success']}/{r['episodes']} (any H) |" + " |" * (len(horizons) + 1))
            continue
        line, first50, first90 = [], None, None
        for h in horizons:
            r = cell.get((name, h))
            if r is None:
                line.append("-")
                continue
            line.append(f"{r['n_success']}/{r['episodes']}")
            first50 = first50 or (h if r["success_rate"] >= 0.5 else None)
            first90 = first90 or (h if r["success_rate"] >= 0.9 else None)
        print(f"| {name} | " + " | ".join(line) + f" | {first50 or 'none'} | {first90 or 'none'} |")
    print(f"merged {len(rows)} runs ({len(episodes)} episodes) into {args.out}")


if __name__ == "__main__":
    main()
