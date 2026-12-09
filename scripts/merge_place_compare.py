"""Merge task-C comparison runs (compare_place.py outputs) into one table and the horizon-sweep figures.

Each input directory is searched (recursively) for ``*.manifest.json`` files written by
compare_place.py, e.g. the per-cell outputs of ``RLOC_COMPARE_MODE=cells hpc/compare_place.sbatch``.
Runs are merged only if they share the experiment: start states (episode ids), seeds, episodes,
step limit, fidelity, sampler settings, regularizers and value pessimism, and source code
(``--allow-source-mismatch`` relaxes the last one, e.g. for baselines run before a later commit).

The optional ``--timing`` CSV (scripts/time_place.py) adds ms per control step, measured one
episode at a time on one machine, as for tasks A and B.  With it the merge also answers the
same-compute question: for every "V + ..." cell, the best controller without a value whose step
takes no longer, paired on the same starts (exact McNemar), the best one at any compute, and the
best of each kind inside the control period.

Outputs in --out:
  horizon_sweep.csv, horizon_sweep.episodes.csv, horizon_sweep.merge.json, horizon_sweep.png
  stages.png                where each controller's episodes stopped, at the --stage-h horizons
  success_vs_compute.png    success against ms per step (with --timing)
  horizon_sweep_budget.csv  the same-compute table (with --timing)
The summary, stage and budget tables are printed as markdown.

Usage: python scripts/merge_place_compare.py results/place_final/cells --out results/place_final
       [--timing results/place_final/timing.csv] [--stage-h 3 10]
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
          "knot_spacing", "regularizers", "value_kappa", "starts", "drawer_open_init", "config_sha256")
# Furthest stage an episode reached, best first; the counts partition the episodes of a run.
STAGES = (("n_success", "placed"),
          ("n_in_drawer_without_success", "in drawer, not placed"),
          ("n_above_slot_without_reaching_drawer", "over the drawer, not in"),
          ("n_lifted_without_reaching_slot", "lifted, not over the drawer"),
          ("n_sustained_bilateral_contact_without_lift", "grasped, not lifted"),
          ("n_block_contact_without_sustained_bilateral_contact", "touched, not grasped"),
          ("n_no_block_contact", "never touched"))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def mcnemar_p(won: int, lost: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs."""
    n = won + lost
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(won, lost) + 1)) / 2**n)


def is_value(name: str) -> bool:
    return name.startswith("V + ")


def label(r: dict) -> str:
    return r["controller"] if r["H"] is None else f"{r['controller']} H={r['H']}"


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


def set_h_axis(a, horizons: list[int], dt: float) -> None:
    a.set_xscale("log")
    a.minorticks_off()
    a.set_xticks(horizons)
    a.set_xticklabels([str(h) for h in horizons])
    a.set_xlabel(f"horizon H (steps of {dt * 1e3:.0f} ms)")


def plot(rows: list[dict], out: Path, dt: float, timing: bool, what: str) -> None:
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
        set_h_axis(a, horizons, dt)
    n = rows[0]["episodes"]
    ax[0].set(ylabel="success rate", ylim=(-0.05, 1.05), title=f"task C, {what} ({n} episodes, 95% CI)")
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


def plot_compute(rows: list[dict], out: Path, dt: float, what: str) -> None:
    """Success against ms per control step: at any vertical line, every controller has the same budget."""
    fig, ax = plt.subplots(figsize=(5.0, 3.9))
    for name in (c for c in PLACE_CONTROLLERS if c != "scripted"):
        r = sorted((x for x in rows if x["controller"] == name and x.get("ms_per_step")), key=lambda x: x["H"])
        if not r:
            continue
        ms = [x["ms_per_step"] for x in r]
        p = [x["success_rate"] for x in r]
        err = [[p_ - x["success_ci_low"] for p_, x in zip(p, r)], [x["success_ci_high"] - p_ for p_, x in zip(p, r)]]
        ax.errorbar(ms, p, yerr=err, fmt="o", ls="-" if is_value(name) else "--", color=COLORS[name], label=name,
                    capsize=2, lw=1.2, elinewidth=0.7)
        if name == "V + L2R":  # one labelled line: the others overlap it, and H rises left to right on every line
            for x, m_, p_ in zip(r, ms, p):
                ax.annotate(f"H={x['H']}", (m_, p_), textcoords="offset points", xytext=(4, 5), fontsize=7,
                            color=COLORS[name])
    for x in rows:
        if x["controller"] == "scripted":
            ax.axhline(x["success_rate"], color="black", ls=":", lw=1, label="scripted (no planning)")
    ax.axvline(1e3 * dt, color="red", ls=":", lw=1, label=f"control period ({1e3 * dt:.0f} ms)")
    ax.set_xscale("log")
    ax.minorticks_off()
    lo, hi = ax.get_xlim()
    ticks = [t for t in (1, 2, 5, 10, 20, 40, 80, 160, 320, 640) if lo <= t <= hi]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set(xlabel="ms per control step (one episode)\non each line H = 1, 2, 3, 5, 10, 20, 40 from left to right",
           ylabel="success rate", ylim=(-0.05, 1.05))
    ax.set_title(f"task C: success at equal compute\n({what}, {rows[0]['episodes']} episodes)", fontsize=10)
    ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "success_vs_compute.png", dpi=200)
    plt.close(fig)


def plot_stages(rows: list[dict], out: Path, horizons: list[int], what: str) -> None:
    """Where the episodes stopped, one stacked bar per controller and panel per horizon."""
    colors = [plt.cm.RdYlGn(v) for v in (0.92, 0.78, 0.66, 0.5, 0.36, 0.22, 0.06)]
    fig, axes = plt.subplots(1, len(horizons), figsize=(1.2 + 2.6 * len(horizons), 2.9), squeeze=False)
    for k, (a, h) in enumerate(zip(axes[0], horizons)):
        cells = [r for c in PLACE_CONTROLLERS for r in rows if r["controller"] == c and r["H"] in (h, None)]
        names = [label(r) if r["H"] is None else r["controller"] for r in cells]
        left = [0] * len(cells)
        for (key, name), col in zip(STAGES, colors):
            v = [r.get(key, 0) for r in cells]
            a.barh(range(len(cells)), v, left=left, color=col, label=name, edgecolor="white", lw=0.5)
            left = [x + y for x, y in zip(left, v)]
        a.set_yticks(range(len(cells)))
        a.set_yticklabels(names if k == 0 else [])  # same controllers in every panel
        a.set_ylim(len(cells) - 0.5, -0.5)  # first controller on top
        a.set(xlabel="episodes", title=f"H = {h}", xlim=(0, max(left, default=1)))
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_, fontsize=7.5, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"task C: furthest stage reached ({what})", fontsize=10)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(out / "stages.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def budget_table(rows: list[dict], ok: dict, period_ms: float) -> list[dict]:
    """For each V cell: the best cell without a value at no more compute (ties: the one closest to the V
    cell's compute), and the best at any compute (ties: the cheapest)."""
    timed = [r for r in rows if r["controller"] != "scripted" and r.get("ms_per_step") is not None]
    base = [r for r in timed if not is_value(r["controller"])]
    out = []
    for v in (r for r in timed if is_value(r["controller"])):
        b = max((r for r in base if r["ms_per_step"] <= v["ms_per_step"]),
                key=lambda r: (r["n_success"], r["ms_per_step"]), default=None)
        a = max(base, key=lambda r: (r["n_success"], -r["ms_per_step"]), default=None)
        row = {"value_cell": label(v), "value_ms": v["ms_per_step"], "value_success": v["n_success"],
               "episodes": v["episodes"], "within_period": v["ms_per_step"] <= period_ms}
        if b is not None:
            mine, theirs = ok[(v["controller"], v["H"])], ok[(b["controller"], b["H"])]
            won = sum(mine[i] and not theirs[i] for i in mine)
            lost = sum(theirs[i] and not mine[i] for i in mine)
            row.update(same_budget_cell=label(b), same_budget_ms=b["ms_per_step"], same_budget_success=b["n_success"],
                       won=won, lost=lost, p=mcnemar_p(won, lost))
        if a is not None:
            row.update(any_budget_cell=label(a), any_budget_ms=a["ms_per_step"], any_budget_success=a["n_success"])
        out.append(row)
    return out


def print_stage_table(rows: list[dict], horizons: list[int]) -> None:
    for h in horizons:
        cells = [r for c in PLACE_CONTROLLERS for r in rows if r["controller"] == c and r["H"] in (h, None)]
        if not cells:
            continue
        print(f"\nFurthest stage reached, H = {h} (episodes):\n")
        print("| controller | " + " | ".join(name for _, name in STAGES) + " |")
        print("|---|" + "---|" * len(STAGES))
        for r in cells:
            print(f"| {label(r)} | " + " | ".join(str(r.get(k, "-")) for k, _ in STAGES) + " |")


def print_budget(table: list[dict], rows: list[dict], period_ms: float) -> None:
    if not table:
        return
    n = table[0]["episodes"]
    print("\nSame compute: each V cell against the best cell without a value whose step takes no longer\n")
    print("| V cell | ms/step | success | best without V at <= this ms/step | paired (V won / lost) "
          "| best without V at any ms/step |")
    print("|---|---|---|---|---|---|")
    for t in table:
        same = (f"{t['same_budget_cell']} ({t['same_budget_ms']:.0f} ms): {t['same_budget_success']}/{n}"
                if "same_budget_cell" in t else "none that fast")
        paired = f"+{t['won']} / -{t['lost']}, p = {t['p']:.3f}" if "won" in t else "-"
        anyb = (f"{t['any_budget_cell']} ({t['any_budget_ms']:.0f} ms): {t['any_budget_success']}/{n}"
                if "any_budget_cell" in t else "-")
        print(f"| {t['value_cell']} | {t['value_ms']:.0f} | {t['value_success']}/{n} | {same} | {paired} | {anyb} |")
    timed = [r for r in rows if r["controller"] != "scripted" and r.get("ms_per_step") is not None
             and r["ms_per_step"] <= period_ms]
    for kind, pick in (("with V", True), ("without V", False)):
        cs = [r for r in timed if is_value(r["controller"]) == pick]
        if cs:
            r = max(cs, key=lambda r: (r["n_success"], -r["ms_per_step"]))
            print(f"best {kind} within the {period_ms:.0f} ms control period: {label(r)} "
                  f"({r['ms_per_step']:.0f} ms) {r['n_success']}/{n}")
        else:
            print(f"best {kind} within the {period_ms:.0f} ms control period: none that fast")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path, help="directories (searched recursively) or manifest files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--timing", type=Path, help="CSV with controller, H, ms_per_step (scripts/time_place.py)")
    ap.add_argument("--dt", type=float, default=0.04, help="control period [s] for the axis labels")
    ap.add_argument("--stage-h", type=int, nargs="+", default=[10], help="horizons of the stage figure")
    ap.add_argument("--allow-source-mismatch", action="store_true")
    args = ap.parse_args()

    summaries, episodes, provenance = load_runs(args.inputs, args.allow_source_mismatch)
    timing = {}
    if args.timing:
        samples = provenance[0]["shared"]["mppi"]["num_samples"]
        for r in csv.DictReader(args.timing.open()):
            if r.get("num_samples") and int(r["num_samples"]) != samples:
                continue  # timed with another sample count (time_place.py --num-samples / --rollout-budget)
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
    ok = {}
    for e in episodes:
        ok.setdefault((e["controller"], e["H"]), {})[e["episode_id"]] = bool(e["success"])
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(rows, args.out / "horizon_sweep.csv")
    write_csv(episodes, args.out / "horizon_sweep.episodes.csv")
    (args.out / "horizon_sweep.merge.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    starts = provenance[0]["shared"].get("starts")
    what = "held-out starts"
    if starts:
        what = "starts where task B stopped" + {"hold": ", hand still on the handle", "let_go": ", after letting go",
                                                "home": ", after B lets go and returns home"}.get(starts.get("exit"), "")
    drawer = provenance[0]["shared"].get("drawer_open_init")
    if drawer is not None:
        what += f", drawer opened {100 * drawer:.1f} cm"
    if provenance[0]["shared"].get("seed") != 500:
        what += f", seed {provenance[0]['shared'].get('seed')}"
    plot(rows, args.out, args.dt, bool(timing), what)
    stage_h = [h for h in args.stage_h if any(r["H"] == h for r in rows)]
    if stage_h:
        plot_stages(rows, args.out, stage_h, what)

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
            ms = f" ({r['ms_per_step']:.0f} ms)" if r.get("ms_per_step") is not None else ""
            line.append(f"{r['n_success']}/{r['episodes']}{ms}")
            first50 = first50 or (h if r["success_rate"] >= 0.5 else None)
            first90 = first90 or (h if r["success_rate"] >= 0.9 else None)
        print(f"| {name} | " + " | ".join(line) + f" | {first50 or 'none'} | {first90 or 'none'} |")
    print_stage_table(rows, stage_h)
    if timing:
        missing = [label(r) for r in rows if r["controller"] != "scripted" and r.get("ms_per_step") is None]
        if missing:
            print(f"\nno timing for: {', '.join(missing)}")
        plot_compute(rows, args.out, args.dt, what)
        table = budget_table(rows, ok, 1e3 * args.dt)
        if table:
            write_csv(table, args.out / "horizon_sweep_budget.csv")
        print_budget(table, rows, 1e3 * args.dt)
    print(f"\nmerged {len(rows)} runs ({len(episodes)} episodes) into {args.out}")


if __name__ == "__main__":
    main()
