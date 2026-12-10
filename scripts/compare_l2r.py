"""L2R-style reward on the key-door toy, with and without the learned value.

Controllers (rloc/eval/keydoor_l2r.py), all with 256 samples and 1 iteration
per control step:
  goal only, L2R, V + goal only, V + L2R, exact V + L2R
psi_L2R = goal + Distance(point, switch) with switch weight l2r.ratio * goal
weight (L2R's default: every term the same weight).  The learned value is one
network per training seed (scripts/train_value_l2r.py); V rows are reported
per seed.  Test goals: the "unseen goals" of train_value.py; costs stop at the
goal for every controller, and episodes report the task (goal-only) cost.

1. Horizon sweep at the L2R default ratio, every controller.
2. Ratio sweep: L2R, V + L2R and exact V + L2R at l2r.ratios x l2r.ratio_horizons.
3. Paired comparisons on the shared episodes (exact McNemar):
   V + L2R at H = 5 against L2R at every horizon, and against V + goal only at H = 5.

Outputs (results/keydoor_l2r/): horizon_sweep.csv, ratio_sweep.csv, pairs.csv,
episodes.pt (per-episode success), horizon_sweep.png, ratio_sweep.png, paths_H5.png

Usage: python scripts/compare_l2r.py [--horizons 3,5,10] [--seeds 0,1,2] [--no-ratio-sweep]
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv

import matplotlib.pyplot as plt
import torch

from rloc.core.value_net import ValueNet
from rloc.envs.keydoor2d import KeyDoor2D
from rloc.envs.keydoor2d_dp import GridSpec, OracleTerminal, solve_oracles
from rloc.eval.common import ROOT, load_config, maybe_mkdir, run_episodes, seeded, time_per_step
from rloc.eval.keydoor_l2r import (L2R_CONTROLLERS, knots_for, l2r_controller, l2r_test_sets, make_l2r, mcnemar_p,
                                   with_ratio)
from rloc.eval.plots import draw_keydoor, plot_trajectories

COLORS = {"goal only": "tab:gray", "L2R": "tab:orange", "V + goal only": "tab:blue", "V + L2R": "tab:purple",
          "exact V + L2R": "k"}
PAIR_H = 5


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/keydoor.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results/keydoor_l2r"))
    ap.add_argument("--horizons", default=None, help="comma-separated, overrides l2r.horizons")
    ap.add_argument("--seeds", default=None, help="comma-separated value seeds, overrides l2r.seeds")
    ap.add_argument("--episodes", type=int, default=None, help="overrides l2r.num_episodes")
    ap.add_argument("--test-set", default=None, help="unseen_goals | held_out_region (default l2r.test_set)")
    ap.add_argument("--no-ratio-sweep", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    lc, ev = cfg["l2r"], cfg["eval"]
    out = maybe_mkdir(args.out)
    env, l2r = make_l2r(cfg)
    horizons = [int(h) for h in args.horizons.split(",")] if args.horizons else lc["horizons"]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else lc["seeds"]
    n = args.episodes or lc["num_episodes"]
    ratio = lc["ratio"]

    values = {}
    for s in seeds:
        ckpt = ROOT / lc["ckpt"].format(seed=s)
        if not ckpt.exists():
            sys.exit(f"{ckpt} not found: train it with  python scripts/train_value_l2r.py --seed {s}")
        values[s] = ValueNet.from_checkpoint(torch.load(ckpt))

    psis = l2r_test_sets(cfg, env, l2r, cfg["value"]["seed"])[args.test_set or lc["test_set"]]
    idx = torch.arange(n) % len(psis)
    psi = psis[idx]  # task psi (switch weight 0)
    x0 = env.sample_start_states(n, seeded(ev["seed"]))
    grid = GridSpec(cfg["dp"]["grid_h"], cfg["dp"]["actions_per_axis"])
    oracles = {}

    def oracle(r):
        if r not in oracles:
            grids = solve_oracles(env, l2r, with_ratio(l2r, psis, r), grid)
            oracles[r] = (OracleTerminal([grids[i] for i in idx.tolist()]), OracleTerminal([grids[0]]))
        return oracles[r]

    episodes, rows, paths = {}, [], {}

    def run(name, H, r, seed=None, timing=True):
        value = values[seed] if seed is not None else None
        orc, orc1 = oracle(r) if name.startswith("exact") else (None, None)
        ctrl = l2r_controller(name, env, l2r, cfg, H, psi, r, value=value, oracle=orc)
        st = run_episodes(env, l2r, ctrl, x0, psi, ev["max_steps"])
        s = st.summary()
        s["stages"] = s["switch_rate"] + s["success_rate"]
        s["ms_per_step"] = float("nan")
        if timing:
            c1 = l2r_controller(name, env, l2r, cfg, H, psi, r, value=value, oracle=orc1)
            s["ms_per_step"] = 1e3 * time_per_step(c1, env, x0, psi, ev["timing_steps"])
        key = (name, H, r, seed)
        episodes[key] = st.success.clone()
        row = {"controller": name, "seed": "" if seed is None else seed, "horizon": H,
               "knots": knots_for(H, lc["knot_spacing"]) or H, "ratio": 0.0 if name.endswith("goal only") else r, **s}
        print(f"H={H:3d} ratio={row['ratio']:<4g} {name:14s} seed={row['seed']!s:2s} success {s['success_rate']:.2f}  "
              f"switch {s['switch_rate']:.2f}  steps {s['mean_steps_success']:.1f}  cost {s['mean_cost']:.2f}  "
              f"{s['ms_per_step']:.2f} ms/step", flush=True)
        return row, st

    # 1. horizon sweep at the default ratio
    for H in horizons:
        for name in L2R_CONTROLLERS:
            for seed in (seeds if name.startswith("V + ") else [None]):
                row, st = run(name, H, ratio, seed, timing=seed in (None, seeds[0]))
                rows.append(row)
                if H == PAIR_H and seed in (None, seeds[0]):
                    paths[name] = st
    write_csv(out / "horizon_sweep.csv", rows)

    # 2. ratio sweep
    ratio_rows = []
    if not args.no_ratio_sweep:
        for r in lc["ratios"]:
            for H in lc["ratio_horizons"]:
                for name in ("L2R", "V + L2R", "exact V + L2R"):
                    for seed in (seeds if name.startswith("V + ") else [None]):
                        key = (name, H, r, seed)
                        if key in episodes:  # already run in the horizon sweep
                            ratio_rows.append(next(x for x in rows if (x["controller"], x["horizon"], x["ratio"],
                                                                         x["seed"]) == (name, H, r, "" if seed is None
                                                                                        else seed)))
                            continue
                        ratio_rows.append(run(name, H, r, seed, timing=False)[0])
        write_csv(out / "ratio_sweep.csv", ratio_rows)

    # 3. paired comparisons
    pair_rows = []

    def pair(a_key, b_key):
        a, b = episodes[a_key], episodes[b_key]
        wins, losses = int((a & ~b).sum()), int((~a & b).sum())
        pair_rows.append({"a": f"{a_key[0]}@{a_key[1]}", "a_seed": "" if a_key[3] is None else a_key[3],
                          "b": f"{b_key[0]}@{b_key[1]}", "b_seed": "" if b_key[3] is None else b_key[3],
                          "ratio": ratio, "a_success": int(a.sum()), "b_success": int(b.sum()), "episodes": n,
                          "a_only": wins, "b_only": losses, "p_mcnemar": mcnemar_p(wins, losses)})

    if PAIR_H in horizons:
        for s in seeds:
            for H in horizons:
                pair(("V + L2R", PAIR_H, ratio, s), ("L2R", H, ratio, None))
            pair(("V + L2R", PAIR_H, ratio, s), ("V + goal only", PAIR_H, ratio, s))
            pair(("V + L2R", PAIR_H, ratio, s), ("exact V + L2R", PAIR_H, ratio, None))
        write_csv(out / "pairs.csv", pair_rows)
    torch.save({f"{k[0]}|{k[1]}|{k[2]}|{k[3]}": v for k, v in episodes.items()}, out / "episodes.pt")

    print("shortest horizon with success >= 0.9:")
    for name in L2R_CONTROLLERS:
        for seed in (seeds if name.startswith("V + ") else [None]):
            ok = [x["horizon"] for x in rows if x["controller"] == name and x["seed"] == ("" if seed is None else seed)
                  and x["success_rate"] >= 0.9]
            print(f"  {name:14s} seed={'' if seed is None else seed!s:2s} {min(ok) if ok else 'none'}")

    # ------------------------------------------------------------------ #
    # figures
    # ------------------------------------------------------------------ #
    def by_h(name, metric, src):
        """mean, min, max over seeds per horizon."""
        hs = sorted({x["horizon"] for x in src if x["controller"] == name})
        vals = [[x[metric] for x in src if x["controller"] == name and x["horizon"] == h] for h in hs]
        return hs, [sum(v) / len(v) for v in vals], [min(v) for v in vals], [max(v) for v in vals]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for name in L2R_CONTROLLERS:
        for ax, metric in zip(axes, ["success_rate", "stages", "ms_per_step"]):
            src = [x for x in rows if not (metric == "ms_per_step" and x["ms_per_step"] != x["ms_per_step"])]
            hs, mean, lo, hi = by_h(name, metric, src)
            ax.plot(hs, mean, color=COLORS[name], marker="o", ms=4, label=name,
                    ls="--" if name.startswith("exact") else "-")
            if name.startswith("V + ") and len(seeds) > 1 and metric != "ms_per_step":
                ax.fill_between(hs, lo, hi, color=COLORS[name], alpha=0.15)
    for ax, lab in zip(axes, ["success rate", "stages completed (switch + goal, max 2)", "ms per control step"]):
        ax.set_xscale("log")
        ax.set_xticks(horizons)
        ax.set_xticklabels([str(h) for h in horizons])
        ax.set_xlabel("horizon H (steps of %.1f s)" % env.dt)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[0].set_ylim(-0.05, 1.05)
    axes[1].set_ylim(-0.05, 2.05)
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"switch weight = {ratio:g} x goal weight; V: mean and range over {len(seeds)} seeds",
                      fontsize=9)
    fig.savefig(out / "horizon_sweep.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    if ratio_rows:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
        for ax, name in zip(axes, ("L2R", "V + L2R", "exact V + L2R")):
            for H, c in zip(lc["ratio_horizons"], plt.cm.viridis(torch.linspace(0, 0.9, len(lc["ratio_horizons"])))):
                rs = lc["ratios"]
                ys = [[x["success_rate"] for x in ratio_rows if x["controller"] == name and x["horizon"] == H
                       and x["ratio"] == r] for r in rs]
                ax.plot(rs, [sum(y) / len(y) for y in ys], "o-", color=c, ms=4, label=f"H = {H}")
            ax.set_xscale("log")
            ax.set_xticks(lc["ratios"])
            ax.set_xticklabels([f"{r:g}" for r in lc["ratios"]])
            ax.set_xlabel("switch weight / goal weight")
            ax.set_title(name + (" (mean over seeds)" if name == "V + L2R" else ""), fontsize=10)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("success rate")
        axes[0].set_ylim(-0.05, 1.05)
        axes[0].legend(fontsize=8)
        fig.savefig(out / "ratio_sweep.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    if paths:
        goals = KeyDoor2D.goal_from_psi(l2r, psi)
        fig, axes = plt.subplots(1, len(paths), figsize=(4.2 * len(paths), 4.4), squeeze=False)
        for ax, (name, st) in zip(axes[0], paths.items()):
            draw_keydoor(ax, env)
            plot_trajectories(ax, st.traj[:12], st.success[:12], goals[:12])
            ax.set_title(f"{name}, H={PAIR_H}\n{st.success.float().mean():.0%} success (all {n})", fontsize=10)
        fig.savefig(out / f"paths_H{PAIR_H}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
    print(f"results written to {out}")


if __name__ == "__main__":
    main()
