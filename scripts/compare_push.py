"""Controller comparison and horizon sweep on task A (Panda pushes a block).

Controllers, all with the same samples per control step:
  goal only        psi_goal: block_to_target only (the minimal reward)
  L2R              psi_L2R: palm_to_block + block_to_target (what the L2R template writes)
  push-point       psi_goal + hand-written HW4 push-point shaping (planner only)
  V + goal only    psi_goal + learned terminal value (ours)
  V + L2R          psi_L2R + learned terminal value
The long-horizon reference is "goal only" / "L2R" at large H.

Episodes run on the "real" model (2 ms, all collisions); the MPC plans on the
planner model.  Test sets: "unseen" targets (training distribution, never
used in training) for the sweep, and the held-out target region at the
horizons in --heldout-horizons.  The episodes depend only on the config's
seed, so separate jobs see the same episodes.

Outputs (--out, default results/push_compare/): horizon_sweep.csv, runs.pt
(rows + palm/block paths, used by --merge), horizon_sweep.png, paths_H5.png, paths_H20.png

Usage:
  python scripts/compare_push.py [--horizons 1,3,5] [--controllers "goal only,V + goal only"]
  # split over jobs (e.g. a SLURM array), then combine:
  python scripts/compare_push.py --controllers L2R --out results/push_compare/parts/L2R
  python scripts/compare_push.py --merge results/push_compare/parts/* --out results/push_compare
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from rloc.core.mppi import MPPI, MPCController, MPPIConfig
from rloc.eval.arm import load_push_value, make_push_envs, make_push_psi, run_push_episodes
from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded, time_per_step
from rloc.runtime import atomic_save, setup_threads

CONTROLLERS = ["goal only", "L2R", "push-point", "V + goal only", "V + L2R"]
COLORS = {"goal only": "tab:gray", "L2R": "tab:orange", "push-point": "tab:green",
          "V + goal only": "tab:blue", "V + L2R": "tab:purple"}


def knots_for(H: int, spacing: int):
    return None if H <= spacing else -(-H // spacing) + 1


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(rows: list[dict], paths: dict, starts: dict, out: Path, dt: float) -> None:
    """horizon_sweep.png (unseen targets) and paths_H{H}.png (palm/block paths at H = 5 and 20, if run)."""
    names = [c for c in CONTROLLERS if any(r["controller"] == c for r in rows)]
    horizons = sorted({r["H"] for r in rows if r["set"] == "unseen"})
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for name in names:
        r = sorted((x for x in rows if x["set"] == "unseen" and x["controller"] == name), key=lambda x: x["H"])
        ax[0].plot([x["H"] for x in r], [x["success_rate"] for x in r], "o-", color=COLORS[name], label=name)
        ax[1].plot([x["H"] for x in r], [x["ms_per_step"] for x in r], "o-", color=COLORS[name], label=name)
    for a in ax:
        a.set_xscale("log")
        a.set_xticks(horizons)
        a.set_xticklabels([str(h) for h in horizons])
        a.set_xlabel(f"horizon H (steps of {dt * 1e3:.0f} ms)")
    ax[0].set(ylabel="success rate", ylim=(-0.05, 1.05), title="task A, unseen targets")
    ax[1].set(ylabel="ms per control step", title="computation (one episode)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "horizon_sweep.png", dpi=120)
    plt.close(fig)

    for Hp in [h for h in (5, 20) if h in horizons] or horizons[:1]:
        plot_paths(rows, paths, starts, names, Hp, out / f"paths_H{Hp}.png")


def plot_paths(rows: list[dict], paths: dict, starts: dict, names: list[str], Hp: int, path: Path) -> None:
    block0, targets = starts["unseen"]
    fig, axs = plt.subplots(1, len(names), figsize=(3.3 * len(names), 3.6), sharex=True, sharey=True, squeeze=False)
    for a, name in zip(axs[0], names):
        tr = paths.get(("unseen", name, Hp))
        if tr is None:
            continue
        a.add_patch(plt.Rectangle((0.30, -0.45), 0.6, 0.9, color="0.9", zorder=0))
        for i in range(len(tr)):
            a.plot(tr[i, :, 0], tr[i, :, 1], color="tab:blue", lw=0.6, alpha=0.6)
            a.plot(tr[i, :, 3], tr[i, :, 4], color="tab:red", lw=1.2)
        a.scatter(targets[:, 0], targets[:, 1], marker="x", color="tab:green", zorder=3)
        a.scatter(block0[:, 0], block0[:, 1], s=12, color="tab:red", zorder=3)
        sr = [r["success_rate"] for r in rows if r["set"] == "unseen" and r["controller"] == name and r["H"] == Hp]
        a.set_title(f"{name}  ({sr[0]:.0%})", fontsize=9)
        a.set_aspect("equal")
        a.set_xlim(0.3, 0.85)
        a.set_ylim(-0.4, 0.4)
    fig.suptitle(f"H = {Hp}: palm (blue) and block (red) paths, targets (x)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def merge(dirs: list[str], out: Path, dt: float) -> None:
    rows, paths, starts = [], {}, None
    for d in dirs:
        f = Path(d) / "runs.pt"
        if not f.exists():
            print(f"skipping {d}: no runs.pt")
            continue
        r = torch.load(f, weights_only=False)
        rows += r["rows"]
        paths.update(r["paths"])
        starts = starts or r["starts"]
    if not rows:
        sys.exit("nothing to merge")
    write_csv(rows, out / "horizon_sweep.csv")
    atomic_save({"rows": rows, "paths": paths, "starts": starts}, out / "runs.pt")
    plot(rows, paths, starts, out, dt)
    print(f"merged {len(rows)} rows from {len(dirs)} dirs into {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/panda_push.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results/push_compare"))
    ap.add_argument("--ckpt", default=None, help="value checkpoint (default: compare.value_ckpt)")
    ap.add_argument("--horizons", default=None, help="comma-separated, overrides compare.horizons")
    ap.add_argument("--controllers", default=",".join(CONTROLLERS), help="comma-separated subset")
    ap.add_argument("--heldout-horizons", default="5", help="horizons also run on the held-out region")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: the job's allocation)")
    ap.add_argument("--merge", nargs="+", default=None, metavar="DIR",
                    help="combine the runs.pt of earlier (partial) runs into --out and plot; runs nothing")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cc, m = cfg["compare"], cfg["mppi"]
    out = maybe_mkdir(args.out)
    if args.merge:
        merge(args.merge, out, cfg["env"]["dt"])
        return

    threads = setup_threads(args.threads)
    horizons = [int(h) for h in args.horizons.split(",")] if args.horizons else cc["horizons"]
    held_h = [int(h) for h in args.heldout_horizons.split(",") if h]
    names = [c.strip() for c in args.controllers.split(",")]
    unknown = set(names) - set(CONTROLLERS)
    if unknown:
        sys.exit(f"unknown controllers {sorted(unknown)}; choose from {CONTROLLERS}")
    n_ep = args.episodes or cc["num_episodes"]
    plan, real, reward = make_push_envs(cfg, n_threads=threads)

    net = None
    if any(n.startswith("V") for n in names):
        ckpt = Path(args.ckpt or cc["value_ckpt"])
        ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
        if not ckpt.exists():
            sys.exit(f"{ckpt} not found: train it with  python scripts/train_value_push.py")
        net = load_push_value(ckpt, plan, reward)

    g = seeded(cfg["eval"]["seed"] + 500)
    hb = cfg["value"]["holdout_box"]
    sets = {"unseen": real.sample_episodes(n_ep, g, exclude=hb),
            "held-out": real.sample_episodes(n_ep, g, region=hb)}
    starts = {k: (x0[:, plan.sl_box_pos][:, :2], t) for k, (x0, t) in sets.items()}

    def controller(name, H):
        spec = MPPIConfig(horizon=H, num_samples=m["num_samples"], num_iters=m["num_iters"],
                          noise_sigma=m["noise_sigma"], temperature=m["temperature"], update=m["update"],
                          num_knots=knots_for(H, cc["knot_spacing"]))
        stage = lambda x, u, p: reward.stage_cost(plan, x, u, p)  # noqa: E731
        if name == "push-point":
            w = cfg["reward"]["push_point_weight"]
            stage = lambda x, u, p: (reward.stage_cost(plan, x, u, p)  # noqa: E731
                                     + plan.push_point_shaping(x, plan.target_from_psi(reward, p)[..., :2], w))
        term = (lambda x, p: net(x, p)) if name.startswith("V") else None
        return MPCController(MPPI(plan.step, stage, plan.u_low, plan.u_high, spec, terminal_cost_fn=term,
                                  generator=seeded(cfg["eval"]["seed"] + 1)))

    def psi_for(name, targets):
        key = "l2r" if name.endswith("L2R") else "goal_only"
        return make_push_psi(plan, reward, targets, cfg["reward"][key])

    rows, paths = [], {}
    for set_name, (x0, targets) in sets.items():
        for H in (horizons if set_name == "unseen" else held_h):
            for name in names:
                t0 = time.perf_counter()
                psi = psi_for(name, targets)
                st = run_push_episodes(real, reward, controller(name, H), x0, psi, cc["max_steps"])
                ms = 1e3 * time_per_step(controller(name, H), real, x0, psi, cfg["eval"]["timing_steps"])
                s = st.summary(real.dt)
                rows.append({"set": set_name, "controller": name, "H": H, **s, "ms_per_step": ms,
                             "threads": threads})
                paths[(set_name, name, H)] = torch.cat([st.traj[..., plan.sl_palm], st.traj[..., plan.sl_box_pos]], -1)
                print(f"{set_name:8s} H={H:3d} {name:14s} success {s['success_rate']:.2f}  moved "
                      f"{s['moved_rate']:.2f}  err {s['median_final_err_cm']:5.1f} cm  t_succ "
                      f"{s['mean_time_success']:4.1f} s  {ms:6.1f} ms/step  ({time.perf_counter() - t0:.0f}s)",
                      flush=True)
                # written after every run, so a job that hits its time limit keeps what it finished
                write_csv(rows, out / "horizon_sweep.csv")
                atomic_save({"rows": rows, "paths": paths, "starts": starts}, out / "runs.pt")

    plot(rows, paths, starts, out, real.dt)
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
