"""Controller comparison and horizon sweep on task B (Panda opens a drawer).

Controllers, all with the same samples per control step:
  goal only        drawer_opening only (the minimal reward for "open the drawer")
  L2R              + palm_to_handle (what the L2R template writes)
  staged shaping   goal only + hand-written stage logic in the planner (rloc/eval/drawer.py, staged_shaping)
  V + goal only    goal only + learned terminal value (ours)
  V + L2R          L2R + learned terminal value
The long-horizon reference is "goal only" / "L2R" at large H.

Episodes run on the "real" model (2 ms, all collisions); the MPC plans on the
planner model.  The episodes depend only on the config's seed, so separate
jobs see the same episodes.  Besides success, every row reports how much of
the drawer's travel happened while the hand held the handle
(grasped_travel_frac): a drawer hooked or pushed open scores low there.

--seed replaces the config's eval.seed: it draws a new set of start states
(generator seed + 500) and sets the MPPI seed of every controller (seed + 1).
Runs with the same --seed, --episodes and model see the same episodes, so they
pair episode by episode (scripts/pair_open_runs.py).

Outputs (--out, default results/open_compare/): horizon_sweep.csv (one row per
controller and H), episodes.csv (one row per episode: success, handle held,
drawer opened), runs.pt (rows and episodes, used by --merge), horizon_sweep.png

Usage:
  python scripts/compare_open.py [--horizons 1,3,5] [--controllers "goal only,V + goal only"]
  python scripts/compare_open.py --controllers "goal only,L2R,staged shaping" --out results/open_compare/parts/baselines
  python scripts/compare_open.py --merge results/open_compare/parts/* --out results/open_compare
  python scripts/compare_open.py --seed 1 --episodes 64 --horizons 3,5,10 --ckpt results/open_value_s1/checkpoints/value_open_r40.pt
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

from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded, time_per_step
from rloc.eval.drawer import (MPC_CONTROLLERS, load_open_value, make_open_controller, make_open_envs,
                              open_controller_psi, run_open_episodes)
from rloc.runtime import atomic_save, setup_threads

CONTROLLERS = MPC_CONTROLLERS
COLORS = {"goal only": "tab:gray", "L2R": "tab:orange", "staged shaping": "tab:green",
          "V + goal only": "tab:blue", "V + L2R": "tab:purple"}


def write_csv(rows: list[dict], path: Path) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))  # rows of older runs may lack later columns
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def plot(rows: list[dict], out: Path, dt: float) -> None:
    names = [c for c in CONTROLLERS if any(r["controller"] == c for r in rows)]
    horizons = sorted({r["H"] for r in rows})
    panels = (("success_rate", "success rate", (-0.05, 1.05)),
              ("grasped_travel_frac", "travel with the handle held", (-0.05, 1.05)),
              ("ms_per_step", "ms per control step (one episode)", None))
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for name in names:
        r = sorted((x for x in rows if x["controller"] == name), key=lambda x: x["H"])
        for a, (key, _, _) in zip(ax, panels):
            a.plot([x["H"] for x in r], [x[key] for x in r], "o-", color=COLORS[name], label=name)
    for a, (_, label, lim) in zip(ax, panels):
        a.set_xscale("log")
        a.set_xticks(horizons)
        a.set_xticklabels([str(h) for h in horizons])
        a.set(xlabel=f"horizon H (steps of {dt * 1e3:.0f} ms)", ylabel=label)
        if lim:
            a.set_ylim(*lim)
    ax[0].set_title("task B: open the drawer")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "horizon_sweep.png", dpi=120)
    plt.close(fig)


def episode_rows(st, name: str, H: int, seed: int, ckpt: str) -> list[dict]:
    """One row per episode of a run, for paired comparisons across controllers and value seeds."""
    return [{"controller": name, "H": H, "seed": seed, "episode": i, "success": int(st.success[i]),
             "grasped": int(st.grasped[i]), "opened": int(st.opened[i]),
             "final_open_cm": round(100 * st.final_open[i].item(), 2), "ckpt": ckpt}
            for i in range(len(st.success))]


def save_runs(rows: list[dict], episodes: list[dict], out: Path) -> None:
    write_csv(rows, out / "horizon_sweep.csv")
    if episodes:
        write_csv(episodes, out / "episodes.csv")
    atomic_save({"rows": rows, "episodes": episodes}, out / "runs.pt")


def merge(dirs: list[str], out: Path, dt: float) -> None:
    rows, episodes = [], []
    for d in dirs:
        f = Path(d) / "runs.pt"
        if not f.exists():
            print(f"skipping {d}: no runs.pt")
            continue
        run = torch.load(f, weights_only=False)
        rows += run["rows"]
        episodes += run.get("episodes", [])  # runs.pt written before episodes.csv existed has none
    if not rows:
        sys.exit("nothing to merge")
    save_runs(rows, episodes, out)
    plot(rows, out, dt)
    print(f"merged {len(rows)} rows ({len(episodes)} episodes) from {len(dirs)} dirs into {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/panda_drawer_open.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results/open_compare"))
    ap.add_argument("--ckpt", default=None, help="value checkpoint (default: compare.value_ckpt)")
    ap.add_argument("--require-grasp", action=argparse.BooleanOptionalAction, default=None,
                    help="success also needs the handle held (default: env.require_grasp in the config)")
    ap.add_argument("--horizons", default=None, help="comma-separated, overrides compare.horizons")
    ap.add_argument("--controllers", default=",".join(CONTROLLERS), help="comma-separated subset")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="overrides eval.seed: new start states and MPPI seed (same --seed = paired episodes)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: the job's allocation)")
    ap.add_argument("--merge", nargs="+", default=None, metavar="DIR",
                    help="combine the runs.pt of earlier (partial) runs into --out and plot; runs nothing")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cc = cfg["compare"]
    out = maybe_mkdir(args.out)
    if args.merge:
        merge(args.merge, out, cfg["env"]["dt"])
        return

    threads = setup_threads(args.threads)
    horizons = [int(h) for h in args.horizons.split(",")] if args.horizons else cc["horizons"]
    names = [c.strip() for c in args.controllers.split(",")]
    unknown = set(names) - set(CONTROLLERS)
    if unknown:
        sys.exit(f"unknown controllers {sorted(unknown)}; choose from {CONTROLLERS}")
    n_ep = args.episodes or cc["num_episodes"]
    if args.require_grasp is not None:
        cfg.setdefault("env", {})["require_grasp"] = args.require_grasp
    if args.seed is not None:
        cfg["eval"]["seed"] = args.seed
    seed = cfg["eval"]["seed"]
    plan, real, reward = make_open_envs(cfg, n_threads=threads)

    net = None
    if any(n.startswith("V") for n in names):
        ckpt = Path(args.ckpt or cc["value_ckpt"])
        ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
        if not ckpt.exists():
            sys.exit(f"{ckpt} not found: train it with  python scripts/train_value_open.py")
        net = load_open_value(ckpt, plan, reward)

    x0 = real.sample_start_states(n_ep, seeded(seed + 500))
    rows, episodes = [], []
    for H in horizons:
        for name in names:
            t0 = time.perf_counter()
            psi = open_controller_psi(cfg, reward, name, n_ep)

            def controller():
                return make_open_controller(cfg, plan, reward, name, H, net=net, knot_spacing=cc["knot_spacing"])

            st = run_open_episodes(real, reward, controller(), x0, psi, cc["max_steps"])
            ms = 1e3 * time_per_step(controller(), real, x0, psi, cc["timing_steps"])
            s = st.summary(real.dt)
            ckpt_name = str(args.ckpt or cc["value_ckpt"]) if name.startswith("V") else ""
            rows.append({"controller": name, "H": H, **s, "ms_per_step": ms, "threads": threads,
                         "ckpt": ckpt_name, "seed": seed, "episodes": n_ep})
            episodes += episode_rows(st, name, H, seed, ckpt_name)
            print(f"H={H:3d} {name:15s} success {s['success_rate']:.2f}  held {s['grasped_rate']:.2f}  "
                  f"opened {s['opened_rate']:.2f}  held travel {s['grasped_travel_frac']:.2f}  "
                  f"open {s['median_final_open_cm']:4.1f} cm  {ms:6.1f} ms/step  ({time.perf_counter() - t0:.0f}s)",
                  flush=True)
            # written after every run, so a job that hits its time limit keeps what it finished
            save_runs(rows, episodes, out)

    plot(rows, out, real.dt)
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
