"""Collect long-horizon demonstrations for task A (seed states for value iteration).

Runs the ``demos.controller`` (default: push-point shaping at H = 20, 94% in
the horizon sweep) on ``demos.episodes`` training episodes, on the planner
model, and stores every episode's states, controls, length and target.
train_value_push.py uses the successful ones (see rloc/core/demos.py).

Episodes are fixed by ``demos.seed`` and run in chunks of ``demos.chunk``;
the file is saved after every chunk and --resume skips finished chunks, so
the command can simply be run again after an interruption.

Output: demos.path (default checkpoints/push_demos.pt)

Usage: python scripts/collect_push_demos.py [--episodes N] [--threads N] [--resume]
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import time

import torch

from rloc.eval.arm import make_push_controller, make_push_envs, push_controller_psi, run_push_episodes
from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded
from rloc.runtime import atomic_save, setup_threads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/panda_push.yaml"))
    ap.add_argument("--out", default=None, help="output file (default: demos.path)")
    ap.add_argument("--episodes", type=int, default=None, help="overrides demos.episodes")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: the job's allocation)")
    ap.add_argument("--resume", action="store_true", help="keep the finished chunks of an existing output file")
    args = ap.parse_args()
    threads = setup_threads(args.threads)
    cfg = load_config(args.config)
    dc = cfg["demos"]
    n_ep = args.episodes or dc["episodes"]
    out = Path(args.out or dc["path"])
    out = out if out.is_absolute() else ROOT / out
    maybe_mkdir(out.parent)
    plan, _, reward = make_push_envs(cfg, n_threads=threads)

    x0, targets = plan.sample_episodes(n_ep, seeded(dc["seed"]), exclude=cfg["value"]["holdout_box"])
    T = dc["max_steps"]
    data = {"traj": torch.zeros(n_ep, T + 1, plan.nx), "ctrl": torch.zeros(n_ep, T, plan.nu),
            "length": torch.zeros(n_ep, dtype=torch.long), "success": torch.zeros(n_ep, dtype=torch.bool),
            "targets": targets, "done": torch.zeros(n_ep, dtype=torch.bool),
            "controller": dc["controller"], "horizon": dc["horizon"]}
    if args.resume and out.exists():
        old = torch.load(out, weights_only=False)
        if old["targets"].shape == targets.shape and torch.equal(old["targets"], targets):
            data = old
            print(f"resuming: {int(old['done'].sum())}/{n_ep} episodes done", flush=True)
        else:
            sys.exit(f"{out} holds different episodes; remove it or drop --resume")
    print(f"threads {threads}; {dc['controller']} at H = {dc['horizon']} on {n_ep} episodes", flush=True)

    t_all = time.perf_counter()
    for s in range(0, n_ep, dc["chunk"]):
        sl = slice(s, min(s + dc["chunk"], n_ep))
        if data["done"][sl].all():
            continue
        t0 = time.perf_counter()
        name = dc["controller"]
        ctrl = make_push_controller(cfg, plan, reward, name, dc["horizon"], seed=dc["seed"] + 1 + s)
        psi = push_controller_psi(cfg, plan, reward, name, targets[sl])
        st = run_push_episodes(plan, reward, ctrl, x0[sl], psi, T)
        n = st.traj.shape[1]  # steps run + 1 (stops early once every episode has ended)
        data["traj"][sl, :n] = st.traj
        data["traj"][sl, n:] = st.traj[:, -1:]
        data["ctrl"][sl, :n - 1] = st.ctrl
        data["length"][sl] = torch.where(st.success, st.steps, torch.full_like(st.steps, n - 1))
        data["success"][sl] = st.success
        data["done"][sl] = True
        atomic_save(data, out)
        ok = data["success"][data["done"]]
        print(f"episodes {sl.start}-{sl.stop - 1}: success {st.success.float().mean():.2f}  "
              f"mean steps {st.steps[st.success].float().mean():.0f}  ({time.perf_counter() - t0:.0f}s)  "
              f"total {int(ok.sum())}/{len(ok)} successful", flush=True)
    keep = data["success"]
    print(f"saved {out}: {int(keep.sum())} successful episodes, {int(data['length'][keep].sum())} states "
          f"({time.perf_counter() - t_all:.0f}s)")
    plan.close()


if __name__ == "__main__":
    main()
