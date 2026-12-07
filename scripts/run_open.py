"""Run one controller on task B episodes; print statistics, optionally save a video and a trace.

Usage:
  python scripts/run_open.py --controller scripted --episodes 8
  python scripts/run_open.py --controller "goal only" --horizon 20 --episodes 8
  python scripts/run_open.py --controller "V + goal only" --horizon 5 --ckpt checkpoints/value_open.pt
  python scripts/run_open.py --controller scripted --episodes 1 --video results/open_runs/scripted.mp4

Controllers: scripted, goal only, L2R, V + goal only, V + L2R (rloc/eval/drawer.py).
--video needs the optional extra:  pip install -e ".[video]"
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import time

import torch

from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded
from rloc.eval.drawer import (OPEN_CONTROLLERS, load_open_value, make_open_controller, make_open_envs,
                              open_controller_psi, run_open_episodes, save_open_video)
from rloc.runtime import setup_threads


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/panda_drawer_open.yaml"))
    ap.add_argument("--controller", default="scripted", choices=OPEN_CONTROLLERS)
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=None, help="default: eval.num_episodes")
    ap.add_argument("--max-steps", type=int, default=None, help="default: eval.max_steps")
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/value_open.pt"), help="value for the V + ... controllers")
    ap.add_argument("--seed", type=int, default=None, help="episode seed (default: eval.seed + 100)")
    ap.add_argument("--fidelity", default="real", choices=["real", "plan"], help="model the episodes run on")
    ap.add_argument("--require-grasp", action=argparse.BooleanOptionalAction, default=None,
                    help="success also needs the handle held (default: env.require_grasp in the config)")
    ap.add_argument("--video", default=None, help="save episode 0 as mp4/gif")
    ap.add_argument("--summary", default=None, help="write the statistics as JSON")
    ap.add_argument("--trace", default=None, help="save trajectories and controls (.pt)")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    threads = setup_threads(args.threads)
    cfg = load_config(args.config)
    if args.require_grasp is not None:
        cfg.setdefault("env", {})["require_grasp"] = args.require_grasp
    ev = cfg["eval"]
    n = args.episodes or ev["num_episodes"]
    T = args.max_steps or ev["max_steps"]
    plan, real, reward = make_open_envs(cfg, n_threads=threads)
    env = real if args.fidelity == "real" else plan
    net = load_open_value(args.ckpt, plan, reward) if args.controller.startswith("V") else None
    ctrl = make_open_controller(cfg, plan, reward, args.controller, args.horizon, net=net)
    x0 = env.sample_start_states(n, seeded(ev["seed"] + 100 if args.seed is None else args.seed))
    psi = open_controller_psi(cfg, reward, args.controller, n)
    t0 = time.perf_counter()
    st = run_open_episodes(env, reward, ctrl, x0, psi, T, verbose=True)
    wall = time.perf_counter() - t0
    s = st.summary(env.dt)
    s["ms_per_step"] = wall / max(1, st.ctrl.shape[1]) * 1000
    print(f"{args.controller} (H = {args.horizon}) on {n} episodes, {args.fidelity} model, "
          f"{s['ms_per_step']:.0f} ms per control step for the batch")
    for k, v in s.items():
        print(f"  {k:22s} {v:.3f}")
    if args.summary:
        path = Path(args.summary)
        maybe_mkdir(path.parent)
        meta = {"controller": args.controller, "horizon": args.horizon, "episodes": n, "fidelity": args.fidelity,
                "require_grasp": env.cfg.require_grasp, "target_open_m": env.cfg.target_open}
        path.write_text(json.dumps({**meta, **s}, indent=2) + "\n")
    if args.trace:
        path = Path(args.trace)
        maybe_mkdir(path.parent)
        torch.save({"traj": st.traj, "ctrl": st.ctrl, "success": st.success, "steps": st.steps}, path)
    if args.video:
        path = Path(args.video)
        maybe_mkdir(path.parent)
        steps = int(st.steps[0]) if st.success[0] else st.traj.shape[1] - 1
        save_open_video(env, st.traj[0, : steps + 1], path)
        print(f"saved {path}")
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
