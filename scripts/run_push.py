"""Run one controller on task A episodes; print statistics, optionally save a video or open the viewer.

Usage:
  python scripts/run_push.py --controller "L2R" --horizon 15 --episodes 4
  python scripts/run_push.py --controller "V + goal only" --horizon 5 --video results/push_runs/v_goal.mp4
  python scripts/run_push.py --controller "goal only" --horizon 5 --episodes 1 --viewer

Controllers: see scripts/compare_push.py.  --video needs the optional extra:  pip install -e ".[video]"
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import time

import torch

from rloc.core.mppi import MPPI, MPCController, MPPIConfig
from rloc.eval.arm import load_push_value, make_push_envs, make_push_psi, run_push_episodes, save_video
from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded
from rloc.runtime import setup_threads


def view(env, states, target_xy, dt):
    """Replay a trajectory in the interactive viewer (opt-in: never imported by default)."""
    import mujoco
    import mujoco.viewer

    d = mujoco.MjData(env.model)
    with mujoco.viewer.launch_passive(env.model, d) as v:
        for x in states:
            env.to_mjdata(x, d)
            d.mocap_pos[0] = [float(target_xy[0]), float(target_xy[1]), env.target_z()]
            mujoco.mj_forward(env.model, d)
            v.sync()
            time.sleep(dt)
            if not v.is_running():
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/panda_push.yaml"))
    ap.add_argument("--controller", default="L2R",
                    choices=["goal only", "L2R", "push-point", "V + goal only", "V + L2R"])
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--knots", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--steps", type=int, default=None, help="max control steps (default eval.max_steps)")
    ap.add_argument("--heldout", action="store_true", help="targets from the held-out region")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None, help="save episode 0 as a video (.mp4 / .gif)")
    ap.add_argument("--viewer", action="store_true", help="replay episode 0 in the MuJoCo viewer")
    ap.add_argument("--ckpt", default=None, help="value checkpoint (default: compare.value_ckpt)")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: the job's allocation)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    m = cfg["mppi"]
    threads = setup_threads(args.threads)
    plan, real, reward = make_push_envs(cfg, n_threads=threads)

    g = seeded(1000 + args.seed)
    hb = cfg["value"]["holdout_box"]
    x0, targets = (real.sample_episodes(args.episodes, g, region=hb) if args.heldout
                   else real.sample_episodes(args.episodes, g, exclude=hb))
    name = args.controller
    psi = make_push_psi(plan, reward, targets, cfg["reward"]["l2r" if name.endswith("L2R") else "goal_only"])
    stage = lambda x, u, p: reward.stage_cost(plan, x, u, p)  # noqa: E731
    if name == "push-point":
        w = cfg["reward"]["push_point_weight"]
        stage = lambda x, u, p: (reward.stage_cost(plan, x, u, p)  # noqa: E731
                                 + plan.push_point_shaping(x, plan.target_from_psi(reward, p)[..., :2], w))
    term = None
    if name.startswith("V"):
        ckpt = Path(args.ckpt or cfg["compare"]["value_ckpt"])
        ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
        if not ckpt.exists():
            sys.exit(f"{ckpt} not found: train it with  python scripts/train_value_push.py")
        net = load_push_value(ckpt, plan, reward)
        term = lambda x, p: net(x, p)  # noqa: E731
    spec = MPPIConfig(horizon=args.horizon, num_samples=m["num_samples"], num_iters=m["num_iters"],
                      noise_sigma=m["noise_sigma"], temperature=m["temperature"], update=m["update"],
                      num_knots=args.knots)
    ctrl = MPCController(MPPI(plan.step, stage, plan.u_low, plan.u_high, spec, terminal_cost_fn=term,
                              generator=seeded(args.seed + 1)))

    t0 = time.perf_counter()
    st = run_push_episodes(real, reward, ctrl, x0, psi, args.steps or cfg["eval"]["max_steps"], verbose=True)
    print({k: round(v, 3) for k, v in st.summary(real.dt).items()}, f"{time.perf_counter() - t0:.0f}s")
    print("final error [cm]:", [round(100 * e, 1) for e in st.final_err.tolist()])

    if args.video:
        maybe_mkdir(Path(args.video).parent)
        save_video(real, st.traj[0], targets[0], args.video, fps=int(round(1 / real.dt)))
        print("saved", args.video)
    if args.viewer:
        view(real, st.traj[0], targets[0], real.dt)
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
