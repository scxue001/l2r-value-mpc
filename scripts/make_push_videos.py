"""Short side-by-side demo videos of task A (small H.264 mp4s, suitable for the repository).

Runs several controllers on the same episodes (the comparison set of
compare_push.py, or the held-out target region), then renders chosen episodes
next to each other, one panel per controller, labelled, in real time (25 fps).
Each clip ends shortly after the last controller that succeeds has succeeded.

Usage:
  python scripts/make_push_videos.py --ckpt checkpoints/value_push_ens_r20.pt
  python scripts/make_push_videos.py --controllers "goal only,V + goal only" --horizon 5 --episodes 0,3

Needs the optional extra:  uv pip install --python .venv/bin/python -e ".[video]"
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse

import numpy as np
import torch

from rloc.eval.arm import (PUSH_CONTROLLERS, load_push_value, make_push_controller, make_push_envs,
                           push_controller_psi, render_frames, run_push_episodes, write_video)
from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded
from rloc.runtime import setup_threads

CAMERA = {"lookat": (0.55, 0.0, 0.47), "distance": 1.2, "azimuth": 180, "elevation": -42}  # from the far side of the table


def label(frame: np.ndarray, lines: list[tuple[str, tuple]], size: int = 15) -> np.ndarray:
    """Draw text lines [(text, rgb)] in the top-left corner of an RGB frame."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.fromarray(frame)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    y = 6
    for text, color in lines:
        d.text((8, y), text, fill=color, font=font, stroke_width=2, stroke_fill=(255, 255, 255))
        y += size + 4
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/panda_push.yaml"))
    ap.add_argument("--ckpt", default=None, help="value checkpoint (default: compare.value_ckpt)")
    ap.add_argument("--controllers", default="goal only,L2R,V + goal only", help="comma-separated, one panel each")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--heldout", action="store_true", help="episodes from the held-out target region")
    ap.add_argument("--pool", type=int, default=16, help="episodes run per controller (the comparison set)")
    ap.add_argument("--episodes", default=None,
                    help="comma-separated episode indices to render (default: --clips episodes where only the "
                         "last controller succeeds, longest pushes first)")
    ap.add_argument("--clips", type=int, default=2)
    ap.add_argument("--size", default="320x240", help="panel size WxH")
    ap.add_argument("--tail", type=float, default=1.0, help="seconds shown after the last success")
    ap.add_argument("--max-seconds", type=float, default=10.0)
    ap.add_argument("--crf", type=int, default=30, help="H.264 quality (higher = smaller file)")
    ap.add_argument("--out", default=str(ROOT / "docs/media"))
    ap.add_argument("--name", default=None, help="file name prefix (default from horizon and set)")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    threads = setup_threads(args.threads)
    names = [c.strip() for c in args.controllers.split(",")]
    unknown = set(names) - set(PUSH_CONTROLLERS)
    if unknown:
        sys.exit(f"unknown controllers {sorted(unknown)}; choose from {PUSH_CONTROLLERS}")
    W, Hpx = (int(v) for v in args.size.split("x"))
    plan, real, reward = make_push_envs(cfg, n_threads=threads)
    net = None
    if any(n.startswith("V") for n in names):
        ckpt = Path(args.ckpt or cfg["compare"]["value_ckpt"])
        ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
        net = load_push_value(ckpt, plan, reward)

    # the same episodes as compare_push.py (same seed and order)
    g = seeded(cfg["eval"]["seed"] + 500)
    hb = cfg["value"]["holdout_box"]
    unseen = real.sample_episodes(args.pool, g, exclude=hb)
    x0, targets = real.sample_episodes(args.pool, g, region=hb) if args.heldout else unseen

    runs = {}
    for name in names:
        ctrl = make_push_controller(cfg, plan, reward, name, args.horizon, net=net)
        psi = push_controller_psi(cfg, plan, reward, name, targets)
        st = run_push_episodes(real, reward, ctrl, x0, psi, cfg["compare"]["max_steps"])
        runs[name] = st
        print(f"{name:14s} H={args.horizon}: success {st.success.float().mean():.2f} "
              f"({', '.join(str(i) for i in st.success.nonzero().flatten().tolist())})", flush=True)

    if args.episodes:
        eps = [int(e) for e in args.episodes.split(",")]
    else:
        only_last = runs[names[-1]].success.clone()
        for n in names[:-1]:
            only_last &= ~runs[n].success
        if not only_last.any():
            only_last = runs[names[-1]].success
        push = (targets - x0[:, plan.sl_box_pos][:, :2]).norm(dim=-1)
        eps = sorted(only_last.nonzero().flatten().tolist(), key=lambda i: -float(push[i]))[:args.clips]
    if not eps:
        sys.exit(f"{names[-1]} succeeded in no episode; pass --episodes")

    out = maybe_mkdir(args.out)
    fps = int(round(1 / real.dt))
    prefix = args.name or f"push_H{args.horizon}{'_heldout' if args.heldout else ''}"
    for e in eps:
        done = [int(runs[n].steps[e]) for n in names if runs[n].success[e]]
        T = int(min(args.max_seconds * fps, (max(done) if done else 1e9) + args.tail * fps))
        T = max(T, 3 * fps)
        panels = []
        for name in names:
            st = runs[name]
            tr = st.traj[e]
            idx = torch.arange(T + 1).clamp(max=tr.shape[0] - 1)  # hold the last frame
            frames = render_frames(real, tr[idx], targets[e], W, Hpx, camera=CAMERA)
            ok_at = int(st.steps[e]) if st.success[e] else None
            panels.append([label(f, [(f"{name}, H = {args.horizon}", (20, 20, 20))]
                                 + ([("success", (0, 140, 0))] if ok_at is not None and k >= ok_at else []))
                           for k, f in enumerate(frames)])
        video = [np.concatenate(fr, axis=1) for fr in zip(*panels)]
        path = out / f"{prefix}_ep{e}.mp4"
        write_video(video, path, fps=fps, crf=args.crf)
        print(f"saved {path} ({len(video) / fps:.1f} s, push {100 * float((targets[e] - x0[e, plan.sl_box_pos][:2]).norm()):.0f} cm, "
              f"{path.stat().st_size / 1e3:.0f} kB)")
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
