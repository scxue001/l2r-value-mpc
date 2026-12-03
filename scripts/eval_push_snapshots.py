"""Score value snapshots of one training run, to pick the one to report (early stopping).

train_value_push.py saves <ckpt>_r<k>.pt at every evaluated round, but its
in-training evaluation uses only a few episodes.  This script runs every
snapshot at one horizon on a larger episode set drawn with its own seed, so
it shares no episodes with the comparison set of compare_push.py: choose the
snapshot here, then report it there (no selection bias in the reported numbers).

Results go to --out (CSV), written after every snapshot; snapshots already in
the file are skipped, so an interrupted run can simply be started again.

Usage:
  python scripts/eval_push_snapshots.py checkpoints/value_push_ens_r*.pt [--episodes 32] [--horizon 5]
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import re
import time

from rloc.eval.arm import (PUSH_CONTROLLERS, load_push_value, make_push_controller, make_push_envs,
                           push_controller_psi, run_push_episodes)
from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded
from rloc.runtime import setup_threads

SELECTION_SEED_OFFSET = 900  # compare_push.py uses eval.seed + 500, training eval value.seed + 100


def snapshot_round(path: Path) -> int:
    m = re.search(r"_r(\d+)$", path.stem)
    return int(m.group(1)) if m else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+", help="value snapshots (e.g. checkpoints/value_push_ens_r*.pt)")
    ap.add_argument("--config", default=str(ROOT / "configs/panda_push.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results/push_snapshots.csv"))
    ap.add_argument("--controllers", default="V + goal only", help="comma-separated V controllers")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=32)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: the job's allocation)")
    args = ap.parse_args()
    names = [c.strip() for c in args.controllers.split(",")]
    bad = [n for n in names if n not in PUSH_CONTROLLERS or not n.startswith("V")]
    if bad:
        sys.exit(f"not value controllers: {bad}")
    ckpts = sorted((Path(c) for c in args.ckpts), key=lambda p: (snapshot_round(p), p.name))
    missing = [str(c) for c in ckpts if not c.exists()]
    if missing:
        sys.exit(f"not found: {missing}")

    threads = setup_threads(args.threads)
    cfg = load_config(args.config)
    out = Path(args.out)
    maybe_mkdir(out.parent)
    rows = list(csv.DictReader(open(out))) if out.exists() else []
    done = {(r["ckpt"], r["controller"], int(r["H"]), int(r["episodes"])) for r in rows}

    plan, real, reward = make_push_envs(cfg, n_threads=threads)
    x0, targets = real.sample_episodes(args.episodes, seeded(cfg["eval"]["seed"] + SELECTION_SEED_OFFSET),
                                       exclude=cfg["value"]["holdout_box"])
    print(f"threads {threads}; {len(ckpts)} snapshots x {names} at H = {args.horizon} "
          f"on {args.episodes} episodes", flush=True)
    for ck in ckpts:
        todo = [n for n in names if (ck.name, n, args.horizon, args.episodes) not in done]
        if not todo:
            continue
        net = load_push_value(ck, plan, reward)
        for name in todo:
            t0 = time.perf_counter()
            ctrl = make_push_controller(cfg, plan, reward, name, args.horizon, net=net)
            psi = push_controller_psi(cfg, plan, reward, name, targets)
            s = run_push_episodes(real, reward, ctrl, x0, psi, cfg["compare"]["max_steps"]).summary(real.dt)
            rows.append({"ckpt": ck.name, "round": snapshot_round(ck), "controller": name, "H": args.horizon,
                         "episodes": args.episodes, **s})
            print(f"{ck.name:28s} {name:14s} success {s['success_rate']:.2f}  moved {s['moved_rate']:.2f}  "
                  f"err {s['median_final_err_cm']:5.1f} cm  cost {s['mean_cost']:6.1f}  "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    # best per controller: highest success, then lowest median final error
    for name in names:
        r = [x for x in rows if x["controller"] == name and int(x["H"]) == args.horizon
             and int(x["episodes"]) == args.episodes]
        if r:
            b = max(r, key=lambda x: (float(x["success_rate"]), -float(x["median_final_err_cm"])))
            print(f"best for {name}: {b['ckpt']} (success {float(b['success_rate']):.2f}, "
                  f"err {float(b['median_final_err_cm']):.1f} cm)")
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
