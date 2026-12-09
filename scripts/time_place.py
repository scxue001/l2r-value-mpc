"""Time task-C controllers: wall-clock ms per control step, one episode at a time (as tasks A and B).

Runs each (controller, H) for ``--steps`` control steps from one held-out start (seed 500) on the
real model, ``--repeats`` times, and keeps the median; the time includes the MPC and one step of the
real model.  Keep the machine otherwise idle while it runs.  Meant for the same machine
as the task A/B timings, not the cluster.  Feed the CSV to merge_place_compare.py --timing.

Usage: python scripts/time_place.py --ckpt checkpoints/value_place_r35.pt --out results/place_compare/timing.csv
       [--controllers ...] [--horizons 1,2,3,5,10,20,40] [--regularizer hand_tilt=2]
"""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rloc.eval.common import ROOT, load_config, seeded, time_per_step
from rloc.eval.place import (MPC_CONTROLLERS, load_place_value, make_place_controller, make_place_envs,
                             parse_regularizers, place_controller_psi)
from rloc.runtime import setup_threads


def machine() -> str:
    """CPU model for the timing table (the sysctl brand string on macOS)."""
    if platform.system() == "Darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return f"{platform.system()} {platform.machine()} {platform.processor()}".strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/panda_drawer_place.yaml")
    ap.add_argument("--ckpt", type=Path, help="value checkpoint for the V + ... controllers")
    ap.add_argument("--controllers", default=",".join(MPC_CONTROLLERS))
    ap.add_argument("--horizons", default="1,2,3,5,10,20,40")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--repeats", type=int, default=3, help="measurements per cell; the median is kept")
    ap.add_argument("--regularizer", nargs="*", default=[], metavar="PENALTY=WEIGHT")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    names = [c.strip() for c in args.controllers.split(",")]
    unknown = set(names) - set(MPC_CONTROLLERS)
    if unknown:
        ap.error(f"unknown controllers {sorted(unknown)}; choose from {MPC_CONTROLLERS}")
    if any(n.startswith("V") for n in names) and args.ckpt is None:
        ap.error("the V + ... controllers need --ckpt")
    horizons = [int(h) for h in args.horizons.split(",")]
    threads = setup_threads(args.threads)
    cfg = load_config(args.config)
    regs = parse_regularizers(args.regularizer)
    if regs:
        cfg["regularizers"] = regs
    plan, real, reward = make_place_envs(cfg, n_threads=threads)
    net = load_place_value(args.ckpt, plan, reward) if args.ckpt else None
    x0 = real.sample_start_states(1, seeded(cfg["eval"]["seed"] + 500))
    cpu = machine()
    print(f"{cpu}, {threads} threads, {args.steps} steps x {args.repeats} repeats per cell", flush=True)
    rows = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name in names:
        for H in horizons:
            ctrl = make_place_controller(cfg, plan, reward, name, H, net=net, seed=1)
            psi = place_controller_psi(cfg, reward, name, 1)
            runs = [1e3 * time_per_step(ctrl, real, x0, psi, args.steps) for _ in range(args.repeats)]
            ms = statistics.median(runs)
            rows.append({"controller": name, "H": H, "ms_per_step": ms, "ms_min": min(runs), "ms_max": max(runs),
                         "repeats": args.repeats, "steps": args.steps, "threads": threads,
                         "machine": cpu, "regularizers": regs or ""})
            print(f"{name:14s} H={H:3d}  {ms:7.1f} ms/step  (min {min(runs):.1f}, max {max(runs):.1f})", flush=True)
            with args.out.open("w", newline="") as f:  # rewritten after every cell
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
