"""Time task-C controllers: wall-clock ms per control step, one episode at a time (as tasks A and B).

Runs each (controller, H) for ``--steps`` control steps from one held-out start (seed 500) on the
real model, ``--repeats`` times, and keeps the median; the time includes the MPC and one step of the
real model.  Keep the machine otherwise idle while it runs.  Meant for the same machine
as the task A/B timings, not the cluster.  Feed the CSV to merge_place_compare.py --timing.

Every step is timed on its own, so the CSV also gives the step-time percentiles over all repeats and the
fraction of steps slower than the 40 ms control period (``over_period``): a median under 40 ms does not
mean that every step fits.  ``--num-samples`` or ``--rollout-budget`` (samples = budget / H per cell)
times the planners with fewer samples, as compare_place.py --num-samples.

Usage: python scripts/time_place.py --ckpt checkpoints/value_place_r35.pt --out results/place_compare/timing.csv
       [--controllers ...] [--horizons 1,2,3,5,10,20,40] [--regularizer hand_tilt=2]
       [--steps 20] [--repeats 3] [--num-samples N | --rollout-budget 1280]
"""

from __future__ import annotations

import argparse
import csv
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rloc.eval.common import ROOT, load_config, seeded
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


def step_times(controller, env, x0, psi, n_steps: int) -> list[float]:
    """Wall-clock seconds of each control step (the MPC and one real-model step) of one episode (B = 1)."""
    controller.reset()
    x, p = x0[:1].clone(), psi[:1]
    controller.act(x, p)  # warm-up
    times = []
    for _ in range(n_steps):
        t0 = time.perf_counter()
        x = env.step(x, controller.act(x, p))
        times.append(time.perf_counter() - t0)
    return times


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolation percentile (q in [0, 100]) of a non-empty list."""
    v = sorted(values)
    k = (len(v) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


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
    budget = ap.add_mutually_exclusive_group()
    budget.add_argument("--num-samples", type=int, help="MPPI samples per step (default: the config's)")
    budget.add_argument("--rollout-budget", type=int,
                        help="samples = budget // H in each cell (1280 = 256 samples at H = 5)")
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
    period_ms = 1e3 * real.cfg.dt
    default_samples = cfg["mppi"]["num_samples"]
    for name in names:
        for H in horizons:
            samples = (args.rollout_budget // H if args.rollout_budget else args.num_samples) or default_samples
            if samples < 1:
                ap.error(f"no samples left for H = {H}")
            cfg["mppi"]["num_samples"] = samples
            ctrl = make_place_controller(cfg, plan, reward, name, H, net=net, seed=1)
            psi = place_controller_psi(cfg, reward, name, 1)
            steps = [[1e3 * t for t in step_times(ctrl, real, x0, psi, args.steps)] for _ in range(args.repeats)]
            runs = [statistics.fmean(r) for r in steps]  # ms per step of each repeat
            every = [t for r in steps for t in r]
            ms = statistics.median(runs)
            over = sum(t > period_ms for t in every) / len(every)
            rows.append({"controller": name, "H": H, "num_samples": samples, "ms_per_step": ms,
                         "ms_min": min(runs), "ms_max": max(runs),
                         "p50_ms": percentile(every, 50), "p95_ms": percentile(every, 95),
                         "p99_ms": percentile(every, 99), "max_step_ms": max(every),
                         "over_period": over, "period_ms": period_ms,
                         "repeats": args.repeats, "steps": args.steps, "threads": threads,
                         "machine": cpu, "regularizers": regs or ""})
            print(f"{name:14s} H={H:3d} N={samples:3d}  {ms:7.1f} ms/step  (repeats {min(runs):.1f}-{max(runs):.1f}; "
                  f"steps p99 {percentile(every, 99):.1f}, max {max(every):.1f}, "
                  f"{100 * over:.1f}% over {period_ms:.0f} ms)", flush=True)
            with args.out.open("w", newline="") as f:  # rewritten after every cell
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
