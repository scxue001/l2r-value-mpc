"""Task A with rewards written by the LLM translator, against the hand-written reward for the same instruction.

Reads a translation file from scripts/translate.py --task push (the API is
never called here).  The LLM writes the target as an offset from where the
block starts, so every episode's target is block start + offset.  For every
instruction whose intended push lies in the task's range (10-25 cm), runs:

  LLM          the most common in-support reward the LLM wrote for it (its "modal" reading)
  V + LLM      the same reward plus the learned terminal value (unchanged; no retraining)
  oracle       the hand-written goal-only reward with the intended offset
  V + oracle   the same plus the learned value
  V(palm 0) + LLM   diagnostic: the LLM's reward in the planner's stage cost, but
               the value sees the same psi with the palm_to_block weight set
               to 0.  Run only for rewards that have the palm term.  Not in the
               default --controllers.

Instructions whose samples were never ok get no LLM rows; "invalid" and
"out_of_support" rates are in the translation's .csv.

Episodes: each instruction gets its own starts, drawn (from --seed and the
instruction's id) so that its intended target lies on the part of the table
the value was trained on (goal box minus held-out box).  The LLM's offset can
still put a target outside it in some episodes; those are run and flagged
(target_in_support).  Episodes stop when the block holds still at the
controller's own target (HW4 rule) or after --max-steps.  Per episode:
  on_target    the final block is within --tol-cm of the intended target and upright
  reached_own  the HW4 success test at the controller's own target
  final_err_cm distance of the final block from the intended target
Rows pair across controllers and translation files (same --seed and --episodes),
not across instructions.

Outputs (--out, default results/push_llm/<translation file name>/): results.csv
(one row per instruction, controller and H), episodes.csv, runs.pt, on_target.png

Usage:
  python scripts/compare_push_llm.py --translations data/translations/push_direct_web_<model>.json
  python scripts/compare_push_llm.py --translations FILE --horizons 3,5 --controllers "V + LLM,V + oracle" --only left_15
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import math
import time
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from rloc.eval.arm import load_push_value, make_push_controller, make_push_envs, run_push_episodes, sample_offset_episodes
from rloc.eval.common import ROOT, ZeroTermValue, load_config, maybe_mkdir, seeded
from rloc.llm.tasks import Reading, make_task
from rloc.llm.translate import modal_reading
from rloc.runtime import atomic_save, setup_threads

CONTROLLERS = ["LLM", "V + LLM", "oracle", "V + oracle"]
DIAGNOSTIC = ["V(palm 0) + LLM"]
PLANNER = {"LLM": "goal only", "oracle": "goal only", "V + LLM": "V + goal only", "V + oracle": "V + goal only",
           "V(palm 0) + LLM": "V + goal only"}
DEFAULT_CKPT = "checkpoints/value_push_ens_r20.pt"
COLORS = {"LLM": "tab:orange", "V + LLM": "tab:blue", "oracle": "tab:gray", "V + oracle": "tab:purple",
          "V(palm 0) + LLM": "tab:cyan"}


def write_csv(rows: list[dict], path: Path) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def plot(rows: list[dict], out: Path) -> None:
    horizons = sorted({r["H"] for r in rows})
    ids = list(dict.fromkeys(r["instruction"] for r in rows))
    names = [c for c in CONTROLLERS + DIAGNOSTIC if any(r["controller"] == c for r in rows)]
    fig, axes = plt.subplots(len(horizons), 1, figsize=(max(6, 1.1 * len(ids)), 3.2 * len(horizons)), squeeze=False)
    width = 0.8 / max(1, len(names))
    for ax, H in zip(axes[:, 0], horizons):
        for j, name in enumerate(names):
            vals = [next((r["on_target_rate"] for r in rows
                          if r["H"] == H and r["controller"] == name and r["instruction"] == i), np.nan) for i in ids]
            ax.bar(np.arange(len(ids)) + (j - (len(names) - 1) / 2) * width, vals, width,
                   color=COLORS[name], label=name)
        ax.set_xticks(np.arange(len(ids)))
        ax.set_xticklabels(ids, rotation=30, ha="right")
        ax.set(ylim=(0, 1.05), ylabel="on target", title=f"task A, LLM-written rewards, H = {H}")
    axes[0, 0].legend(fontsize=8, ncol=len(names))
    fig.tight_layout()
    fig.savefig(out / "on_target.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--translations", required=True, help="a .json written by scripts/translate.py --task push")
    ap.add_argument("--config", default=str(ROOT / "configs/panda_push.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT,
                    help="value checkpoint (default: the ensemble at round 20, which task A's results use)")
    ap.add_argument("--horizons", default="5", help="comma-separated")
    ap.add_argument("--controllers", default=",".join(CONTROLLERS), help="comma-separated subset")
    ap.add_argument("--only", default=None, help="comma-separated instruction ids")
    ap.add_argument("--episodes", type=int, default=None, help="per instruction (default: compare.num_episodes)")
    ap.add_argument("--max-steps", type=int, default=None, help="default: compare.max_steps")
    ap.add_argument("--tol-cm", type=float, default=None, help="on_target tolerance (default: env tol_pos, 2 cm)")
    ap.add_argument("--seed", type=int, default=None, help="overrides eval.seed (start states and MPPI seed)")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cc = cfg["compare"]
    names = [c.strip() for c in args.controllers.split(",")]
    unknown = set(names) - set(CONTROLLERS + DIAGNOSTIC)
    if unknown:
        sys.exit(f"unknown controllers {sorted(unknown)}; choose from {CONTROLLERS + DIAGNOSTIC}")
    with open(args.translations) as f:
        tr = json.load(f)
    if tr["meta"]["task"] != "push":
        sys.exit(f"{args.translations} is for task {tr['meta']['task']!r}, not 'push'")
    out = maybe_mkdir(args.out or ROOT / "results/push_llm" / Path(args.translations).stem)
    if args.seed is not None:
        cfg["eval"]["seed"] = args.seed
    seed = cfg["eval"]["seed"]
    n_ep = args.episodes or cc["num_episodes"]
    max_steps = args.max_steps or cc["max_steps"]
    horizons = [int(h) for h in args.horizons.split(",")]

    task = make_task("push", cfg)
    lo, hi = task.distance
    entries = tr["entries"]
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        entries = [e for e in entries if e["id"] in keep]
    runs = []  # (entry, truth (dx, dy) cm, agreement, {controller: reading})
    for e in entries:
        t = e.get("truth") or {}
        if "dx" not in t or not (lo <= math.hypot(t["dx"], t["dy"]) <= hi):
            print(f"skip {e['id']}: intended push {t or 'none'} is outside the task's range {lo:g}-{hi:g} cm")
            continue
        modal, agree = modal_reading(e["samples"])
        readings = {}
        if modal is not None:
            readings.update({"LLM": modal, "V + LLM": modal})
            if modal.weights.get("palm_to_block", 0) > 0:
                readings["V(palm 0) + LLM"] = modal
        else:
            print(f"{e['id']}: no ok sample, LLM rows skipped")
        readings.update({"oracle": task.oracle(t["dx"], t["dy"]), "V + oracle": task.oracle(t["dx"], t["dy"])})
        runs.append((e, (t["dx"], t["dy"]), agree, {k: v for k, v in readings.items() if k in names}))

    threads = setup_threads(args.threads)
    plan, real, reward = make_push_envs(cfg, n_threads=threads)
    tol = (args.tol_cm / 100) if args.tol_cm is not None else real.cfg.tol_pos
    net = None
    if any(n.startswith("V") for n in names):
        ckpt = Path(args.ckpt)
        ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
        if not ckpt.exists():
            sys.exit(f"{ckpt} not found: train it with  python scripts/train_value_push.py")
        net = load_push_value(ckpt, plan, reward)
    nets = {name: net for name in names}
    if "V(palm 0) + LLM" in names:
        nets["V(palm 0) + LLM"] = ZeroTermValue(net, reward.weight_index("palm_to_block"))

    starts = {}
    for e, truth, _, _ in runs:
        g = seeded(seed + 500 + zlib.crc32(e["id"].encode()) % 100_000)
        starts[e["id"]] = sample_offset_episodes(real, torch.tensor(truth) / 100, n_ep, task.target_in_support, g)

    rows, episodes = [], []
    for H in horizons:
        for e, truth, agree, readings in runs:
            x0 = starts[e["id"]]
            block_xy = x0[:, real.sl_box_pos][:, :2]
            true_target = block_xy + torch.tensor(truth) / 100
            for name, reading in readings.items():
                t0 = time.perf_counter()
                psi = task.psi(reading, block_xy)
                in_support = task.target_in_support(task.targets_xy(reading, block_xy))
                ctrl = make_push_controller(cfg, plan, reward, PLANNER[name], H, net=nets.get(name),
                                            knot_spacing=cc["knot_spacing"])
                st = run_push_episodes(real, reward, ctrl, x0, psi, max_steps)
                err, tilt = real.errors(st.traj[:, -1], true_target)
                on = (err <= tol) & (tilt <= real.cfg.tol_tilt_deg)
                dx, dy = task.offset_cm(reading)
                row = {"instruction": e["id"], "truth_dx_cm": truth[0], "truth_dy_cm": truth[1],
                       "controller": name, "H": H, "reading": json.dumps(Reading.to_dict(reading)),
                       "agreement": agree if name.endswith("LLM") else "",
                       "offset_error_cm": math.hypot(dx - truth[0], dy - truth[1]),
                       "target_in_support_rate": in_support.float().mean().item(),
                       "on_target_rate": on.float().mean().item(), "reached_own_rate": st.success.float().mean().item(),
                       "moved_rate": st.moved.float().mean().item(),
                       "median_final_err_cm": 100 * err.median().item(),
                       "seed": seed, "episodes": n_ep, "max_steps": max_steps,
                       "translations": Path(args.translations).name,
                       "ckpt": args.ckpt if name.startswith("V") else ""}
                rows.append(row)
                episodes += [{"instruction": e["id"], "controller": name, "H": H, "seed": seed, "episode": i,
                              "on_target": int(on[i]), "reached_own": int(st.success[i]),
                              "final_err_cm": round(100 * err[i].item(), 2), "tilt_deg": round(tilt[i].item(), 1),
                              "target_in_support": int(in_support[i]), "moved": int(st.moved[i]),
                              "steps": int(st.steps[i])} for i in range(n_ep)]
                print(f"H={H:3d} {e['id']:12s} {name:15s} on target {row['on_target_rate']:.2f}  "
                      f"own {row['reached_own_rate']:.2f}  err {row['median_final_err_cm']:5.1f} cm  "
                      f"offset err {row['offset_error_cm']:4.1f} cm  ({time.perf_counter() - t0:.0f}s)", flush=True)
                write_csv(rows, out / "results.csv")
                write_csv(episodes, out / "episodes.csv")
                atomic_save({"rows": rows, "episodes": episodes, "meta": tr["meta"]}, out / "runs.pt")
    if rows:
        plot(rows, out)
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
