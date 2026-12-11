"""Task B with rewards written by the LLM translator, against the hand-written reward for the same instruction.

Reads a translation file from scripts/translate.py (the API is never called
here).  For every instruction whose intended opening lies inside the value's
training range, runs:

  LLM          the most common in-support reward the LLM wrote for it (its "modal" reading)
  V + LLM      the same reward plus the learned terminal value (unchanged; no retraining)
  oracle       the hand-written goal-only reward with the intended drawer target
  V + oracle   the same plus the learned value
  V(palm 0) + LLM   diagnostic: the LLM's reward in the planner's stage cost, but
               the value sees the same psi with the palm_to_handle weight set
               to 0.  Run only for rewards that have the palm term (for the
               others it is V + LLM).  Not in the default --controllers.

Instructions whose samples were never ok get no LLM rows; "invalid" and
"out_of_support" rates are in the translation's .csv.

Episodes run all --max-steps steps (no early stop), so the final opening
shows whether the drawer stops where the instruction asked.  Per episode:
  success    the env's success test with the target opening scaled to the
             instruction: open at least truth x target_open (15 cm for a full
             opening, as in compare_open.py) for t_hold
  on_target  final opening within --tol-cm of truth x 22 cm
The episodes depend only on --seed, so rows pair across controllers,
instructions and translation files (same --seed and --episodes).

Outputs (--out, default results/open_llm/<translation file name>/): results.csv
(one row per instruction, controller and H), episodes.csv, runs.pt, on_target.png

Usage:
  python scripts/compare_open_llm.py --translations data/translations/open_direct_claude-opus-5-5.json
  python scripts/compare_open_llm.py --translations FILE --horizons 3,5 --controllers "V + LLM,V + oracle" --only halfway
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded
from rloc.eval.drawer import load_open_value, make_open_controller, make_open_envs, run_open_episodes
from rloc.llm.tasks import Reading, make_task
from rloc.llm.translate import modal_reading
from rloc.runtime import atomic_save, setup_threads

CONTROLLERS = ["LLM", "V + LLM", "oracle", "V + oracle"]
DIAGNOSTIC = ["V(palm 0) + LLM"]
PLANNER = {"LLM": "goal only", "oracle": "goal only", "V + LLM": "V + goal only", "V + oracle": "V + goal only",
           "V(palm 0) + LLM": "V + goal only"}
COLORS = {"LLM": "tab:orange", "V + LLM": "tab:blue", "oracle": "tab:gray", "V + oracle": "tab:purple",
          "V(palm 0) + LLM": "tab:cyan"}


class ZeroTermValue:
    """The value with one term of psi switched off: net(x, psi with that weight = 0)."""

    def __init__(self, net, index: int):
        self.net, self.index = net, index

    def __call__(self, x, psi):
        psi = psi.clone()
        psi[..., self.index] = 0.0
        return self.net(x, psi)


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
        ax.set(ylim=(0, 1.05), ylabel="on target", title=f"task B, LLM-written rewards, H = {H}")
    axes[0, 0].legend(fontsize=8, ncol=len(names))
    fig.tight_layout()
    fig.savefig(out / "on_target.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--translations", required=True, help="a .json written by scripts/translate.py")
    ap.add_argument("--config", default=str(ROOT / "configs/panda_drawer_open.yaml"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt", default=None, help="value checkpoint (default: compare.value_ckpt)")
    ap.add_argument("--horizons", default="5", help="comma-separated")
    ap.add_argument("--controllers", default=",".join(CONTROLLERS), help="comma-separated subset")
    ap.add_argument("--only", default=None, help="comma-separated instruction ids")
    ap.add_argument("--episodes", type=int, default=None, help="per instruction (default: compare.num_episodes)")
    ap.add_argument("--max-steps", type=int, default=None, help="default: compare.max_steps")
    ap.add_argument("--tol-cm", type=float, default=3.0, help="on_target: final opening within this of the target")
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
    if tr["meta"]["task"] != "open":
        sys.exit(f"{args.translations} is for task {tr['meta']['task']!r}, not 'open'")
    out = maybe_mkdir(args.out or ROOT / "results/open_llm" / Path(args.translations).stem)
    if args.seed is not None:
        cfg["eval"]["seed"] = args.seed
    seed = cfg["eval"]["seed"]
    n_ep = args.episodes or cc["num_episodes"]
    max_steps = args.max_steps or cc["max_steps"]
    horizons = [int(h) for h in args.horizons.split(",")]

    task = make_task("open", cfg)
    lo, hi = task.drawer_target
    entries = tr["entries"]
    if args.only:
        keep = {s.strip() for s in args.only.split(",")}
        entries = [e for e in entries if e["id"] in keep]
    runs = []  # (entry, truth, {controller: reading})
    for e in entries:
        truth = e.get("truth", {}).get("fraction")
        if truth is None or not (lo <= truth <= hi):
            print(f"skip {e['id']}: intended opening {truth} is outside the value's range {lo:g}-{hi:g}")
            continue
        modal, agree = modal_reading(e["samples"])
        readings = {}
        if modal is not None:
            readings.update({"LLM": modal, "V + LLM": modal})
            if modal.weights.get("palm_to_handle", 0) > 0:
                readings["V(palm 0) + LLM"] = modal
        else:
            print(f"{e['id']}: no ok sample, LLM rows skipped")
        readings.update({"oracle": task.oracle(truth), "V + oracle": task.oracle(truth)})
        runs.append((e, truth, agree, {k: v for k, v in readings.items() if k in names}))

    threads = setup_threads(args.threads)
    plan, real, reward = make_open_envs(cfg, n_threads=threads)
    net = None
    if any(n.startswith("V") for n in names):
        ckpt = Path(args.ckpt or cc["value_ckpt"])
        ckpt = ckpt if ckpt.is_absolute() else ROOT / ckpt
        if not ckpt.exists():
            sys.exit(f"{ckpt} not found: train it with  python scripts/train_value_open.py")
        net = load_open_value(ckpt, plan, reward)
    nets = {name: net for name in names}
    if "V(palm 0) + LLM" in names:
        nets["V(palm 0) + LLM"] = ZeroTermValue(net, reward.weight_index("palm_to_handle"))

    x0 = real.sample_start_states(n_ep, seeded(seed + 500))
    base_target = real.cfg.target_open
    rows, episodes = [], []
    for H in horizons:
        for e, truth, agree, readings in runs:
            real.cfg.target_open = truth * base_target  # success scaled to the instruction
            goal_m = truth * real.cfg.drawer_max
            for name, reading in readings.items():
                t0 = time.perf_counter()
                psi = task.psi(reading, n_ep)
                ctrl = make_open_controller(cfg, plan, reward, PLANNER[name], H, net=nets.get(name),
                                            knot_spacing=cc["knot_spacing"])
                st = run_open_episodes(real, reward, ctrl, x0, psi, max_steps, stop_on_success=False)
                on = (st.final_open - goal_m).abs() <= args.tol_cm / 100
                s = st.summary(real.dt)
                row = {"instruction": e["id"], "truth_fraction": truth, "controller": name, "H": H,
                       "reading": json.dumps(Reading.to_dict(reading)),
                       "agreement": agree if name.endswith("LLM") else "",
                       "success_rate": s["success_rate"], "on_target_rate": on.float().mean().item(),
                       "median_final_open_cm": s["median_final_open_cm"], "target_cm": 100 * goal_m,
                       "grasped_rate": s["grasped_rate"], "grasped_travel_frac": s["grasped_travel_frac"],
                       "seed": seed, "episodes": n_ep, "max_steps": max_steps,
                       "translations": Path(args.translations).name,
                       "ckpt": str(args.ckpt or cc["value_ckpt"]) if name.startswith("V") else ""}
                rows.append(row)
                episodes += [{"instruction": e["id"], "controller": name, "H": H, "seed": seed, "episode": i,
                              "success": int(st.success[i]), "on_target": int(on[i]),
                              "final_open_cm": round(100 * st.final_open[i].item(), 2),
                              "grasped": int(st.grasped[i])} for i in range(n_ep)]
                print(f"H={H:3d} {e['id']:15s} {name:11s} on target {row['on_target_rate']:.2f}  "
                      f"success {row['success_rate']:.2f}  open {row['median_final_open_cm']:4.1f} cm "
                      f"(target {100 * goal_m:4.1f})  ({time.perf_counter() - t0:.0f}s)", flush=True)
                write_csv(rows, out / "results.csv")
                write_csv(episodes, out / "episodes.csv")
                atomic_save({"rows": rows, "episodes": episodes, "meta": tr["meta"]}, out / "runs.pt")
    real.cfg.target_open = base_target
    if rows:
        plot(rows, out)
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
