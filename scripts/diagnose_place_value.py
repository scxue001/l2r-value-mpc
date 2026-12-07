"""Compare Task C's sampled plan with demonstration, feedback and hold windows.

Run from the repository with the local demonstrations and value checkpoints:
    python scripts/diagnose_place_value.py --threads 1 --out results/place_diagnostics

Every candidate is simulated on the planner model. MPPI starts from the
zero-control nominal independently for each demonstration state. Its sampled
range and spline parameterization come from the normal evaluation controller.
The comparison does not estimate the global optimum or closed-loop success.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mujoco
import torch

from rloc.core.demos import Demos
from rloc.core.value_net import EnsembleValueNet
from rloc.envs.panda_drawer_place import SCENE
from rloc.eval.common import ROOT, load_config, seeded
from rloc.eval.place import load_place_value, make_place_controller, make_place_envs, place_controller_psi
from rloc.runtime import setup_threads

CANDIDATES = ("demo", "scripted_feedback", "mppi_best", "hold")
OBJECTIVES = {"goal_only": "V + goal only", "l2r": "V + L2R"}
TIE_ATOL = 1e-5


@dataclass(frozen=True)
class Window:
    episode: int  # index within the successful-only Demos tensors
    step: int
    phase: str


def select_windows(demos, phase_of, horizon, per_phase, seed):
    """Sample without replacement within each phase, keeping complete action windows."""
    pools = defaultdict(list)
    for episode, length in enumerate(demos.length.tolist()):
        for step in range(length - horizon + 1):
            phase = phase_of(demos.traj[episode, step])
            pools[phase].append(Window(episode, step, phase))
    gen = seeded(seed)
    selected = []
    for phase, pool in sorted(pools.items()):
        picks = torch.randperm(len(pool), generator=gen)[:per_phase].tolist()
        selected.extend(pool[i] for i in picks)
    return selected, {phase: len(pool) for phase, pool in sorted(pools.items())}


def feedback_controls(step, act, x, psi, horizon):
    """Generate an open-loop sequence by rolling out the scripted feedback policy."""
    controls = []
    for _ in range(horizon):
        u = act(x, psi)
        controls.append(u)
        x = step(x, u)
    return torch.stack(controls, dim=1)


def score_candidates(mppi, x, controls, psi):
    """Return MPPI's rollout and its post-transition stage/terminal components."""
    states, total = mppi.rollout(x, controls, psi)
    stage = mppi.stage_cost_fn(states[:, :, 1:], controls, psi[:, None, None]).sum(dim=-1)
    terminal = mppi.terminal_cost_fn(states[:, :, -1], psi[:, None])
    torch.testing.assert_close(stage + terminal, total, rtol=1e-5, atol=TIE_ATOL)
    return states, total, stage, terminal


def physical_metrics(env, x):
    box = x[..., env.sl_box_pos]
    return {
        "palm_to_block_m": (x[..., env.sl_palm] - box).norm(dim=-1),
        "block_to_slot_m": env.block_rel_slot(x).norm(dim=-1),
        "block_height_m": box[..., 2],
        "gripper_opening": env.gripper_opening(x),
        "bilateral_finger_contact": env.grasped(x),
        "placed": env.placed(x),
    }


def terminal_stats(value, x, psi):
    if not isinstance(value.net, EnsembleValueNet):
        costs = value(x, psi)
        return costs, torch.zeros_like(costs)
    member_values = value.member_values(x, psi)
    return member_values.mean(0), member_values.std(0, unbiased=False)


def win_shares(costs):
    tied = costs <= costs.min() + TIE_ATOL
    return (tied / tied.sum()).tolist()


@torch.no_grad()
def evaluate_setting(cfg, env, reward, scripted, demos, source_ids, windows, value, horizon, objective, seed):
    mppi = make_place_controller(cfg, env, reward, OBJECTIVES[objective], horizon, net=value, seed=seed).mppi
    psi = place_controller_psi(cfg, reward, OBJECTIVES[objective], 1)
    stride = demos.ctrl.shape[1]
    rows = []
    for entry in windows:
        e, t = entry.episode, entry.step
        source_id = source_ids[e]
        x = demos.traj[e, t:t + 1]
        demo_u = demos.ctrl[e, t:t + horizon].unsqueeze(0)
        scripted_u = feedback_controls(env.step, scripted.act, x, psi, horizon)
        state_seed = seed + source_id * stride + t
        mppi.gen.manual_seed(state_seed)
        result = mppi.optimize(x, psi)
        controls = torch.stack((demo_u, scripted_u, result.best_controls, torch.zeros_like(demo_u)), dim=1)
        states, total, stage, terminal = score_candidates(mppi, x, controls, psi)
        mppi_idx = CANDIDATES.index("mppi_best")
        torch.testing.assert_close(total[:, mppi_idx], result.best_cost, rtol=1e-5, atol=TIE_ATOL)
        ends = states[0, :, -1]
        v_mean, v_std = terminal_stats(value, ends, psi)
        before = physical_metrics(env, x[0])
        after = physical_metrics(env, ends)
        total_wins, stage_wins = win_shares(total[0]), win_shares(stage[0])
        demo_path_error = (states[0, 0] - demos.traj[e, t:t + horizon + 1]).abs().max()
        for i, candidate in enumerate(CANDIDATES):
            rows.append({
                "objective": objective, "horizon": horizon, "phase": entry.phase,
                "episode": source_id, "step": t, "mppi_seed": state_seed, "candidate": candidate,
                "total": total[0, i].item(), "stage": stage[0, i].item(), "terminal": terminal[0, i].item(),
                "terminal_mean": v_mean[i].item(), "terminal_std": v_std[i].item(),
                "total_win_share": total_wins[i], "stage_win_share": stage_wins[i],
                "total_minus_hold": (total[0, i] - total[0, -1]).item(),
                "demo_path_max_abs_error": demo_path_error.item() if candidate == "demo" else None,
                "mppi_reported_best_cost": result.best_cost.item() if candidate == "mppi_best" else None,
                **{f"{name}_before": metric.item() for name, metric in before.items()},
                **{f"{name}_after": metric[i].item() for name, metric in after.items()},
            })
    return rows, asdict(mppi.cfg)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        key = row["checkpoint"], row["objective"], row["horizon"], row["candidate"]
        for phase in (row["phase"], "all"):
            groups[(*key, phase)].append(row)
    components = ("total", "stage", "terminal", "terminal_mean", "terminal_std", "total_minus_hold",
                  "total_win_share", "stage_win_share")
    metrics = ("palm_to_block_m", "block_to_slot_m", "block_height_m", "gripper_opening",
               "bilateral_finger_contact", "placed")
    for (checkpoint, objective, horizon, candidate, phase), group in sorted(groups.items()):
        yield {
            "checkpoint": checkpoint, "objective": objective, "horizon": horizon,
            "phase": phase, "candidate": candidate, "states": len(group),
            **{f"{key}_mean": mean(row[key] for row in group) for key in components},
            **{f"{key}_change_mean": mean(row[f"{key}_after"] - row[f"{key}_before"] for row in group)
               for key in metrics},
        }


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fingerprint(path):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": digest}


def positive_int(raw):
    n = int(raw)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/panda_drawer_place.yaml")
    ap.add_argument("--demos", type=Path, help="default: demos.path from the config")
    ap.add_argument("--ckpt", nargs="+", type=Path,
                    default=[ROOT / f"checkpoints/value_place_r{i}.pt" for i in (30, 40)])
    ap.add_argument("--horizon", nargs="+", type=positive_int, default=[5, 10])
    ap.add_argument("--objective", nargs="+", choices=OBJECTIVES, default=list(OBJECTIVES))
    ap.add_argument("--states-per-phase", type=positive_int, default=8)
    ap.add_argument("--state-seed", type=int, default=123)
    ap.add_argument("--mppi-seed", type=int, default=456)
    ap.add_argument("--threads", type=positive_int, default=1)
    ap.add_argument("--out", type=Path, default=ROOT / "results/place_diagnostics")
    args = ap.parse_args()

    t0 = time.perf_counter()
    threads = setup_threads(args.threads)
    cfg = load_config(args.config)
    demos_path = args.demos or ROOT / cfg["demos"]["path"]
    data = torch.load(demos_path, map_location="cpu", weights_only=False)
    keep = data["success"].bool()
    demos = Demos(*(data[key][keep] for key in ("traj", "ctrl", "length", "targets")))
    source_ids = keep.nonzero(as_tuple=True)[0].tolist()
    if len(set(p.stem for p in args.ckpt)) != len(args.ckpt):
        ap.error("checkpoint filename stems must be unique")

    env, real, reward = make_place_envs(cfg, n_threads=threads)
    real.close()
    try:
        scripted = make_place_controller(cfg, env, reward, "scripted")
        # Keep the same state IDs for separate invocations at H=5 and H=10.
        selection_horizon = max(10, max(args.horizon))
        windows, pools = select_windows(demos, lambda x: scripted._phase(x)[0], selection_horizon,
                                        args.states_per_phase, args.state_seed)
        if not windows:
            ap.error(f"no successful demonstrations contain a {selection_horizon}-step action window")
        print(f"Selected {len(windows)} states from phase pools {pools}", flush=True)
        rows, settings = [], []
        for checkpoint in args.ckpt:
            value = load_place_value(checkpoint, env, reward)
            for horizon in dict.fromkeys(args.horizon):
                for objective in dict.fromkeys(args.objective):
                    start = time.perf_counter()
                    records, sampling = evaluate_setting(cfg, env, reward, scripted, demos, source_ids, windows, value,
                                                         horizon, objective, args.mppi_seed)
                    rows.extend({"checkpoint": checkpoint.stem, **r} for r in records)
                    seconds = time.perf_counter() - start
                    settings.append({"checkpoint": checkpoint.stem, "horizon": horizon, "objective": objective,
                                     "mppi": sampling, "seconds": seconds})
                    print(f"{checkpoint.stem}, H={horizon}, {objective}, {len(windows)} states in {seconds:.2f}s",
                          flush=True)
        model = asdict(env.cfg)
    finally:
        env.close()

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "rollouts.csv", rows)
    write_csv(args.out / "summary.csv", list(summarize(rows)))
    metadata = {
        "objective": "sum of stage_cost(x[t+1], u[t], psi) plus value(x[H], psi)",
        "phase_classifier": "ScriptedPlaceController._phase",
        "mppi_initialization": "cold start at midpoint of the action bounds, seed reset per state",
        "mppi_seed_rule": "base seed + source episode index * demonstration action array width + step",
        "tie_atol": TIE_ATOL,
        "tie_rule": "share one win equally across candidates within tie_atol of the minimum",
        "config": fingerprint(args.config), "demos": fingerprint(demos_path),
        "checkpoints": {p.stem: fingerprint(p) for p in args.ckpt},
        "scene_xml": [fingerprint(p) for p in (SCENE, SCENE.parent / "drawer.xml",
                                                SCENE.parent / "franka_emika_panda/panda.xml")],
        "source": [fingerprint(ROOT / p) for p in ("scripts/diagnose_place_value.py", "rloc/core/demos.py",
                                                  "rloc/envs/panda_drawer_place.py", "rloc/eval/place.py",
                                                  "rloc/core/mppi.py", "rloc/core/value_net.py",
                                                  "rloc/core/reward_api.py")],
        "bilateral_finger_contact": "both fingers touch the block at the measured instant (env.grasped)",
        "placed": "instantaneous placement condition (env.placed)",
        "demos_controller": data.get("controller"), "successful_demos": len(demos),
        "state_seed": args.state_seed, "mppi_seed": args.mppi_seed,
        "states_per_phase": args.states_per_phase, "selection_horizon": selection_horizon,
        "phase_pool_sizes": pools,
        "states": [{"episode": source_ids[w.episode], "step": w.step, "phase": w.phase} for w in windows],
        "settings": settings, "model": model, "threads": threads,
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "mujoco": mujoco.__version__},
        "seconds": time.perf_counter() - t0,
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote {len(rows)} rollouts to {args.out} in {metadata['seconds']:.2f}s")


if __name__ == "__main__":
    main()
