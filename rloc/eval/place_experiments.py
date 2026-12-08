"""Paired checkpoint selection and held-out controller comparisons for task C."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
import re
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

import mujoco
import numpy as np
import torch
import yaml

from rloc.eval.common import ROOT, seeded
from rloc.eval.place import (
    PLACE_CONTROLLERS,
    knots_for,
    load_place_value,
    make_place_controller,
    make_place_envs,
    parse_regularizers,
    place_controller_psi,
    run_place_episodes,
)
from rloc.runtime import setup_threads

SEED_OFFSETS = {"selection": 900, "heldout": 500}
TRAINING_EVAL_SEED_OFFSET = 100
SUSTAINED_CONTACT_STEPS = 3
ABOVE_SLOT_RADIUS_M = 0.06
ABOVE_SLOT_HEIGHT_M = 0.03
PROGRESS = (
    "success",
    "in_drawer_without_success",
    "above_slot_without_reaching_drawer",
    "lifted_without_reaching_slot",
    "sustained_bilateral_contact_without_lift",
    "block_contact_without_sustained_bilateral_contact",
    "no_block_contact",
)


@dataclass(frozen=True)
class Candidate:
    controller: str
    H: int | None
    ckpt: str | None = None


def add_experiment_args(parser: argparse.ArgumentParser, mode: str) -> None:
    parser.add_argument("--config", type=Path, default=ROOT / "configs/panda_drawer_place.yaml")
    parser.add_argument("--horizons", "--horizon", default="5", help="comma-separated planning horizons")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--threads", type=int, help="CPU threads (default: the job's allocation)")
    parser.add_argument("--seed", type=int, help=f"start-state seed (default: eval.seed + {SEED_OFFSETS[mode]})")
    parser.add_argument("--controller-seed", type=int, help="common MPPI seed (default: eval.seed + 1)")
    parser.add_argument("--fidelity", choices=["real", "plan"], default="real", help="episode dynamics model")
    parser.add_argument("--regularizer", nargs="*", default=[], metavar="PENALTY=WEIGHT",
                        help="fixed planner regularizers for every MPC controller, e.g. hand_tilt=5")
    parser.add_argument("--kappa", type=float, default=None,
                        help="override the value ensemble's pessimism kappa (V = mean + kappa * std) at evaluation")


def parse_grid(args, value_only: bool = False) -> tuple[list[str], list[int]]:
    names = list(dict.fromkeys(name.strip() for name in args.controllers.split(",")))
    allowed = [name for name in PLACE_CONTROLLERS if not value_only or name.startswith("V + ")]
    if any(name not in allowed for name in names):
        raise ValueError(f"choose controllers from {allowed}")
    horizons = list(dict.fromkeys(int(h) for h in args.horizons.split(",")))
    if min(horizons) < 1:
        raise ValueError("horizons must be positive")
    return names, horizons


def snapshot_round(path: str | None) -> int | None:
    match = re.search(r"_r(\d+)$", Path(path).stem) if path else None
    return int(match.group(1)) if match else None


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def start_state_ids(x0: torch.Tensor) -> list[str]:
    """Identify paired rows by sampled index and a hash of the exact initial state."""
    return [f"{i:04d}-{hashlib.sha256(x.numpy().tobytes()).hexdigest()[:16]}" for i, x in enumerate(x0)]


def source_hashes() -> dict[str, str]:
    files = [
        "rloc/eval/place_experiments.py",
        "rloc/eval/place.py",
        "rloc/eval/common.py",
        "rloc/envs/panda_drawer_place.py",
        "rloc/envs/base.py",
        "rloc/core/mppi.py",
        "rloc/core/reward_api.py",
        "rloc/core/value_net.py",
        "rloc/runtime.py",
        "assets/panda_drawer_place.xml",
        "assets/drawer.xml",
    ]
    meshes = ROOT / "assets/franka_emika_panda"
    files.extend(
        str(path.relative_to(ROOT))
        for path in sorted(meshes.rglob("*"))
        if path.suffix in {".xml", ".stl", ".obj", ".png"}
    )
    return {path: file_hash(ROOT / path) for path in files}


@torch.no_grad()
def episode_records(env, reward, stats, goal_psi, ids: list[str]) -> list[dict]:
    """Score active steps only. The runner repeats terminal states to pad batched trajectories."""
    states = stats.traj
    T = stats.ctrl.shape[1]
    timeline = torch.arange(T + 1)
    drop = env.dropped(states)
    first_drop = torch.where(drop[:, 1:], timeline[1:], T + 1).amin(dim=1)
    end = torch.minimum(stats.steps.clamp(max=T), first_drop)
    valid = timeline <= end[:, None]
    dropped = first_drop <= end

    contact = ~env.released(states) & valid
    bilateral = env.grasped(states) & valid
    windows = bilateral.unfold(1, SUSTAINED_CONTACT_STEPS, 1).all(-1) if T + 1 >= SUSTAINED_CONTACT_STEPS else None
    sustained = windows.any(1) if windows is not None else torch.zeros_like(stats.success)
    drawer_floor = env.in_drawer(states) & valid
    in_drawer = drawer_floor.any(1)
    released_in_drawer = (drawer_floor & env.released(states)).any(1)
    slot_rel = env.block_rel_slot(states)
    above_slot = (
        (slot_rel[..., :2].norm(dim=-1) <= ABOVE_SLOT_RADIUS_M) & (slot_rel[..., 2] >= ABOVE_SLOT_HEIGHT_M) & valid
    ).any(1)
    palm_dist = (states[..., env.sl_palm] - states[..., env.sl_box_pos]).norm(dim=-1)
    box_z = states[..., env.sl_box_pos][..., 2]
    task_cost = reward.stage_cost(env, states[:, 1:], stats.ctrl, goal_psi[:, None])
    goal_cost = torch.where(valid[:, 1:], task_cost, 0).sum(1)
    any_contact = contact.any(1)
    phases = torch.stack((stats.success, in_drawer, above_slot, stats.lifted, sustained, any_contact), dim=-1)
    # Use the furthest observed milestone, regardless of skipped or transient earlier stages.
    progress = torch.where(phases, torch.arange(len(PROGRESS) - 1), len(PROGRESS) - 1).amin(1)
    return [
        {
            "episode_id": episode_id,
            "episode_index": i,
            "success": bool(stats.success[i]),
            "steps": int(end[i]),
            "seconds": int(end[i]) * env.dt,
            "block_contact": bool(any_contact[i]),
            "both_finger_contact": bool(bilateral[i].any()),
            "sustained_bilateral_contact": bool(sustained[i]),
            "lifted": bool(stats.lifted[i]),
            "above_slot": bool(above_slot[i]),
            "in_drawer": bool(in_drawer[i]),
            "released_in_drawer": bool(released_in_drawer[i]),
            "dropped": bool(dropped[i]),
            "progress": PROGRESS[int(progress[i])],
            "final_dist_cm": float(stats.final_dist[i]) * 100,
            "closest_palm_block_cm": float(palm_dist[i].masked_fill(~valid[i], torch.inf).min()) * 100,
            "max_block_rise_cm": float(box_z[i].masked_fill(~valid[i], -torch.inf).max() - box_z[i, 0]) * 100,
            "max_tilt_deg": float(stats.max_tilt[i]),
            "table_steps": int(stats.table_steps[i]),
            "cabinet_steps": int(stats.cabinet_steps[i]),
            "goal_only_cost": float(goal_cost[i]),
            "controller_stage_cost": float(stats.cost[i]),
        }
        for i, episode_id in enumerate(ids)
    ]


def summarize(rows: list[dict]) -> dict:
    values = lambda name: (r[name] for r in rows)  # noqa: E731
    success_seconds = [r["seconds"] for r in rows if r["success"]]
    return {
        **{
            f"{field}_rate": mean(values(field))
            for field in ("success", "block_contact", "both_finger_contact", "sustained_bilateral_contact",
                          "lifted", "above_slot", "in_drawer", "released_in_drawer", "dropped")
        },
        "mean_time_success": mean(success_seconds) if success_seconds else None,
        "median_final_dist_cm": median(values("final_dist_cm")),
        "median_closest_palm_block_cm": median(values("closest_palm_block_cm")),
        "mean_max_tilt_deg": mean(values("max_tilt_deg")),
        "mean_table_steps": mean(values("table_steps")),
        "mean_cabinet_steps": mean(values("cabinet_steps")),
        "mean_goal_only_cost": mean(values("goal_only_cost")),
        "mean_controller_stage_cost": mean(values("controller_stage_cost")),
        **{f"n_{phase}": sum(r["progress"] == phase for r in rows) for phase in PROGRESS},
    }


def resume_results(path: Path, manifest: dict, exports: tuple[Path, Path]) -> dict:
    if not path.exists():
        if any(export.exists() for export in exports):
            raise ValueError(f"{path} is missing for existing CSV results; use a new --out")
        return {}
    saved = json.loads(path.read_text())
    previous = saved["manifest"]
    mismatches = sorted(key for key in previous.keys() | manifest.keys() if previous.get(key) != manifest.get(key))
    if mismatches:
        raise ValueError(f"cannot resume {path}; experiment differs in {', '.join(mismatches)}; use a new --out")
    return saved["results"]


@contextmanager
def atomic_text(path: Path):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def export_results(results: dict, out: Path, episodes_out: Path) -> None:
    summaries = [result["summary"] for result in results.values()]
    episodes = [row for result in results.values() for row in result["episodes"]]
    for path, rows in ((out, summaries), (episodes_out, episodes)):
        if rows:
            with atomic_text(path) as stream:
                writer = csv.DictWriter(stream, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


def save_results(path: Path, manifest: dict, results: dict) -> None:
    with atomic_text(path) as stream:
        json.dump({"manifest": manifest, "results": results}, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run_experiment(
    args, mode: str, candidates: list[Candidate], out: Path,
) -> dict:
    if args.episodes < 1 or args.max_steps < 1 or (args.threads is not None and args.threads < 1):
        raise ValueError("episodes, max steps and threads must be positive")

    config_bytes = args.config.read_bytes()
    cfg = yaml.safe_load(config_bytes)
    regularizers = parse_regularizers(getattr(args, "regularizer", None) or [])
    if regularizers:
        cfg["regularizers"] = regularizers
    base_seed = cfg["eval"]["seed"]
    seed = base_seed + SEED_OFFSETS[mode] if args.seed is None else args.seed
    controller_seed = base_seed + 1 if args.controller_seed is None else args.controller_seed
    training_eval_seed = cfg.get("value", {}).get("seed", 0) + TRAINING_EVAL_SEED_OFFSET
    other_seed = next(base_seed + offset for split, offset in SEED_OFFSETS.items() if split != mode)
    if seed in {training_eval_seed, other_seed}:
        raise ValueError("start-state seed conflicts with the training evaluation or the other evaluation split")
    threads = setup_threads(args.threads)
    checkpoints = {ckpt: file_hash(Path(ckpt)) for ckpt in sorted({c.ckpt for c in candidates if c.ckpt})}
    manifest = {
        "version": 1,
        "mode": mode,
        "seed": seed,
        "controller_seed": controller_seed,
        "training_eval_seed": training_eval_seed,
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "fidelity": args.fidelity,
        "planner_fidelity": "plan",
        "threads": threads,
        "mppi": cfg["mppi"],
        "knot_spacing": 5,
        "sustained_bilateral_contact_steps": SUSTAINED_CONTACT_STEPS,
        "above_slot_radius_m": ABOVE_SLOT_RADIUS_M,
        "above_slot_height_m": ABOVE_SLOT_HEIGHT_M,
        "config_path": str(args.config.resolve()),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "checkpoint_sha256": checkpoints,
        "source_sha256": source_hashes(),
        "runtime": {"torch": str(torch.__version__), "mujoco": mujoco.__version__, "numpy": np.__version__,
                    "machine": platform.machine(), "system": platform.system()},
        "candidates": [asdict(candidate) for candidate in candidates],
    }
    if getattr(args, "kappa", None) is not None:  # only when set, so earlier manifests still resume
        manifest["value_kappa"] = args.kappa
    if regularizers:
        manifest["regularizers"] = regularizers
    out.parent.mkdir(parents=True, exist_ok=True)
    path = out.with_suffix(".manifest.json")
    episodes_out = out.with_suffix(".episodes.csv")
    with out.with_suffix(".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another process is writing {out}") from exc
        results = resume_results(path, manifest, (out, episodes_out))
        if not path.exists():
            save_results(path, manifest, results)
        export_results(results, out, episodes_out)
        pending = [(str(i), c) for i, c in enumerate(candidates) if str(i) not in results]
        if pending:
            plan, real, reward = make_place_envs(cfg, n_threads=threads)
            try:
                env = real if args.fidelity == "real" else plan
                x0 = env.sample_start_states(args.episodes, seeded(seed))
                ids = start_state_ids(x0)
                if any([row["episode_id"] for row in run["episodes"]] != ids for run in results.values()):
                    raise ValueError(f"sampled start states differ from completed runs in {path}; use a new --out")
                goal_psi = place_controller_psi(cfg, reward, "goal only", len(x0))
                print(f"{mode} seed={seed}, MPPI seed={controller_seed}, {args.fidelity} model, "
                      f"{len(x0)} episodes, {args.max_steps} steps, {threads} threads", flush=True)
                loaded_path = None
                net = None
                for key, candidate in pending:
                    ckpt, name, H = candidate.ckpt, candidate.controller, candidate.H
                    if ckpt and ckpt != loaded_path:
                        net = load_place_value(ckpt, plan, reward, kappa=getattr(args, "kappa", None))
                        if file_hash(Path(ckpt)) != checkpoints[ckpt]:
                            raise ValueError(f"checkpoint changed during evaluation: {ckpt}")
                        loaded_path = ckpt
                    ctrl = make_place_controller(cfg, plan, reward, name, H or 5, net=net, seed=controller_seed,
                                                 knot_spacing=manifest["knot_spacing"])
                    psi = place_controller_psi(cfg, reward, name, len(x0))
                    t0 = time.perf_counter()
                    stats = run_place_episodes(env, reward, ctrl, x0, psi, args.max_steps)
                    wall = time.perf_counter() - t0
                    rows = episode_records(env, reward, stats, goal_psi, ids)
                    meta = {
                        "mode": mode, "ckpt": ckpt, "round": snapshot_round(ckpt), "controller": name, "H": H,
                        "fidelity": args.fidelity, "seed": seed, "controller_seed": controller_seed,
                    }
                    summary = {
                        **meta, "episodes": len(rows), "max_steps": args.max_steps, "threads": threads,
                        "planner_samples": cfg["mppi"]["num_samples"] if H else None,
                        "planner_iterations": cfg["mppi"]["num_iters"] if H else None,
                        "planner_knots": knots_for(H, manifest["knot_spacing"]) if H else None,
                        "batch_control_steps": stats.ctrl.shape[1], "batch_wall_seconds": wall, **summarize(rows),
                    }
                    results[key] = {"summary": summary, "episodes": [{**meta, **row} for row in rows]}
                    save_results(path, manifest, results)
                    export_results(results, out, episodes_out)
                    print(f"{Path(ckpt).name if ckpt else '-':24s} {name:14s} H={H or '-'}  "
                          f"success {summary['success_rate']:.0%}  lift {summary['lifted_rate']:.0%}  "
                          f"median slot distance {summary['median_final_dist_cm']:.1f} cm  batch {wall:.1f}s",
                          flush=True)
            finally:
                plan.close()
                real.close()
    return results
