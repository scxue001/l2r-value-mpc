"""Fitted value iteration for task C (Panda puts a block in a drawer).

One network V(x; psi) for every weight setting of the task-C reward, with
palm_to_block = 0 (goal-only reward) and > 0 (the reward an L2R template
writes).  The recipe is task A's (scripts/train_value_push.py): a pessimistic
ensemble, on-policy states with a replay buffer, closed-loop returns, and
scripted demonstrations (scripts/collect_place_demos.py, run it first) that
seed the state mix, the anchor states and, before round 1, a fit of V to their
costs.

Every value.eval_every rounds: closed-loop success of the short-horizon MPC
with V as terminal cost (goal-only reward, real model), how often it grasps
and lifts the block, the Bellman residual on held-out states and how well V
matches the demonstrations' remaining cost.

Outputs: checkpoints/value_place.pt (the network), checkpoints/value_place.resume.pt
(full training state, written after every round), checkpoints/value_place_r<k>.pt
(a copy at every evaluated round k), results/place_value/{learning_curve.png, history.csv}

Usage: python scripts/train_value_place.py [--config configs/panda_drawer_place.yaml] [--iterations N]
       [--features place_v1|place_v2] [--threads N] [--resume | --resume-from PATH]
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv
import fcntl
import hashlib
import json
import os
import tempfile
import time
from contextlib import contextmanager
from functools import wraps

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from rloc.core.demos import Demos
from rloc.core.fvi import FittedValueIteration, FVIConfig
from rloc.core.mppi import MPPIConfig
from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded
from rloc.eval.place import (make_place_controller, make_place_envs, make_place_psi, make_place_value,
                             make_value_psi_sampler, parse_regularizers, place_normalization_states,
                             planner_stage_cost, run_place_episodes)
from rloc.runtime import atomic_save, setup_threads


def fvi_config(vc: dict) -> FVIConfig:
    return FVIConfig(
        iterations=vc["iterations"], states_per_iter=vc["states_per_iter"],
        target=MPPIConfig(horizon=vc["target_horizon"], num_samples=vc["target_samples"],
                          num_iters=vc["target_iters"], noise_sigma=vc["noise_sigma"], update="best",
                          num_knots=vc.get("target_knots")),
        target_chunk=vc["target_chunk"], train_steps=vc["train_steps"], batch_size=vc["batch_size"],
        lr=vc["lr"], weight_decay=vc["weight_decay"], anchor_weight=vc["anchor_weight"],
        anchor_states=vc["anchor_states"], rollout_frac=vc["rollout_frac"], rollout_starts=vc["rollout_starts"],
        rollout_steps=vc["rollout_steps"], rollout_horizon=vc["rollout_horizon"],
        rollout_buffer=vc["rollout_buffer"], return_states=vc.get("return_states", 0),
        return_weight=vc.get("return_weight", 0.5), demo_frac=vc.get("demo_frac", 0.0),
        demo_return_weight=vc.get("demo_return_weight", 0.0), seed=vc["seed"], normalize=False)


def file_identity(path: Path) -> dict:
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return {"path": str(path.resolve()), "sha256": digest}


@contextmanager
def atomic_text(path: Path):
    with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent,
                                     prefix=f".{path.name}.", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
        try:
            yield f
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path: Path, data: dict) -> None:
    with atomic_text(path) as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


@contextmanager
def run_lock(path: Path):
    with path.open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process is using {path.parent}") from None
        yield


def validate_resume(resume: dict) -> int:
    fvi = resume["fvi"]
    rows, history = resume["rows"], fvi["history"]
    for key in ("net", "opt", "frozen", "gen", "buf_x", "buf_p"):
        if key not in fvi:
            raise ValueError(f"resume checkpoint is missing fvi.{key}")
    expected = list(range(1, len(rows) + 1))
    if [r["iteration"] for r in rows] != expected or [r["iteration"] for r in history] != expected:
        raise ValueError("resume checkpoint histories must contain the same consecutive rounds")
    if rows and fvi["frozen"] is None:
        raise ValueError("resume checkpoint is missing the frozen network")
    return len(rows)


def write_history(path: Path, rows: list[dict]) -> None:
    keys = ["iteration", *sorted({k for row in rows for k in row} - {"iteration"})]
    with atomic_text(path) as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def time_training(fvi: FittedValueIteration) -> dict:
    times = {"rollout_s": 0.0, "training_targets_s": 0.0, "fit_s": 0.0}

    def timed(method, key):
        @wraps(method)
        def call(*args, **kwargs):
            start = time.perf_counter()
            try:
                return method(*args, **kwargs)
            finally:
                times[key] += time.perf_counter() - start

        return call

    fvi.closed_loop = timed(fvi.closed_loop, "rollout_s")
    fvi.compute_targets = timed(fvi.compute_targets, "training_targets_s")
    fvi.fit = timed(fvi.fit, "fit_s")
    return times


DEMO_PHASES = ("approach", "descend", "close", "lift", "carry", "lower", "release", "retreat")


def build_demo_phase_pools(
    cfg: dict, plan, demos: Demos, phases: list[str],
) -> dict[str, torch.Tensor]:
    """Group valid demonstration state indices by ScriptedPlaceController._phase."""
    scripted = make_place_controller(cfg, plan, plan.default_reward(), "scripted")
    states = demos.states()
    grouped: dict[str, list[int]] = {phase: [] for phase in phases}
    for i in range(len(states)):
        phase = scripted._phase(states[i])[0]
        if phase in grouped:
            grouped[phase].append(i)
    missing = [phase for phase, idx in grouped.items() if not idx]
    if missing:
        raise ValueError(f"no demonstration states found for phases: {missing}")
    return {phase: torch.tensor(idx, dtype=torch.long) for phase, idx in grouped.items()}


def sample_rollout_starts(
    plan, demos: Demos | None, n: int, gen: torch.Generator,
    demo_start_frac: float = 0.0, demo_start_range: tuple[float, float] = (0.0, 1.0),
    phase_pools: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Mix fresh episode starts with intermediate demonstration states for partial rollouts."""
    n_demo = int(round(demo_start_frac * n)) if demos is not None and demo_start_frac > 0 else 0
    parts = []
    if n - n_demo > 0:
        parts.append(plan.sample_start_states(n - n_demo, gen, settle_steps=0))
    if n_demo > 0:
        if phase_pools is not None:
            names = list(phase_pools)
            base, rem = divmod(n_demo, len(names))
            extra = set(torch.randperm(len(names), generator=gen)[:rem].tolist()) if rem else set()
            flat = []
            for i, name in enumerate(names):
                k = base + (1 if i in extra else 0)
                if k:
                    pool = phase_pools[name]
                    flat.append(pool[torch.randint(0, len(pool), (k,), generator=gen)])
            idx = torch.cat(flat)
            parts.append(demos.traj[demos._e[idx], demos._t[idx]])
        else:
            lo, hi = demo_start_range
            ep = torch.randint(0, len(demos), (n_demo,), generator=gen)
            lengths = demos.length[ep]
            t_lo = (lo * lengths.float()).floor().long().clamp(max=lengths - 1)
            t_hi = (hi * lengths.float()).ceil().long().clamp(max=lengths)
            t_hi = torch.maximum(t_hi, t_lo + 1)
            t = t_lo + (torch.rand(n_demo, generator=gen) * (t_hi - t_lo).float()).floor().long()
            parts.append(demos.traj[ep, t])
    return parts[0] if len(parts) == 1 else torch.cat(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/panda_drawer_place.yaml"))
    ap.add_argument("--out", help="results directory (default: results/place_value)")
    ap.add_argument("--ckpt", help="network checkpoint (default: checkpoints/value_place.pt)")
    ap.add_argument("--iterations", type=int, default=None, help="overrides value.iterations")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: the job's allocation)")
    resume_group = ap.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", action="store_true", help="continue from <ckpt>.resume.pt")
    resume_group.add_argument("--resume-from", type=Path,
                              help="fork a full training checkpoint to new --ckpt and --out destinations")
    ap.add_argument("--demos", default=None, help="demonstrations file (default: demos.path)")
    ap.add_argument("--demo-start-frac", type=float, default=0.0,
                    help="fraction of on-policy rollout starts sampled from successful demonstrations")
    ap.add_argument("--demo-start-range", type=float, nargs=2, default=[0.0, 1.0], metavar=("MIN", "MAX"),
                    help="normalized [MIN, MAX) step range within each demonstration episode for rollout starts")
    ap.add_argument("--demo-start-phases", nargs="+", choices=DEMO_PHASES, default=None,
                    help="stratify demonstration rollout starts equally across these manipulation phases")
    ap.add_argument("--reset-rollout-buffer", action="store_true",
                    help="with --resume-from, clear the inherited rollout replay buffer before continuing")
    ap.add_argument("--features", choices=["place_v1", "place_v2"], default=None,
                    help="value input features (default: value.features, else place_v1; place_v2 adds the hand "
                         "orientation relative to the block)")
    ap.add_argument("--regularizer", nargs="*", default=[], metavar="PENALTY=WEIGHT",
                    help="fixed planner regularizers for targets, rollouts and evaluation, e.g. hand_tilt=5")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override value.* settings, e.g. --set states_per_iter=256 eval_every=1 (for quick runs)")
    args = ap.parse_args()
    if args.resume_from is not None and (args.out is None or args.ckpt is None):
        ap.error("--resume-from requires explicit --ckpt and --out destinations")
    if args.reset_rollout_buffer and args.resume_from is None:
        ap.error("--reset-rollout-buffer requires --resume-from")
    if not 0.0 <= args.demo_start_frac <= 1.0:
        ap.error("--demo-start-frac must be in [0, 1]")
    if args.demo_start_phases and args.demo_start_frac <= 0.0:
        ap.error("--demo-start-phases requires --demo-start-frac > 0")
    lo, hi = args.demo_start_range
    if not (0.0 <= lo < hi <= 1.0):
        ap.error("--demo-start-range must satisfy 0 <= MIN < MAX <= 1")
    if args.threads is not None and args.threads < 1:
        ap.error("--threads must be positive")
    out = Path(args.out or ROOT / "results/place_value").resolve()
    ckpt = Path(args.ckpt or ROOT / "checkpoints/value_place.pt").resolve()
    maybe_mkdir(ckpt.parent)
    maybe_mkdir(out)
    with run_lock(ckpt.with_name(f".{ckpt.name}.lock")), run_lock(out / ".training.lock"):
        train(args, out, ckpt)


def train(args, out: Path, ckpt: Path):
    threads = setup_threads(args.threads)
    cfg = load_config(args.config)
    vc = cfg["value"]
    for kv in args.set:
        k, v = kv.split("=", 1)
        if k not in vc:
            sys.exit(f"unknown value setting {k!r}")
        vc[k] = type(vc[k])(v) if not isinstance(vc[k], bool) else v.lower() in ("1", "true", "yes")
    if args.iterations is not None:
        vc["iterations"] = args.iterations
    if args.features is not None:
        vc["features"] = args.features
    if args.regularizer:
        cfg["regularizers"] = parse_regularizers(args.regularizer)
    if vc["iterations"] < 1 or vc["eval_every"] < 1:
        sys.exit("value.iterations and value.eval_every must be positive")
    resume_path = ckpt.with_suffix(".resume.pt")
    history_path = out / "history.csv"
    provenance_path = out / "training_config.json"
    source = args.resume_from.resolve() if args.resume_from is not None else resume_path if args.resume else None
    resume = None
    fork = None
    if source is not None:
        if not source.is_file():
            sys.exit(f"resume checkpoint does not exist: {source}")
        if args.resume_from is not None:
            if source in (ckpt, resume_path.resolve(), history_path.resolve(), provenance_path.resolve(),
                          (out / "learning_curve.png").resolve()):
                sys.exit("--resume-from source and output artifacts must be different")
            snapshots = ckpt.parent.glob(f"{ckpt.stem}_r*{ckpt.suffix}")
            if any(p.exists() for p in (ckpt, resume_path, history_path, out / "learning_curve.png", *snapshots)):
                sys.exit("--resume-from needs new checkpoint and results destinations")
        with source.open("rb") as f:
            if args.resume_from is not None:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
                fork = {"path": str(source), "sha256": digest}
                f.seek(0)
            resume = torch.load(f, map_location="cpu", weights_only=False)
        start_round = validate_resume(resume)
        if start_round > vc["iterations"] or (fork is not None and start_round == vc["iterations"]):
            sys.exit(f"requested total iterations {vc['iterations']} cannot continue round {start_round}")
        if fork is not None:
            fork["round"] = start_round
            if args.reset_rollout_buffer:
                fork["reset_rollout_buffer"] = True
        else:
            fork = resume.get("provenance", {}).get("fork")

    demo_start_phases = list(dict.fromkeys(args.demo_start_phases)) if args.demo_start_phases else None
    use_demos = (
        any(vc.get(k, 0) > 0 for k in ("demo_frac", "pretrain_steps", "demo_anchor_frac"))
        or args.demo_start_frac > 0
    )
    dpath = ROOT / Path(args.demos or cfg["demos"]["path"]) if use_demos else None
    if dpath is not None and not dpath.is_file():
        sys.exit(f"{dpath} not found: collect it with python scripts/collect_place_demos.py "
                 "(or set value.demo_frac, demo_anchor_frac and pretrain_steps to 0)")
    provenance = {"config": cfg, "threads": threads, "fork": fork,
                  "demos": file_identity(dpath) if dpath is not None else None}
    if args.demo_start_frac > 0:
        provenance["demo_starts"] = (
            {"frac": float(args.demo_start_frac), "phases": demo_start_phases}
            if demo_start_phases is not None
            else {"frac": float(args.demo_start_frac),
                  "range": [float(args.demo_start_range[0]), float(args.demo_start_range[1])]}
        )
    previous = resume.get("provenance") if args.resume else None
    if previous is not None and fork is not None:
        prev_config = previous["config"]
        previous = {**previous, "config": {**prev_config,
                    "value": {**prev_config["value"], "iterations": vc["iterations"]}}}
        if provenance != previous:
            sys.exit("local resume config, threads or demonstrations differ from the checkpoint")
    if args.resume_from is not None and provenance_path.exists():
        if json.loads(provenance_path.read_text()) != provenance:
            sys.exit(f"existing run config differs: {provenance_path}")
    write_json(provenance_path, provenance)
    if args.resume_from is not None:
        if args.reset_rollout_buffer:
            resume["fvi"]["buf_x"] = None
            resume["fvi"]["buf_p"] = None
        # Commit the inherited state first so an interruption before the first
        # new round can resume locally with the same full training state.
        atomic_save({**resume, "provenance": provenance}, resume_path)
        write_history(history_path, resume["rows"])
    plan, real, reward = make_place_envs(cfg, n_threads=threads)
    print(f"threads {threads}" + (f", resuming after round {len(resume['fvi']['history'])}" if resume else ""),
          flush=True)

    features = vc.get("features", "place_v1")
    if features not in plan.VALUE_FEATURE_VERSIONS:
        sys.exit(f"unknown value.features {features!r}; known: {list(plan.VALUE_FEATURE_VERSIONS)}")
    if resume is not None and resume.get("features", "place_v1") != features:
        sys.exit(f"resume checkpoint uses features {resume.get('features', 'place_v1')!r}, config asks {features!r}")
    print(f"value features: {features}", flush=True)
    sample_psi = make_value_psi_sampler(cfg, reward)
    stage = planner_stage_cost(cfg, plan, reward)  # the task reward plus any fixed regularizers
    pool = plan.sample_states(vc["anchor_pool"], seeded(vc["seed"] + 10))  # arm states for the anchor
    i_palm = reward._slices["palm_to_block"][0]

    demos = None
    phase_pools = None
    if dpath is not None:
        demos = Demos.load(dpath)
        print(f"demonstrations: {len(demos)} successful episodes, {demos.num_states} states ({dpath})", flush=True)
        if demo_start_phases is not None:
            phase_pools = build_demo_phase_pools(cfg, plan, demos, demo_start_phases)
            counts = {phase: len(idx) for phase, idx in phase_pools.items()}
            print(f"demo start phase pools: {counts}", flush=True)

    def demo_psi(starts, g):  # the reward does not depend on where the block started
        return sample_psi(len(starts), g)

    def sample_demos(n, g):
        return demos.sample(n, g, demo_psi, stage)

    def goal_states(psi, g):
        n = len(psi)
        n_demo = int(round(vc.get("demo_anchor_frac", 0.0) * n)) if demos is not None else 0
        idx = torch.randint(0, len(pool), (n - n_demo,), generator=g)
        x = plan.place_in_drawer(pool[idx])
        if n_demo:  # final states of demonstrations: block in the drawer, hand withdrawn
            xd, _ = demos.final_states(n_demo, g)
            x = torch.cat([xd, x])
        psi = psi.clone()
        psi[:, i_palm] = 0.0  # with the palm term on, the cost in the drawer is not 0
        return x, psi

    def sample_starts(n, g):
        return sample_rollout_starts(plan, demos, n, g, args.demo_start_frac,
                                     tuple(args.demo_start_range), phase_pools)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(vc["seed"])
        net = make_place_value(plan, reward, vc["hidden"], vc["out_dim"], vc["min_std"],
                               members=vc.get("ensemble_members", 1), kappa=vc.get("ensemble_kappa", 1.0),
                               features=features)
    if resume is None:
        gn = seeded(vc["seed"] + 20)
        xn = place_normalization_states(plan, 1024, 64, 30, gn)
        pn = sample_psi(len(xn), seeded(vc["seed"] + 21))
        if demos is not None:  # grasping and carrying states the other states lack
            xd, pd, _ = demos.sample(2048, gn, demo_psi)
            xn, pn = torch.cat([xn, xd]), torch.cat([pn, pd])
        net.set_normalization(xn, pn)
    fvi = FittedValueIteration(plan, stage, net, fvi_config(vc), plan.sample_states, sample_psi,
                               goal_states=goal_states, sample_starts=sample_starts,
                               sample_demos=sample_demos if demos is not None else None)
    if resume is not None:
        fvi.load_state_dict(resume["fvi"])
        for group in fvi.opt.param_groups:
            group["lr"] = vc["lr"]
            group["weight_decay"] = vc["weight_decay"]
        print(f"optimizer hyperparameters: lr={fvi.opt.param_groups[0]['lr']:.2e}, "
              f"weight_decay={fvi.opt.param_groups[0]['weight_decay']:.2e}", flush=True)
    elif demos is not None and vc.get("pretrain_steps", 0) > 0:  # V_0 := fit to the demonstrations' costs
        t0 = time.perf_counter()
        xd, pd, gd = demos.sample(vc["pretrain_samples"], seeded(vc["seed"] + 30), demo_psi, stage)
        loss = fvi.pretrain(xd, pd, gd, vc["pretrain_steps"])
        print(f"pretrained on {len(xd)} demonstration states: loss {loss:.4f}, mean cost {gd.mean():.3f} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # fixed evaluation sets
    g = seeded(vc["seed"] + 100)
    x_eval = real.sample_start_states(vc["eval_episodes"], g)
    psi_eval = make_place_psi(reward, cfg["reward"]["goal_only"], vc["eval_episodes"])
    x_held = plan.sample_states(vc["heldout_states"], g)
    p_held = sample_psi(vc["heldout_states"], g)
    if demos is not None:  # fixed demonstration states with their remaining cost
        x_demo, p_demo, g_demo = demos.sample(1024, g, demo_psi, stage)

    rows = resume["rows"] if resume else []
    times = time_training(fvi)
    if args.resume:
        write_history(history_path, rows)

    def save(snapshot: bool = False):
        state = {"net_config": net.net.config(), "state_dict": net.net.state_dict(), "features": features,
                 "history": rows, "value_cfg": vc, "provenance": provenance}
        atomic_save(state, ckpt)
        if snapshot:
            atomic_save(state, ckpt.with_name(f"{ckpt.stem}_r{rows[-1]['iteration']}{ckpt.suffix}"))
        atomic_save({"fvi": fvi.state_dict(), "rows": rows, "provenance": provenance, "features": features},
                    resume_path)
        write_history(history_path, rows)

    def callback(log, net_):
        m = times.copy()
        if log.iteration % vc["eval_every"] == 0 or log.iteration == vc["iterations"]:
            t0 = time.perf_counter()
            with torch.no_grad():
                y = fvi.compute_targets(x_held, p_held)  # frozen copy == the net just fitted
                m["bellman_mae"] = (net_(x_held, p_held) - y).abs().mean().item()
            m["eval_bellman_s"] = time.perf_counter() - t0
            m["target_mean_heldout"] = y.mean().item()
            if demos is not None:
                with torch.no_grad():
                    v = net_(x_demo, p_demo)
                m["demo_corr"] = torch.corrcoef(torch.stack([v, g_demo]))[0, 1].item()
                m["demo_mae"] = (v - g_demo).abs().mean().item()
            if hasattr(net_, "member_values"):
                with torch.no_grad():
                    m["spread_heldout"] = net_.member_values(x_held, p_held).std(0).mean().item()
                    if demos is not None:
                        m["spread_demo"] = net_.member_values(x_demo, p_demo).std(0).mean().item()
            ctrl = make_place_controller(cfg, plan, reward, "V + goal only", vc["eval_horizon"], net=fvi.frozen,
                                         seed=1)
            rollout_start = time.perf_counter()
            st = run_place_episodes(real, reward, ctrl, x_eval, psi_eval, vc["eval_steps"])
            m["eval_rollout_s"] = time.perf_counter() - rollout_start
            s = st.summary(real.dt)
            m["success"] = s["success_rate"]
            m["grasped"] = s["grasped_rate"]
            m["lifted"] = s["lifted_rate"]
            m["final_dist_cm"] = s["median_final_dist_cm"]
            m["eval_s"] = time.perf_counter() - t0
        for key in times:
            times[key] = 0.0
        rows.append({"iteration": log.iteration, "target_mean": log.target_mean, "loss": log.train_loss,
                     "seconds": log.seconds, **m})
        log.metrics = m
        save(snapshot="success" in m)
        return m

    t0 = time.perf_counter()
    if args.resume and len(rows) == vc["iterations"]:
        snapshot = ckpt.with_name(f"{ckpt.stem}_r{rows[-1]['iteration']}{ckpt.suffix}")
        if not ckpt.is_file() or ("success" in rows[-1] and not snapshot.is_file()):
            save(snapshot="success" in rows[-1])
    fvi.run(callback)
    print(f"total {time.perf_counter() - t0:.0f}s, saved {ckpt}")

    n_ax = 4 if demos is not None else 3
    fig, ax = plt.subplots(1, n_ax, figsize=(4.3 * n_ax, 3.6))
    it = [r["iteration"] for r in rows]
    ax[0].plot(it, [r["target_mean"] for r in rows])
    ax[0].set(xlabel="round", ylabel="mean target y", title="value targets")
    ev = [r for r in rows if "success" in r]
    ax[1].plot([r["iteration"] for r in ev], [r["bellman_mae"] for r in ev], "o-")
    ax[1].set(xlabel="round", ylabel="|V - y|", title="Bellman residual, held-out states")
    for key, style in (("success", "o-"), ("grasped", "s--"), ("lifted", "^:")):
        ax[2].plot([r["iteration"] for r in ev], [r[key] for r in ev], style, label=key)
    ax[2].set(xlabel="round", ylim=(-0.05, 1.05), title=f"closed loop, H = {vc['eval_horizon']}, goal-only reward")
    ax[2].legend()
    if demos is not None:
        ev_demo = [r for r in ev if "demo_corr" in r]
        ax[3].plot([r["iteration"] for r in ev_demo], [r["demo_corr"] for r in ev_demo], "o-")
        ax[3].set(xlabel="round", ylabel="corr(V, G)", ylim=(-0.05, 1.05), title="V vs. demonstration cost-to-go")
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=120)
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
