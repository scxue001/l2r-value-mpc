"""Fitted value iteration for task A (Panda pushes a block to a target).

One network V(x; psi) for every target and every weight setting of the
task-A reward, including palm_to_block = 0 (goal-only reward) and > 0 (the
reward the L2R template writes).  Targets inside value.holdout_box are never
used in training.

Demonstrations (value.demo_frac > 0 or value.pretrain_steps > 0): successful
long-horizon episodes from scripts/collect_push_demos.py (demos.path) seed the
state mix, the anchor states and, before round 1, a fit of V to their costs.
Run that script first.

Every value.eval_every rounds: closed-loop success of the short-horizon MPC
with V as terminal cost (goal-only reward, real model), the Bellman
residual |V(x) - y(x)| on held-out states and, with demonstrations, how well V
matches the demonstrations' remaining cost (correlation, mean error).

Outputs: checkpoints/value_push.pt (the network), checkpoints/value_push.resume.pt
(full training state, written after every round), checkpoints/value_push_r<k>.pt
(a copy of the network at every evaluated round k: training can swing back and
forth, so the last round is not always the best), results/push_value/{learning_curve.png, history.csv}

Usage: python scripts/train_value_push.py [--config configs/panda_push.yaml] [--iterations N]
       [--threads N] [--resume] [--set seed=1 ...]

--set overrides value.* settings; with seed=<s> (and its own --ckpt and --out)
it trains another training seed of the same recipe (hpc/train_value_push.sbatch).

--resume continues from the resume file if it exists (e.g. after a cluster
time limit); rerunning the same command is then safe.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import copy
import csv
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from rloc.core.demos import Demos
from rloc.core.fvi import FittedValueIteration, FVIConfig
from rloc.core.mppi import MPPI, MPCController, MPPIConfig
from rloc.eval.arm import (make_push_envs, make_push_psi, make_push_value, push_normalization_states,
                           run_push_episodes)
from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded
from rloc.runtime import atomic_save, setup_threads


def make_value_psi_sampler(cfg, env, reward):
    """(n, gen, targets=None) -> psi [n, P]: random weights; target in the goal box minus the
    held-out box, or the given targets [n, 2]."""
    vc, rw = cfg["value"], cfg["reward"]["goal_only"]
    c = env.cfg
    hb = vc["holdout_box"]

    def sample(n, g, targets=None):
        out, have = ([targets], n) if targets is not None else ([], 0)
        while have < n:
            t = torch.stack([c.goal_x[0] + (c.goal_x[1] - c.goal_x[0]) * torch.rand(2 * n, generator=g),
                             c.goal_y[0] + (c.goal_y[1] - c.goal_y[0]) * torch.rand(2 * n, generator=g)], -1)
            inside = ((t[:, 0] >= hb["x"][0]) & (t[:, 0] <= hb["x"][1])
                      & (t[:, 1] >= hb["y"][0]) & (t[:, 1] <= hb["y"][1]))
            out.append(t[~inside])
            have += int((~inside).sum())
        t = torch.cat(out)[:n]
        u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, generator=g)  # noqa: E731
        palm = u(*vc["palm_weight_range"])
        palm = torch.where(torch.rand(n, generator=g) < vc["palm_zero_prob"], torch.zeros(n), palm)
        return env.make_psi(reward, t, target_weight=u(*vc["target_weight_range"]), palm_weight=palm,
                            upright_weight=rw["upright"], table_weight=rw["table_contact"], effort_weight=rw["effort"])

    return sample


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


def value_controller(env, reward, cfg, net, horizon, seed=1):
    m = cfg["mppi"]
    mc = MPPIConfig(horizon=horizon, num_samples=m["num_samples"], num_iters=m["num_iters"],
                    noise_sigma=m["noise_sigma"], temperature=m["temperature"], update=m["update"])
    return MPCController(MPPI(env.step, lambda x, u, p: reward.stage_cost(env, x, u, p), env.u_low, env.u_high,
                              mc, terminal_cost_fn=lambda x, p: net(x, p), generator=seeded(seed)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/panda_push.yaml"))
    ap.add_argument("--out", default=str(ROOT / "results/push_value"))
    ap.add_argument("--ckpt", default=str(ROOT / "checkpoints/value_push.pt"))
    ap.add_argument("--iterations", type=int, default=None, help="overrides value.iterations")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: the job's allocation)")
    ap.add_argument("--resume", action="store_true", help="continue from <ckpt>.resume.pt if it exists")
    ap.add_argument("--init", default=None, help="warm start: initial network (and normalization) from a checkpoint")
    ap.add_argument("--demos", default=None, help="demonstrations file (default: demos.path)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override value.* settings, e.g. --set seed=1 or states_per_iter=256 eval_every=1")
    args = ap.parse_args()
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
    out = maybe_mkdir(args.out)
    ckpt = Path(args.ckpt)
    maybe_mkdir(ckpt.parent)
    resume_path = ckpt.with_suffix(".resume.pt")
    resume = torch.load(resume_path, weights_only=False) if args.resume and resume_path.exists() else None
    plan, real, reward = make_push_envs(cfg, n_threads=threads)
    print(f"threads {threads}" + (f", resuming after round {len(resume['fvi']['history'])}" if resume else ""),
          flush=True)
    torch.manual_seed(vc["seed"])

    sample_psi = make_value_psi_sampler(cfg, plan, reward)
    stage = lambda x, u, p: reward.stage_cost(plan, x, u, p)  # noqa: E731
    pool = plan.sample_states(vc["anchor_pool"], seeded(vc["seed"] + 10))  # arm states for the anchor
    i_palm = reward._slices["palm_to_block"][0]

    demos = None
    if vc.get("demo_frac", 0) > 0 or vc.get("pretrain_steps", 0) > 0 or vc.get("demo_anchor_frac", 0) > 0:
        dpath = Path(args.demos or cfg["demos"]["path"])
        dpath = dpath if dpath.is_absolute() else ROOT / dpath
        if not dpath.exists():
            sys.exit(f"{dpath} not found: collect it with  python scripts/collect_push_demos.py  "
                     "(or set value.demo_frac, demo_anchor_frac and pretrain_steps to 0)")
        demos = Demos.load(dpath)
        print(f"demonstrations: {len(demos)} successful episodes, {demos.num_states} states ({dpath})", flush=True)

    def demo_psi(targets, g):
        return sample_psi(len(targets), g, targets=targets)

    def sample_demos(n, g):
        return demos.sample(n, g, demo_psi, stage)

    def goal_states(psi, g):
        n = len(psi)
        n_demo = int(round(vc.get("demo_anchor_frac", 0.0) * n)) if demos is not None else 0
        idx = torch.randint(0, len(pool), (n - n_demo,), generator=g)
        x = plan.place_block(pool[idx], plan.target_from_psi(reward, psi[n_demo:])[:, :2])
        psi = psi[n_demo:].clone()
        if n_demo:  # final states of demonstrations; the target is where the block ended up
            xd, _ = demos.final_states(n_demo, g)
            x = torch.cat([xd, x])
            psi = torch.cat([demo_psi(xd[:, plan.sl_box_pos][:, :2], g), psi])
        psi[:, i_palm] = 0.0  # with the palm term on, the cost at the target is not 0
        return x, psi

    def sample_starts(n, g):
        return plan.sample_start_states(n, g, settle_steps=0)

    net = make_push_value(plan, reward, vc["hidden"], vc["out_dim"], vc["min_std"],  # task-relative features
                          members=vc.get("ensemble_members", 1), kappa=vc.get("ensemble_kappa", 1.0))
    if resume is None and args.init:
        net.net.load_state_dict(torch.load(args.init)["state_dict"])
        print(f"initialised from {args.init}", flush=True)
    elif resume is None:
        gn = seeded(vc["seed"] + 20)
        xn = push_normalization_states(plan, 1024, 64, 30, gn)
        pn = sample_psi(len(xn), seeded(vc["seed"] + 21))
        if demos is not None:  # pushing states: block velocities and contacts the other states lack
            xd, pd, _ = demos.sample(1024, gn, demo_psi)
            xn, pn = torch.cat([xn, xd]), torch.cat([pn, pd])
        net.set_normalization(xn, pn)
    fvi = FittedValueIteration(plan, stage, net, fvi_config(vc), plan.sample_states, sample_psi,
                               goal_states=goal_states, sample_starts=sample_starts,
                               sample_demos=sample_demos if demos is not None else None)
    if resume is not None:
        fvi.load_state_dict(resume["fvi"])
    elif args.init:  # the warm-started network is also V_0 for the first targets
        fvi.frozen = copy.deepcopy(net).eval()
        for p in fvi.frozen.parameters():
            p.requires_grad_(False)
    elif demos is not None and vc.get("pretrain_steps", 0) > 0:  # V_0 := fit to the demonstrations' costs
        t0 = time.perf_counter()
        xd, pd, gd = demos.sample(vc["pretrain_samples"], seeded(vc["seed"] + 30), demo_psi, stage)
        loss = fvi.pretrain(xd, pd, gd, vc["pretrain_steps"])
        print(f"pretrained on {len(xd)} demonstration states: loss {loss:.4f}, mean cost {gd.mean():.3f} "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # fixed evaluation sets
    g = seeded(vc["seed"] + 100)
    x_eval, t_eval = real.sample_episodes(vc["eval_episodes"], g, exclude=vc["holdout_box"])
    psi_eval = make_push_psi(plan, reward, t_eval, cfg["reward"]["goal_only"])
    x_held = plan.sample_states(vc["heldout_states"], g)
    p_held = sample_psi(vc["heldout_states"], g)
    if demos is not None:  # fixed demonstration states with their remaining cost
        x_demo, p_demo, g_demo = demos.sample(1024, g, demo_psi, stage)

    rows = resume["rows"] if resume else []

    def save(snapshot: bool = False):
        state = {"net_config": net.net.config(), "state_dict": net.net.state_dict(), "features": "push_v1",
                 "history": rows, "value_cfg": vc}
        atomic_save(state, ckpt)
        if snapshot:  # e.g. checkpoints/value_push_r15.pt
            atomic_save(state, ckpt.with_name(f"{ckpt.stem}_r{rows[-1]['iteration']}{ckpt.suffix}"))
        atomic_save({"fvi": fvi.state_dict(), "rows": rows}, resume_path)

    def callback(log, net_):
        m = {}
        if log.iteration % vc["eval_every"] == 0 or log.iteration == vc["iterations"]:
            t0 = time.perf_counter()
            y = fvi.compute_targets(x_held, p_held)  # frozen copy == the net just fitted
            m["bellman_mae"] = (net_(x_held, p_held) - y).abs().mean().item()
            m["target_mean_heldout"] = y.mean().item()
            if demos is not None:
                with torch.no_grad():
                    v = net_(x_demo, p_demo)
                m["demo_corr"] = torch.corrcoef(torch.stack([v, g_demo]))[0, 1].item()
                m["demo_mae"] = (v - g_demo).abs().mean().item()
            if hasattr(net_, "member_values"):  # ensemble spread: small on familiar states, large elsewhere
                with torch.no_grad():
                    m["spread_heldout"] = net_.member_values(x_held, p_held).std(0).mean().item()
                    if demos is not None:
                        m["spread_demo"] = net_.member_values(x_demo, p_demo).std(0).mean().item()
            ctrl = value_controller(plan, reward, cfg, fvi.frozen, vc["eval_horizon"])
            st = run_push_episodes(real, reward, ctrl, x_eval, psi_eval, vc["eval_steps"])
            s = st.summary(real.dt)
            m["success"] = s["success_rate"]
            m["moved"] = s["moved_rate"]
            m["final_err_cm"] = s["median_final_err_cm"]
            m["eval_s"] = time.perf_counter() - t0
        rows.append({"iteration": log.iteration, "target_mean": log.target_mean, "loss": log.train_loss,
                     "seconds": log.seconds, **m})
        save(snapshot="success" in m)
        return m

    t0 = time.perf_counter()
    fvi.run(callback)
    print(f"total {time.perf_counter() - t0:.0f}s, saved {ckpt}")

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k != "iteration", k))
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(1, 4 if demos is not None else 3, figsize=(17 if demos is not None else 13, 3.6))
    it = [r["iteration"] for r in rows]
    ax[0].plot(it, [r["target_mean"] for r in rows])
    ax[0].set(xlabel="round", ylabel="mean target y", title="value targets")
    ev = [r for r in rows if "success" in r]
    ax[1].plot([r["iteration"] for r in ev], [r["bellman_mae"] for r in ev], "o-")
    ax[1].set(xlabel="round", ylabel="|V - y|", title="Bellman residual, held-out states")
    ax[2].plot([r["iteration"] for r in ev], [r["success"] for r in ev], "o-", label="success")
    ax[2].plot([r["iteration"] for r in ev], [r["moved"] for r in ev], "s--", label="block moved")
    ax[2].set(xlabel="round", ylim=(-0.05, 1.05), title=f"closed loop, H = {vc['eval_horizon']}, goal-only reward")
    ax[2].legend()
    if demos is not None:
        ax[3].plot([r["iteration"] for r in ev], [r["demo_corr"] for r in ev], "o-")
        ax[3].set(xlabel="round", ylabel="corr(V, G)", ylim=(-0.05, 1.05),
                  title="V vs. demonstration cost-to-go")
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=120)
    plan.close()
    real.close()


if __name__ == "__main__":
    main()
