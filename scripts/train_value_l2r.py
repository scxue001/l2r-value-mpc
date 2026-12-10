"""Learn V(x; psi) for the toy's L2R-style reward by fitted value iteration.

Same recipe as ``scripts/train_value.py --goal-mode random`` (on-policy states,
replay buffer, anchor at the goal, value.random_goals settings), with the L2R
reward of rloc/eval/keydoor_l2r.py: psi also carries the switch-term weight,
0 for a share of states (goal only) and a random multiple of the goal weight
otherwise.  One network therefore serves "V + goal only" and "V + L2R".
Goals inside value.random_goals.holdout_box are never used in training.

Logged every round: mean |V - V_exact| on the first 4 unseen test goals, with
the switch ratio 0 and with the L2R default ratio (l2r.ratio).

Outputs: checkpoints/value_keydoor_l2r_seed<seed>.pt and
results/keydoor_l2r/value_seed<seed>/history.csv, learning_curve.png

Usage: python scripts/train_value_l2r.py [--seed 0] [--iterations 100] [--threads 3]
"""

from __future__ import annotations

import sys
from pathlib import Path

# Fallback: ~/Desktop is synced by iCloud, which can hide the venv's .pth files.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import csv

import matplotlib.pyplot as plt
import torch

from rloc.core.fvi import FittedValueIteration, FVIConfig
from rloc.core.mppi import MPPIConfig
from rloc.core.value_net import ValueNet
from rloc.envs.keydoor2d import KeyDoor2D
from rloc.envs.keydoor2d_dp import GridSpec, solve_oracles
from rloc.eval.common import ROOT, load_config, maybe_mkdir, seeded
from rloc.eval.keydoor_l2r import l2r_psi_sampler, l2r_test_sets, make_l2r, with_ratio


def value_settings(cfg: dict) -> dict:
    """cfg["value"] with the random-goal overrides (as train_value.py --goal-mode random)."""
    v = dict(cfg["value"])
    v.update({k: val for k, val in v["random_goals"].items() if k in v})
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/keydoor.yaml"))
    ap.add_argument("--seed", type=int, default=0, help="network init, states and planner noise")
    ap.add_argument("--iterations", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (to run seeds side by side)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    v, lc, m = value_settings(cfg), cfg["l2r"], cfg["mppi"]
    out = maybe_mkdir(args.out or ROOT / f"results/keydoor_l2r/value_seed{args.seed}")
    ckpt = ROOT / lc["ckpt"].format(seed=args.seed)
    maybe_mkdir(ckpt.parent)
    env, l2r = make_l2r(cfg)

    # value error against the exact value on a few unseen test goals (seed of the test sets: value.seed)
    test = l2r_test_sets(cfg, env, l2r, cfg["value"]["seed"])["unseen_goals"][:4]
    grid = GridSpec(cfg["dp"]["grid_h"], cfg["dp"]["actions_per_axis"])
    checks = {f"r{r:g}": (with_ratio(l2r, test, r), None) for r in (0.0, lc["ratio"])}
    checks = {k: (p, solve_oracles(env, l2r, p, grid)) for k, (p, _) in checks.items()}
    x_eval = env.sample_states(v["eval_states"], seeded(cfg["value"]["seed"] + 100))

    @torch.no_grad()
    def errors(log, net):
        res = {}
        for key, (psis, Vs) in checks.items():
            e = torch.stack([(net(x_eval, p) - V(x_eval)).abs() for p, V in zip(psis, Vs)])
            tot = torch.stack([V(x_eval) for V in Vs]).mean()
            res[f"mae_{key}"], res[f"rel_{key}"] = e.mean().item(), (e.mean() / tot).item()
        return res

    torch.manual_seed(args.seed)
    net = ValueNet(env.nx, l2r.psi_dim, v["hidden"], v["out_dim"])
    target = MPPIConfig(horizon=v["target_horizon"], num_samples=v["target_samples"], num_iters=v["target_iters"],
                        noise_sigma=m["noise_sigma"], temperature=m["temperature"], update=m["update"])
    fcfg = FVIConfig(iterations=args.iterations or v["iterations"], states_per_iter=v["states_per_iter"],
                     target=target, train_steps=v["train_steps"], batch_size=v["batch_size"], lr=v["lr"],
                     weight_decay=v["weight_decay"], anchor_weight=v["anchor_weight"],
                     anchor_states=v["anchor_states"], rollout_frac=v["rollout_frac"],
                     rollout_buffer=v["rollout_buffer"], rollout_starts=v["rollout_starts"],
                     rollout_steps=v["rollout_steps"], rollout_horizon=v["rollout_horizon"], seed=args.seed)

    def goal_states(psi, gen):
        g = KeyDoor2D.goal_from_psi(l2r, psi)
        k = (torch.rand(len(psi), 1, generator=gen) < 0.5).float()
        return torch.cat([g, k], -1)

    fvi = FittedValueIteration(env, lambda x, u, p: l2r.stage_cost(env, x, u, p), net, fcfg,
                               sample_states=env.sample_states,
                               sample_psi=l2r_psi_sampler(cfg, env, l2r, exclude=v["random_goals"]["holdout_box"]),
                               goal_states=goal_states, sample_starts=lambda n, g: env.sample_start_states(n, g))
    history = fvi.run(callback=errors)
    torch.save({"state_dict": net.state_dict(), "net_config": net.config(), "reward": "l2r", "seed": args.seed,
                "config": cfg}, ckpt)

    keys = list(history[0].metrics)
    with open(out / "history.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "target_mean", "train_loss", "seconds", *keys])
        for h in history:
            w.writerow([h.iteration, h.target_mean, h.train_loss, h.seconds, *(h.metrics[k] for k in keys)])
    it = [h.iteration for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for key in checks:
        ax[0].plot(it, [h.metrics[f"mae_{key}"] for h in history], "o-", ms=3,
                   label=f"switch ratio {key[1:]}")
    ax[0].set_xlabel("value-iteration round")
    ax[0].set_ylabel("mean |V_theta - V_exact| (4 unseen goals)")
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=8)
    ax[1].plot(it, [h.target_mean for h in history], "o-", ms=3)
    ax[1].set_xlabel("value-iteration round")
    ax[1].set_ylabel("mean Bellman target")
    fig.savefig(out / "learning_curve.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"checkpoint {ckpt}; history in {out}")


if __name__ == "__main__":
    main()
