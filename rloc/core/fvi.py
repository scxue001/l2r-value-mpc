"""Fitted value iteration with a sampling MPC as the Bellman operator.

Eq. (2) of the proposal, after Jordana et al. (2025) with MPPI instead of SQP.
Starting from V_0 = 0, each iteration k

1. samples states x_i and reward parameters psi_i,
2. computes targets  y_i = min_u  sum_{t<T} l_psi(x_t, u_t) + V_k(x_T; psi_i)
   with a T-step sampling MPC started from x_i (``MPPI.optimize(...).best_cost``),
3. fits V_{k+1} by regression on (x_i, psi_i) -> y_i, plus an anchor term
   alpha * V(x_goal; psi)^2 that pins the value to zero at goal states.

The network is warm-started from V_k between iterations; targets always use a
frozen copy of V_k.  Everything environment-specific comes in as callables, so
the same loop will be used for the arm tasks.

On-policy states (Jordana et al. add MPC rollout states too): a fraction
``rollout_frac`` of each iteration's states comes from closed-loop runs of the
short-horizon MPC with terminal cost V_k.  These states concentrate where the
current controller gets stuck, which is exactly where V_k is still wrong
(for the toy problem: in front of the closed door).

Demonstration states (``sample_demos``, see rloc/core/demos.py): when the
short-horizon controller never reaches the important states at all (the arm
never pushes the block), a fraction ``demo_frac`` of each round's states comes
from successful episodes of a long-horizon MPC.  Their targets are still the
short-horizon MPC targets with V_k, optionally mixed with the demonstration's
remaining cost (``demo_return_weight``).  ``pretrain`` fits V to such costs
before the first round.
"""

from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import torch

from rloc.core.mppi import MPPI, MPCController, MPPIConfig
from rloc.core.value_net import ValueNet

Tensor = torch.Tensor
Sampler = Callable[[int, torch.Generator], Tensor]


@dataclass
class FVIConfig:
    iterations: int = 30
    states_per_iter: int = 4096
    target: MPPIConfig = field(default_factory=lambda: MPPIConfig(horizon=5, num_samples=256, num_iters=3,
                                                                   noise_sigma=1.0, update="best"))
    target_chunk: int = 4096  # start states per MPPI call (memory bound)
    train_steps: int = 500  # gradient steps per iteration
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-4
    anchor_weight: float = 1.0
    anchor_states: int = 256
    # on-policy states from closed-loop MPC with V_k
    rollout_frac: float = 0.0
    rollout_starts: int = 256
    rollout_steps: int = 40
    rollout_horizon: int = 5
    # Replay buffer of on-policy *states* (targets are recomputed with the
    # current V_k every round).  Without it, once the controller succeeds the
    # rollouts stop visiting the hard states, V forgets them and the
    # controller fails again.  0 = use only this round's rollouts.
    rollout_buffer: int = 0
    # Closed-loop returns as extra targets.  ``return_states`` fresh rollout
    # states per round get the target (1 - w) * y_MPC + w * G, with
    # G = sum of stage costs along the closed-loop rollout + V_k(last state).
    # y_MPC is a minimum over sampled plans, so it is biased low wherever V_k
    # is wrong, and the MPC steers into exactly those states; G is the cost
    # the controller really pays there.  0 = off.
    return_states: int = 0
    return_weight: float = 0.5
    # States from demonstrations (needs sample_demos): their share of
    # states_per_iter, and the weight w of the demonstration's remaining cost
    # G_demo in their target (1 - w) * y_MPC + w * G_demo.  0 = off.
    demo_frac: float = 0.0
    demo_return_weight: float = 0.0
    seed: int = 0
    # set the network's input normalization from the first round's states
    # (False: the caller has already set it from a more representative batch)
    normalize: bool = True


@dataclass
class IterationLog:
    iteration: int
    target_mean: float
    target_max: float
    train_loss: float
    seconds: float
    metrics: dict = field(default_factory=dict)


class FittedValueIteration:
    def __init__(
        self,
        env,
        stage_cost: Callable[[Tensor, Tensor, Tensor], Tensor],
        net: ValueNet,
        cfg: FVIConfig,
        sample_states: Sampler,
        sample_psi: Sampler,
        goal_states: Optional[Callable[[Tensor, torch.Generator], Tensor]] = None,
        sample_starts: Optional[Sampler] = None,
        sample_demos: Optional[Callable[[int, torch.Generator], tuple[Tensor, Tensor, Optional[Tensor]]]] = None,
    ):
        """
        stage_cost(x', u, psi) -> cost; sample_states(n, gen) -> [n, nx];
        sample_psi(n, gen) -> [n, P]; goal_states(psi [n, P], gen) -> [n, nx]
        or (x [n, nx], psi [n, P]) (zero-cost states used for the anchor term, optional);
        sample_starts(n, gen) -> [n, nx] start states of the on-policy rollouts
        (defaults to sample_states); sample_demos(n, gen) -> (x [n, nx], psi [n, P],
        remaining demonstration cost [n] or None), needed for demo_frac > 0.
        """
        self.env, self.stage_cost, self.net, self.cfg = env, stage_cost, net, cfg
        self.sample_states, self.sample_psi, self.goal_states = sample_states, sample_psi, goal_states
        self.sample_starts = sample_starts or sample_states
        self.sample_demos = sample_demos
        if cfg.demo_frac > 0 and sample_demos is None:
            raise ValueError("demo_frac > 0 needs sample_demos")
        self.gen = torch.Generator().manual_seed(cfg.seed)
        self.opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.history: list[IterationLog] = []
        self.frozen: Optional[ValueNet] = None  # V_k used for targets; None means V_0 = 0
        self._buf_x: Optional[Tensor] = None  # replay buffer of on-policy states
        self._buf_p: Optional[Tensor] = None

    # ------------------------------------------------------------------ #
    def terminal_fn(self, net: Optional[ValueNet]):
        if net is None:
            return None
        return lambda x, psi: net(x, psi)

    @torch.no_grad()
    def compute_targets(self, x: Tensor, psi: Tensor) -> Tensor:
        mppi = MPPI(self.env.step, self.stage_cost, self.env.u_low, self.env.u_high, self.cfg.target,
                    terminal_cost_fn=self.terminal_fn(self.frozen), generator=self.gen)
        ys = []
        for i in range(0, len(x), self.cfg.target_chunk):
            sl = slice(i, i + self.cfg.target_chunk)
            ys.append(mppi.optimize(x[sl], psi[sl]).best_cost)
        return torch.cat(ys)

    @torch.no_grad()
    def closed_loop(self) -> tuple[Tensor, Tensor, Tensor]:
        """Closed-loop runs of the short-horizon MPC with terminal V_k.

        Returns the states X [S, T+1, nx] (start, then after each step), their
        psi P [S, T+1, P] and the cost-to-go along each run G [S, T+1] (stage
        costs from that state on, plus V_k at the last state).
        """
        cfg = self.cfg
        x = self.sample_starts(cfg.rollout_starts, self.gen)
        psi = self.sample_psi(cfg.rollout_starts, self.gen)
        mcfg = copy.copy(cfg.target)
        mcfg.horizon, mcfg.num_iters, mcfg.num_knots = cfg.rollout_horizon, 1, None
        ctrl = MPCController(MPPI(self.env.step, self.stage_cost, self.env.u_low, self.env.u_high, mcfg,
                                  terminal_cost_fn=self.terminal_fn(self.frozen), generator=self.gen))
        visited, costs = [x], []
        for _ in range(cfg.rollout_steps):
            u = ctrl.act(x, psi)
            x = self.env.step(x, u)
            costs.append(self.stage_cost(x, u, psi))
            visited.append(x)
        tail = torch.zeros(len(x)) if self.frozen is None else self.frozen(x, psi)
        c = torch.cat([torch.stack(costs, 1), torch.zeros(len(x), 1)], 1)
        G = torch.flip(torch.cumsum(torch.flip(c, [1]), 1), [1]) + tail[:, None]
        T = cfg.rollout_steps + 1
        return torch.stack(visited, 1), psi[:, None].expand(-1, T, -1), G

    @torch.no_grad()
    def rollout_states(self, n: int, runs=None) -> tuple[Tensor, Tensor]:
        """n states (and their psi) visited by the closed-loop MPC with terminal V_k."""
        X, P, _ = runs if runs is not None else self.closed_loop()
        X, P = X[:, 1:], P[:, 1:]  # states after each step (the starts themselves are sampled states)
        X, P = X.reshape(-1, X.shape[-1]), P.reshape(-1, P.shape[-1])
        idx = torch.randint(0, len(X), (n,), generator=self.gen)
        return X[idx], P[idx]

    def fit(self, x: Tensor, psi: Tensor, y: Tensor, steps: Optional[int] = None) -> float:
        cfg, n = self.cfg, len(x)
        self.net.train()
        running = 0.0
        ensemble = hasattr(self.net, "member_values_split")
        for step in range(steps or cfg.train_steps):
            b = min(cfg.batch_size, n)
            if ensemble:  # every member is fitted to its own minibatches (part of what keeps them diverse)
                idx = torch.randint(0, n, (self.net.num_members, b), generator=self.gen)
                loss = ((self.net.member_values_split(x[idx], psi[idx]) - y[idx]) ** 2).mean()
            else:
                idx = torch.randint(0, n, (b,), generator=self.gen)
                loss = ((self.net(x[idx], psi[idx]) - y[idx]) ** 2).mean()
            if self.goal_states is not None and cfg.anchor_weight > 0:
                psi_a = self.sample_psi(cfg.anchor_states, self.gen)
                xa = self.goal_states(psi_a, self.gen)
                if isinstance(xa, tuple):  # goal_states may also adjust psi (e.g. drop terms that are not 0 there)
                    xa, psi_a = xa
                va = self.net.member_values(xa, psi_a) if ensemble else self.net(xa, psi_a)
                loss = loss + cfg.anchor_weight * (va ** 2).mean()
            self.opt.zero_grad()
            loss.backward()
            self.opt.step()
            running = 0.9 * running + 0.1 * loss.item() if step else loss.item()
        self.net.eval()
        return running

    def _freeze(self) -> None:
        """V_k := the network as it is now (used for the next targets)."""
        self.frozen = copy.deepcopy(self.net).eval()
        for p in self.frozen.parameters():
            p.requires_grad_(False)

    def pretrain(self, x: Tensor, psi: Tensor, y: Tensor, steps: int) -> float:
        """Regress V on given cost-to-go values (e.g. demonstration returns) and use it as V_0."""
        loss = self.fit(x, psi, y, steps)
        self._freeze()
        return loss

    def step(self) -> IterationLog:
        t0 = time.perf_counter()
        cfg = self.cfg
        n_roll = int(round(cfg.rollout_frac * cfg.states_per_iter))
        n_demo = int(round(cfg.demo_frac * cfg.states_per_iter))
        x = self.sample_states(cfg.states_per_iter - n_roll - n_demo, self.gen)
        psi = self.sample_psi(cfg.states_per_iter - n_roll - n_demo, self.gen)
        if not self.history and cfg.normalize:
            self.net.set_normalization(x, psi)
        runs = self.closed_loop() if (n_roll or cfg.return_states) else None
        if n_roll:
            xr, pr = self.rollout_states(n_roll, runs)
            if cfg.rollout_buffer:
                if self._buf_x is None:
                    self._buf_x, self._buf_p = xr[:0], pr[:0]
                self._buf_x = torch.cat([self._buf_x, xr])[-cfg.rollout_buffer:]
                self._buf_p = torch.cat([self._buf_p, pr])[-cfg.rollout_buffer:]
                idx = torch.randint(0, len(self._buf_x), (n_roll,), generator=self.gen)
                xr, pr = self._buf_x[idx], self._buf_p[idx]
            x, psi = torch.cat([x, xr]), torch.cat([psi, pr])
        y = self.compute_targets(x, psi)
        if n_demo:
            xd, pd, gd = self.sample_demos(n_demo, self.gen)
            yd = self.compute_targets(xd, pd)
            if cfg.demo_return_weight:
                yd = (1 - cfg.demo_return_weight) * yd + cfg.demo_return_weight * gd
            x, psi, y = torch.cat([x, xd]), torch.cat([psi, pd]), torch.cat([y, yd])
        if cfg.return_states:
            X, P, G = (r[:, :-1].reshape(-1, r.shape[-1]) if r.ndim == 3 else r[:, :-1].reshape(-1) for r in runs)
            idx = torch.randint(0, len(X), (cfg.return_states,), generator=self.gen)
            xg, pg, g = X[idx], P[idx], G[idx]
            yg = (1 - cfg.return_weight) * self.compute_targets(xg, pg) + cfg.return_weight * g
            x, psi, y = torch.cat([x, xg]), torch.cat([psi, pg]), torch.cat([y, yg])
        loss = self.fit(x, psi, y)
        self._freeze()
        log = IterationLog(len(self.history) + 1, y.mean().item(), y.max().item(), loss,
                           time.perf_counter() - t0)
        self.history.append(log)
        return log

    # ------------------------------------------------------------------ #
    # checkpointing (resume a run that was stopped, e.g. by a cluster time limit)
    # ------------------------------------------------------------------ #
    def state_dict(self) -> dict:
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict(),
                "frozen": None if self.frozen is None else self.frozen.state_dict(),
                "gen": self.gen.get_state(), "buf_x": self._buf_x, "buf_p": self._buf_p,
                "history": [asdict(h) for h in self.history]}

    def load_state_dict(self, state: dict) -> None:
        self.net.load_state_dict(state["net"])
        self.opt.load_state_dict(state["opt"])
        self.frozen = None
        if state["frozen"] is not None:
            self.frozen = copy.deepcopy(self.net).eval()
            self.frozen.load_state_dict(state["frozen"])
            for p in self.frozen.parameters():
                p.requires_grad_(False)
        self.gen.set_state(state["gen"])
        self._buf_x, self._buf_p = state["buf_x"], state["buf_p"]
        self.history = [IterationLog(**h) for h in state["history"]]
        self.net.eval()

    def run(self, callback: Optional[Callable[[IterationLog, ValueNet], dict]] = None,
            verbose: bool = True) -> list[IterationLog]:
        """Run until ``cfg.iterations`` rounds are done (continues a resumed run)."""
        while len(self.history) < self.cfg.iterations:
            log = self.step()
            if callback is not None:
                log.metrics = callback(log, self.net) or {}
            if verbose:
                extra = "  ".join(f"{k} {v:.4f}" for k, v in log.metrics.items())
                print(f"iter {log.iteration:3d}  target mean {log.target_mean:.3f} max {log.target_max:.3f}  "
                      f"loss {log.train_loss:.4f}  {log.seconds:.1f}s  {extra}", flush=True)
        return self.history
