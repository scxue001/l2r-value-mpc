"""Demonstrations: successful episodes of a long-horizon MPC, used to seed value iteration.

A short-horizon MPC with a poor V_k never reaches the states that matter
(for the push task: the palm pushing the block, the block arriving at the
target), so on-policy and uniformly sampled states never cover them and V
stays wrong there.  An expensive long-horizon controller, run once offline,
does visit them.  Its episodes provide

* states for the value-iteration mix (targets still come from the
  short-horizon MPC with V_k, under the reward being learned),
* the remaining cost along each episode, G_t = sum_{k >= t} l_psi(x_{k+1}, u_k),
  for any psi: the stage cost is re-evaluated along the stored trajectory
  ("relabelled"), so one set of episodes serves every reward weighting.  G is
  the cost of the demonstrating controller, an upper bound on the optimal
  cost-to-go (exact only if the demonstrations were optimal for that psi);
* the final states of successful episodes as zero-cost anchor states.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import torch

Tensor = torch.Tensor


class Demos:
    def __init__(self, traj: Tensor, ctrl: Tensor, length: Tensor, targets: Tensor):
        """traj [E, T+1, nx] states (start, then after each step), ctrl [E, T, nu],
        length [E] steps until the episode ended (traj[e, length[e]] is its last state),
        targets [E, d] the task parameters of each episode (e.g. the target position)."""
        assert traj.shape[1] == ctrl.shape[1] + 1 and (length >= 1).all() and (length <= ctrl.shape[1]).all()
        self.traj, self.ctrl, self.length, self.targets = traj, ctrl, length.long(), targets
        # (episode, step) of every visited state before the end, for uniform sampling
        e, t = torch.nonzero(torch.arange(ctrl.shape[1])[None] < self.length[:, None], as_tuple=True)
        self._e, self._t = e, t

    @property
    def num_states(self) -> int:
        return len(self._e)

    def __len__(self) -> int:
        return len(self.length)

    @classmethod
    def load(cls, path: str | Path) -> "Demos":
        d = torch.load(path, weights_only=False)
        keep = d["success"]
        return cls(d["traj"][keep], d["ctrl"][keep], d["length"][keep], d["targets"][keep])

    def states(self) -> Tensor:
        """All visited states before the end [N, nx]."""
        return self.traj[self._e, self._t]

    @torch.no_grad()
    def sample(self, n: int, gen: torch.Generator, make_psi: Callable[[Tensor, torch.Generator], Tensor],
               stage_cost: Optional[Callable[[Tensor, Tensor, Tensor], Tensor]] = None,
               chunk: int = 512) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        """n visited states x [n, nx], their psi = make_psi(targets of their episode, gen) [n, P]
        and, if stage_cost is given, the remaining cost of the demonstration under that psi G [n]."""
        i = torch.randint(0, self.num_states, (n,), generator=gen)
        e, t = self._e[i], self._t[i]
        x = self.traj[e, t]
        psi = make_psi(self.targets[e], gen)
        if stage_cost is None:
            return x, psi, None
        T = int(self.length.max())
        steps = torch.arange(T)
        G = []
        for s in range(0, n, chunk):
            es, ts, ps = e[s:s + chunk], t[s:s + chunk], psi[s:s + chunk]
            c = stage_cost(self.traj[es, 1:T + 1], self.ctrl[es, :T], ps[:, None].expand(-1, T, -1))  # [m, T]
            mask = (steps[None] >= ts[:, None]) & (steps[None] < self.length[es, None])
            G.append((c * mask).sum(1))
        return x, psi, torch.cat(G)

    def final_states(self, n: int, gen: torch.Generator) -> tuple[Tensor, Tensor]:
        """n final states of (successful) episodes [n, nx] and their episodes' targets [n, d]."""
        e = torch.randint(0, len(self), (n,), generator=gen)
        return self.traj[e, self.length[e]], self.targets[e]
