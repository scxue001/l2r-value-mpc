"""Value network V_theta(x; psi).

Following Jordana et al. (2025) the output is a sum of squares,

    V(x; psi) = 1/2 * || r_theta([x, psi]) ||^2,   r_theta: R^{nx+P} -> R^d,

so V >= 0 by construction and V = 0 is reachable (at the goal).  Hidden layers
use tanh.  Inputs are normalised with fixed statistics set once from data.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

Tensor = torch.Tensor


class ValueNet(nn.Module):
    def __init__(self, nx: int, psi_dim: int, hidden: Sequence[int] = (64, 64, 64), out_dim: int = 32):
        super().__init__()
        self.nx, self.psi_dim = nx, psi_dim
        layers, d = [], nx + psi_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.body = nn.Sequential(*layers)
        self.register_buffer("in_mean", torch.zeros(nx + psi_dim))
        self.register_buffer("in_std", torch.ones(nx + psi_dim))

    @torch.no_grad()
    def set_normalization(self, x: Tensor, psi: Tensor, min_std: float = 0.0) -> None:
        """Fix input statistics from a representative batch (constant dims keep std 1).

        ``min_std`` floors the std of near-constant dims, so that states outside
        the batch (e.g. moving ones when the batch was at rest) do not saturate.
        """
        z = torch.cat([x, psi], -1).reshape(-1, self.nx + self.psi_dim)
        std = z.std(0)
        self.in_mean.copy_(z.mean(0))
        self.in_std.copy_(torch.where(std > 1e-6, std.clamp_min(min_std), torch.ones_like(std)))

    def forward(self, x: Tensor, psi: Tensor) -> Tensor:
        """x [..., nx], psi [..., P] (broadcastable) -> V [...]."""
        psi = psi.expand(*x.shape[:-1], self.psi_dim)
        z = (torch.cat([x, psi], -1) - self.in_mean) / self.in_std
        r = self.body(z)
        return 0.5 * (r * r).sum(-1)

    def config(self) -> dict:
        lin = [m for m in self.body if isinstance(m, nn.Linear)]
        return {"nx": self.nx, "psi_dim": self.psi_dim,
                "hidden": [m.out_features for m in lin[:-1]], "out_dim": lin[-1].out_features}

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> "ValueNet":
        net = cls(**ckpt["net_config"])
        net.load_state_dict(ckpt["state_dict"])
        return net.eval()


class EnsembleValueNet(nn.Module):
    """M independently initialised ValueNets; V = mean + kappa * std over the members.

    A sampling MPC searches for low terminal values, so it finds the states
    where a single network is wrongly low, usually states unlike any training
    state.  There the members disagree; the pessimistic value mean + kappa * std
    makes those states look expensive instead of cheap.  Same interface as
    ValueNet; fitted value iteration trains every member on its own minibatches
    (see ``member_values_split``).
    """

    def __init__(self, nx: int, psi_dim: int, hidden: Sequence[int] = (64, 64, 64), out_dim: int = 32,
                 members: int = 5, kappa: float = 1.0):
        super().__init__()
        self.nx, self.psi_dim, self.kappa = nx, psi_dim, kappa
        self.members = nn.ModuleList(ValueNet(nx, psi_dim, hidden, out_dim) for _ in range(members))

    @property
    def num_members(self) -> int:
        return len(self.members)

    @torch.no_grad()
    def set_normalization(self, x: Tensor, psi: Tensor, min_std: float = 0.0) -> None:
        for m in self.members:
            m.set_normalization(x, psi, min_std)

    def member_values(self, x: Tensor, psi: Tensor) -> Tensor:
        """Every member on the same input: [M, ...]."""
        return torch.stack([m(x, psi) for m in self.members])

    def member_values_split(self, x: Tensor, psi: Tensor) -> Tensor:
        """Member i on x[i], psi[i] (x [M, ..., nx]): [M, ...]."""
        return torch.stack([m(x[i], psi[i]) for i, m in enumerate(self.members)])

    def forward(self, x: Tensor, psi: Tensor) -> Tensor:
        v = self.member_values(x, psi)
        return v.mean(0) + self.kappa * v.std(0, unbiased=False)

    def config(self) -> dict:
        return {**self.members[0].config(), "members": self.num_members, "kappa": self.kappa}

    @classmethod
    def from_checkpoint(cls, ckpt: dict) -> "EnsembleValueNet":
        net = cls(**ckpt["net_config"])
        net.load_state_dict(ckpt["state_dict"])
        return net.eval()


def value_from_checkpoint(ckpt: dict) -> nn.Module:
    """ValueNet or EnsembleValueNet, from a checkpoint with ``net_config`` and ``state_dict``."""
    cls = EnsembleValueNet if "members" in ckpt["net_config"] else ValueNet
    return cls.from_checkpoint(ckpt)


class FeatureValue(nn.Module):
    """V(x; psi) = net(features(x, psi)), with ``features(x, psi) -> (z, w)``.

    For high-dimensional states (the arm) the raw state is a poor input: the
    network would have to learn e.g. "block - target" from absolute positions
    in x and psi.  ``features`` returns task-relative inputs z and the
    remaining reward parameters w.  Same interface as ValueNet, so MPPI and
    fitted value iteration use it unchanged.
    """

    def __init__(self, net: ValueNet, features, min_std: float = 0.0):
        super().__init__()
        self.net = net
        self.features = features
        self.min_std = min_std

    @torch.no_grad()
    def set_normalization(self, x: Tensor, psi: Tensor) -> None:
        self.net.set_normalization(*self.features(x, psi), min_std=self.min_std)

    def forward(self, x: Tensor, psi: Tensor) -> Tensor:
        return self.net(*self.features(x, psi))

    # ensembles (EnsembleValueNet): per-member values for training and diagnostics
    @property
    def num_members(self) -> int:
        return self.net.num_members

    def member_values(self, x: Tensor, psi: Tensor) -> Tensor:
        return self.net.member_values(*self.features(x, psi))

    def member_values_split(self, x: Tensor, psi: Tensor) -> Tensor:
        return self.net.member_values_split(*self.features(x, psi))
