"""Demonstrations for value iteration: relabelled costs, final states, FVI hook-up and pretraining."""

import torch

from rloc.core.demos import Demos
from rloc.core.fvi import FittedValueIteration, FVIConfig
from rloc.core.mppi import MPPIConfig
from rloc.core.value_net import ValueNet


class Line:
    """1D point x' = x + 0.1 u, |u| <= 1, goal at psi."""

    nx, nu, dt = 1, 1, 0.1
    u_low, u_high = -torch.ones(1), torch.ones(1)

    def step(self, x, u):
        return x + self.dt * u.clamp(-1, 1)


def stage(x, u, p):
    return ((x - p) ** 2).sum(-1) * Line.dt


def line_demos(n_steps=12):
    """Episodes from x = 1 and x = 0.5 driving to 0 at full speed; the second one is a failure."""
    T = n_steps
    traj, ctrl = torch.zeros(3, T + 1, 1), -torch.ones(3, T, 1)
    for e, x0 in enumerate([1.0, 0.5, 0.8]):
        x = torch.tensor([x0])
        traj[e, 0] = x
        for t in range(T):
            x = Line().step(x, ctrl[e, t])
            traj[e, t + 1] = x
    length = torch.tensor([10, 5, 8])  # steps until each episode reached 0 (or ended)
    return {"traj": traj, "ctrl": ctrl, "length": length, "success": torch.tensor([True, True, False]),
            "targets": torch.zeros(3, 1)}


def test_demos_costs_and_final_states(tmp_path):
    torch.save(line_demos(), tmp_path / "d.pt")
    d = Demos.load(tmp_path / "d.pt")
    assert len(d) == 2 and d.num_states == 10 + 5  # the failed episode is dropped
    g = torch.Generator().manual_seed(0)
    x, psi, G = d.sample(200, g, lambda t, g: t.clone(), stage)
    assert x.shape == (200, 1) and psi.shape == (200, 1) and G.shape == (200,)
    # x = 1 - 0.1 t on episode 0 (or 0.5 - 0.1 t): G = sum_{k >= t} 0.1 x_{k+1}^2 until the end
    for xi, gi in zip(x[:, 0], G):
        k = torch.arange(1, 11, dtype=torch.float32)
        xs = (1.0 - 0.1 * k) if xi > 0.5 + 1e-4 else (0.5 - 0.1 * torch.arange(1, 6, dtype=torch.float32))
        expected = (0.1 * xs[xs < xi - 1e-4] ** 2).sum()
        assert torch.isclose(gi, expected, atol=1e-5)
    xf, tf = d.final_states(50, g)
    assert torch.allclose(xf.abs(), torch.zeros_like(xf), atol=1e-5) and tf.shape == (50, 1)


def test_fvi_with_demos_and_pretraining(tmp_path):
    torch.save(line_demos(), tmp_path / "d.pt")
    d = Demos.load(tmp_path / "d.pt")
    env = Line()
    cfg = FVIConfig(iterations=2, states_per_iter=100, demo_frac=0.3, demo_return_weight=0.5, train_steps=5,
                    target=MPPIConfig(horizon=3, num_samples=16, num_iters=1, update="best"))
    seen = []

    def sample_demos(n, g):
        out = d.sample(n, g, lambda t, g: t.clone(), stage)
        seen.append(n)
        return out

    fvi = FittedValueIteration(env, stage, ValueNet(1, 1, (16,), 4), cfg,
                               sample_states=lambda n, g: 2 * torch.rand(n, 1, generator=g) - 1,
                               sample_psi=lambda n, g: torch.zeros(n, 1),
                               sample_demos=sample_demos)
    x, psi, G = d.sample(500, torch.Generator().manual_seed(1), lambda t, g: t.clone(), stage)
    before = (fvi.net(x, psi) - G).abs().mean()
    fvi.pretrain(x, psi, G, steps=300)
    assert fvi.frozen is not None and (fvi.frozen(x, psi) - G).abs().mean() < before
    fvi.run(verbose=False)
    assert seen == [30, 30] and len(fvi.history) == 2


def test_demo_frac_needs_a_source():
    import pytest

    with pytest.raises(ValueError):
        FittedValueIteration(Line(), stage, ValueNet(1, 1, (8,), 4), FVIConfig(demo_frac=0.2),
                             sample_states=lambda n, g: torch.zeros(n, 1), sample_psi=lambda n, g: torch.zeros(n, 1))
