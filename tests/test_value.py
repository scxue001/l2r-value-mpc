import torch

from rloc.core.fvi import FittedValueIteration, FVIConfig
from rloc.core.mppi import MPPIConfig
from rloc.core.value_net import ValueNet


class Line:
    """1D point x' = x + 0.1 u, |u| <= 1, goal at psi."""

    nx, nu, dt = 1, 1, 0.1
    u_low, u_high = -torch.ones(1), torch.ones(1)

    def step(self, x, u):
        return x + self.dt * u.clamp(-1, 1)


def test_value_net_shapes_nonneg_and_checkpoint():
    net = ValueNet(3, 4, hidden=(16, 16), out_dim=8)
    x, psi = torch.randn(5, 7, 3), torch.randn(4)
    v = net(x, psi)
    assert v.shape == (5, 7) and (v >= 0).all()
    net.set_normalization(torch.randn(100, 3), torch.ones(100, 4))  # constant psi -> std stays 1
    assert torch.allclose(net.in_std[3:], torch.ones(4))
    net2 = ValueNet.from_checkpoint({"state_dict": net.state_dict(), "net_config": net.config()})
    assert torch.allclose(net2(x, psi), net(x, psi))


def test_fvi_rollout_states_mix():
    env = Line()
    stage = lambda x, u, p: ((x - p) ** 2).sum(-1) * env.dt  # noqa: E731
    cfg = FVIConfig(iterations=1, states_per_iter=100, rollout_frac=0.3, rollout_starts=8, rollout_steps=5,
                    rollout_horizon=3, train_steps=5,
                    target=MPPIConfig(horizon=3, num_samples=16, num_iters=1, update="best"))
    fvi = FittedValueIteration(env, stage, ValueNet(1, 1, (8,), 4), cfg,
                               sample_states=lambda n, g: 2 * torch.rand(n, 1, generator=g) - 1,
                               sample_psi=lambda n, g: torch.zeros(n, 1),
                               sample_starts=lambda n, g: torch.ones(n, 1))
    x, psi = fvi.rollout_states(30)
    assert x.shape == (30, 1) and psi.shape == (30, 1)
    assert (x < 1.0).all()  # the controller moved every start (x = 1) towards the goal
    fvi.step()
    assert fvi.history[0].iteration == 1


def test_fvi_learns_line_value():
    env = Line()
    stage = lambda x, u, p: ((x - p) ** 2).sum(-1) * env.dt  # noqa: E731
    net = ValueNet(1, 1, hidden=(32, 32), out_dim=8)
    cfg = FVIConfig(iterations=8, states_per_iter=512,
                    target=MPPIConfig(horizon=5, num_samples=64, num_iters=2, noise_sigma=1.0, update="best"),
                    train_steps=300, batch_size=256, lr=3e-3, anchor_states=64)
    fvi = FittedValueIteration(
        env, stage, net, cfg,
        sample_states=lambda n, g: 2 * torch.rand(n, 1, generator=g) - 1,
        sample_psi=lambda n, g: torch.zeros(n, 1),
        goal_states=lambda psi, g: psi.clone(),
    )
    fvi.run(verbose=False)
    xs = torch.tensor([[0.0], [0.5], [1.0]])
    v = net(xs, torch.zeros(1))
    assert v[0] < 0.02
    assert v[0] < v[1] < v[2]
    # exact value with |u| = 1 to the goal: sum of dt * x_t^2 ~ |x|^3 / 3 -> about 0.33 - 0.38 at x = 1
    assert 0.2 < v[2] < 0.5


def test_fvi_resume_matches_uninterrupted_run():
    """Stopping after round 1 and resuming from state_dict gives the same round 2 as running straight through."""
    env = Line()
    stage = lambda x, u, p: ((x - p) ** 2).sum(-1) * env.dt  # noqa: E731

    def make():
        torch.manual_seed(0)
        cfg = FVIConfig(iterations=2, states_per_iter=64, rollout_frac=0.25, rollout_starts=4, rollout_steps=4,
                        rollout_horizon=2, rollout_buffer=100, train_steps=5,
                        target=MPPIConfig(horizon=2, num_samples=8, num_iters=1, update="best"))
        return FittedValueIteration(env, stage, ValueNet(1, 1, (8,), 4), cfg,
                                    sample_states=lambda n, g: 2 * torch.rand(n, 1, generator=g) - 1,
                                    sample_psi=lambda n, g: torch.zeros(n, 1))

    straight = make()
    straight.run(verbose=False)

    first = make()
    first.step()
    state = first.state_dict()
    resumed = make()
    resumed.load_state_dict(state)
    resumed.run(verbose=False)  # runs only the missing round
    assert len(resumed.history) == 2
    xs = torch.linspace(-1, 1, 5)[:, None]
    assert torch.allclose(resumed.net(xs, torch.zeros(1)), straight.net(xs, torch.zeros(1)))


def test_fvi_closed_loop_returns():
    """G is the summed stage cost along the run plus V_k at its end; return targets train without errors."""
    env = Line()
    stage = lambda x, u, p: ((x - p) ** 2).sum(-1) * env.dt  # noqa: E731
    cfg = FVIConfig(iterations=2, states_per_iter=64, rollout_frac=0.25, rollout_starts=4, rollout_steps=6,
                    rollout_horizon=2, train_steps=5, return_states=16, return_weight=0.5,
                    target=MPPIConfig(horizon=2, num_samples=8, num_iters=1, update="best"))
    fvi = FittedValueIteration(env, stage, ValueNet(1, 1, (8,), 4), cfg,
                               sample_states=lambda n, g: 2 * torch.rand(n, 1, generator=g) - 1,
                               sample_psi=lambda n, g: torch.zeros(n, 1),
                               sample_starts=lambda n, g: torch.ones(n, 1))
    X, P, G = fvi.closed_loop()
    assert X.shape == (4, 7, 1) and G.shape == (4, 7)
    c = (X[:, 1:, 0] ** 2) * env.dt  # stage cost of arriving in each state (V_0 = 0 at the end)
    assert torch.allclose(G[:, 0], c.sum(1), atol=1e-6)
    assert torch.allclose(G[:, -1], torch.zeros(4))
    fvi.run(verbose=False)
    assert len(fvi.history) == 2


def test_ensemble_value_net():
    from rloc.core.value_net import EnsembleValueNet, FeatureValue, value_from_checkpoint

    net = EnsembleValueNet(3, 2, hidden=(16,), out_dim=4, members=4, kappa=2.0)
    x, psi = torch.randn(6, 3), torch.randn(6, 2)
    mv = net.member_values(x, psi)
    assert mv.shape == (4, 6)
    assert torch.allclose(net(x, psi), mv.mean(0) + 2.0 * mv.std(0, unbiased=False))
    assert mv.std(0).mean() > 0  # independent initialisations disagree
    split = net.member_values_split(torch.stack([x] * 4), torch.stack([psi] * 4))
    assert torch.allclose(split, mv)
    loaded = value_from_checkpoint({"state_dict": net.state_dict(), "net_config": net.config()})
    assert isinstance(loaded, EnsembleValueNet) and torch.allclose(loaded(x, psi), net(x, psi))
    assert isinstance(value_from_checkpoint({"state_dict": ValueNet(3, 2).state_dict(),
                                             "net_config": ValueNet(3, 2).config()}), ValueNet)
    fv = FeatureValue(net, lambda x, p: (x, p))
    assert fv.num_members == 4 and fv.member_values(x, psi).shape == (4, 6)


def test_fvi_learns_line_value_with_ensemble():
    from rloc.core.value_net import EnsembleValueNet

    env = Line()
    stage = lambda x, u, p: ((x - p) ** 2).sum(-1) * env.dt  # noqa: E731
    net = EnsembleValueNet(1, 1, hidden=(32, 32), out_dim=8, members=3, kappa=1.0)
    cfg = FVIConfig(iterations=8, states_per_iter=512,
                    target=MPPIConfig(horizon=5, num_samples=64, num_iters=2, noise_sigma=1.0, update="best"),
                    train_steps=300, batch_size=256, lr=3e-3, anchor_states=64)
    fvi = FittedValueIteration(env, stage, net, cfg,
                               sample_states=lambda n, g: 2 * torch.rand(n, 1, generator=g) - 1,
                               sample_psi=lambda n, g: torch.zeros(n, 1),
                               goal_states=lambda psi, g: psi.clone())
    fvi.run(verbose=False)
    xs, p = torch.tensor([[0.0], [0.5], [1.0]]), torch.zeros(1)
    v = net(xs, p)
    assert v[0] < 0.03 and v[0] < v[1] < v[2] and 0.2 < v[2] < 0.6
    # inside the training range the members agree; far outside it they disagree more
    inside = net.member_values(xs, p).std(0).mean()
    outside = net.member_values(torch.tensor([[4.0], [-4.0]]), p).std(0).mean()
    assert outside > 3 * inside
