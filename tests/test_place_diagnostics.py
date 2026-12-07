import torch

from rloc.core.demos import Demos
from rloc.core.mppi import MPPI, MPPIConfig
from scripts.diagnose_place_value import Window, feedback_controls, score_candidates, select_windows, win_shares


def test_select_windows_is_deterministic_and_keeps_full_windows():
    traj = torch.tensor([[[0], [0], [1], [1], [1], [0]], [[0], [1], [1], [0], [0], [0]]])
    demos = Demos(traj, torch.zeros(2, 5, 1), torch.tensor([5, 3]), torch.zeros(2, 1))

    def phase(x):
        return "carry" if x.item() else "approach"

    args = (demos, phase, 3, 2, 123)
    windows, pools = select_windows(*args)
    assert (windows, pools) == select_windows(*args)
    assert pools == {"approach": 3, "carry": 1}
    assert len(windows) == len(set(windows)) == 3
    assert Window(0, 2, "carry") in windows
    for window in windows:
        assert window.step + 3 <= demos.length[window.episode]
        assert window.phase == phase(demos.traj[window.episode, window.step])


def test_identical_feedback_and_demo_controls_match_mppi_objective():
    def step(x, u):
        return x + u

    def stage(x, u, psi):
        return psi[..., 0] * x[..., 0] + u[..., 0].square()

    def terminal(x, psi):
        return psi[..., 0] * x[..., 0].square()

    def act(x, psi):
        return x * 0.5

    mppi = MPPI(step, stage, torch.tensor([-2.0]), torch.tensor([2.0]),
                MPPIConfig(horizon=2, num_samples=2), terminal_cost_fn=terminal)
    x0 = torch.tensor([[2.0]])
    psi = torch.tensor([[3.0]])
    demo = torch.tensor([[[1.0], [1.5]]])
    feedback = feedback_controls(step, act, x0, psi, 2)
    controls = torch.stack((demo, feedback, torch.zeros_like(demo)), dim=1)
    paths, total, steps, final = score_candidates(mppi, x0, controls, psi)
    torch.testing.assert_close(paths[0, 0, :, 0], torch.tensor([2.0, 3.0, 4.5]))
    torch.testing.assert_close(paths[0, 0], paths[0, 1])
    torch.testing.assert_close(steps, torch.tensor([[25.75, 25.75, 12.0]]))
    torch.testing.assert_close(final, torch.tensor([[60.75, 60.75, 12.0]]))
    torch.testing.assert_close(total, torch.tensor([[86.5, 86.5, 24.0]]))
    assert win_shares(total[0]) == [0.0, 0.0, 1.0]
    assert win_shares(total[0, :2]) == [0.5, 0.5]
