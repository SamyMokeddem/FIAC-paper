import pytest
import torch

from Algos.F_TD_AC import lambda_returns

GAMMA = 0.5
REWARDS = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
DONES = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
NEXT_VALUES = torch.tensor([[10.0, 20.0, 30.0, 40.0]])


@pytest.mark.parametrize("lam, expected", [
    # one-step TD: r_t + gamma * F_t+1 * (1 - done_t)
    (0.0, [6.0, 2.0, 18.0, 24.0]),
    # discounted reward sum, cut at the done, bootstrapped with next_values[:, -1] at the end
    (1.0, [2.0, 2.0, 15.0, 24.0]),
    # t=2: 3 + 0.5 * (0.5*30 + 0.5*24); t=0: 1 + 0.5 * (0.5*10 + 0.5*2)
    (0.5, [4.0, 2.0, 16.5, 24.0]),
])
def test_lambda_returns_hand_computed(lam, expected):
    G = lambda_returns(REWARDS, DONES, NEXT_VALUES, GAMMA, lam)
    assert torch.allclose(G, torch.tensor([expected]))


def reference_critic_target(rewards, dones, next_values, gamma, lambda_coef):
    # the recursion F_TD_AC.train() inlined before lambda_returns() was factored out
    G_t_lambda = torch.zeros_like(rewards)
    future_return = next_values[:, -1]
    for t in reversed(range(rewards.shape[1])):
        bootstrap_mix = (1 - lambda_coef) * next_values[:, t] + lambda_coef * future_return
        G_t_lambda[:, t] = rewards[:, t] + gamma * bootstrap_mix * (1 - dones[:, t])
        future_return = G_t_lambda[:, t]
    return G_t_lambda


@pytest.mark.parametrize("lam", [0.0, 0.5, 0.95, 1.0])
def test_lambda_returns_matches_previous_critic_target(lam):
    torch.manual_seed(0)
    rewards = torch.randn(3, 7)
    dones = (torch.rand(3, 7) < 0.2).float()
    next_values = torch.randn(3, 7)
    assert torch.equal(lambda_returns(rewards, dones, next_values, 0.99, lam),
                       reference_critic_target(rewards, dones, next_values, 0.99, lam))
