import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from learning_curve import LearningCurve
from ppo_agent import PPOAgent


TRAIN = ['2020-01-01', '2020-03-31']
VALID = ['2020-04-01', '2020-06-30']
TEST = ['2020-07-01', '2020-09-30']


def test_auc_counts_only_training_steps_and_retains_random_streams():
    curve = LearningCurve({'validation_period': VALID, 'every_episodes': 2},
                          TRAIN, TEST, total_episodes=3)
    agent = SimpleNamespace(actor=torch.nn.Linear(2, 1), device=torch.device('cpu'))
    observed_periods = []
    values = iter([0.0, 1.0, 3.0])

    def evaluate(period):
        assert not agent.actor.training
        assert not torch.is_grad_enabled()
        observed_periods.append(period)
        random.random()
        np.random.rand()
        torch.rand(7)
        return {'validation_sharpe': next(values), 'validation_returns': [0.1, -0.1]}

    python_before = random.getstate()
    numpy_before = np.random.get_state()
    torch_before = torch.get_rng_state()
    curve.checkpoint(0, agent, evaluate)
    for episode in range(1, 4):
        curve.record_update(episode, 10, {'raw_advantage_variance': 0.5})
        curve.checkpoint(episode, agent, evaluate)
    data = curve.result()
    assert observed_periods == [tuple(VALID)] * 3
    assert [p['training_steps'] for p in data['points']] == [0, 20, 30]
    assert data['total_training_steps'] == 30
    assert data['normalized_validation_sharpe_auc'] == pytest.approx(1.0)
    assert len(data['training_updates']) == 3
    assert agent.actor.training
    assert random.getstate() == python_before
    numpy_after = np.random.get_state()
    assert np.array_equal(numpy_before[1], numpy_after[1])
    assert numpy_before[2:] == numpy_after[2:]
    assert torch.equal(torch.get_rng_state(), torch_before)


@pytest.mark.parametrize('validation', [TRAIN, TEST, ['2020-09-30', '2020-10-30']])
def test_curve_rejects_overlapping_or_late_validation(validation):
    with pytest.raises(ValueError, match='chronological, disjoint'):
        LearningCurve({'validation_period': validation}, TRAIN, TEST, 2)


def test_metadata_cannot_override_final_holdout():
    with pytest.raises(ValueError, match='must equal'):
        LearningCurve({'validation_period': VALID,
                       'test_period': ['2025-01-01', '2025-03-31']}, TRAIN, TEST, 2)


@pytest.mark.parametrize('twin', [True, False])
def test_training_errors_use_unstandardized_values_and_discounted_returns(twin, monkeypatch):
    monkeypatch.setenv('GIFT_TORCH_DEVICE', 'cpu')
    agent = PPOAgent(2, hidden_dim=8, n_assets=2, use_twin_critic=twin, seed=4,
                     gamma=0.5, gae_lambda=0, epochs_per_update=1)
    for p in agent.critic.parameters():
        torch.nn.init.zeros_(p)
    states = np.array([[0.2, 0.3], [1.0, 0.0]], dtype=np.float32)
    actions, log_probs = zip(*(agent.select_action(state) for state in states))
    out = agent.update(states, actions, log_probs, [1.0, 3.0], [False, True],
                       states[-1], collect_diagnostics=True)
    # Raw advantages [1, 3], terminal discounted returns [2.5, 3].
    assert out['raw_advantage_variance'] == pytest.approx(1.0)
    assert out['value_rmse_discounted_return'] == pytest.approx(np.sqrt((2.5**2 + 3**2) / 2))
