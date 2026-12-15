"""Mathematical and configuration tests for PBIR-GIFT."""

import pickle
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from portfolio_env import PortfolioEnv
from prompts import build_init_prompt


def _write_market(path: Path, n_days: int = 25) -> None:
    market = {}
    start = date(2020, 1, 1)
    for idx in range(n_days):
        day = (start + timedelta(days=idx)).isoformat()
        price = 100.0 + idx
        market[day] = {
            'price': {
                'AAA': {
                    'close': price,
                    'open': price,
                    'high': price,
                    'low': price,
                    'volume': 1_000.0,
                    'adjusted_close': price,
                }
            }
        }
    with path.open('wb') as handle:
        pickle.dump(market, handle)


def _config(enabled=True, gamma=0.9, configured_gamma=None,
            terminal_zero=True):
    pbir = {
        'enabled': enabled,
        'scale': 1.0,
        'potential_clip': 10.0,
        'shaping_clip': 0.0,
        'terminal_zero': terminal_zero,
    }
    if configured_gamma is not None:
        pbir['gamma'] = configured_gamma
    return {
        'data': {'tickers': ['AAA']},
        'ppo': {'gamma': gamma},
        'portfolio': {'default_lambda': 0.0},
        'pbir': pbir,
    }


def _identity(state):
    return state


def _price_potential(state):
    # At reset and later, the final close in the 20-day window is index 114.
    return float(state[114] / 100.0)


def _env(tmp_path, enabled=True, gamma=0.9):
    data_path = tmp_path / 'market.pkl'
    _write_market(data_path)
    return PortfolioEnv(
        str(data_path),
        _config(enabled=enabled, gamma=gamma),
        revise_state_fn=_identity,
        intrinsic_reward_fn=_price_potential,
    )


def test_pbir_uses_potential_difference(tmp_path):
    env = _env(tmp_path)
    env.reset()
    _, _, done, info = env.step(np.array([0.5, 0.5]))

    assert not done
    assert info['potential_current'] == pytest.approx(1.20)
    assert info['potential_next'] == pytest.approx(1.21)
    assert info['intrinsic_reward'] == pytest.approx(0.9 * 1.21 - 1.20)


def test_terminal_potential_is_zero_and_discounted_sum_telescopes(tmp_path):
    gamma = 0.9
    env = _env(tmp_path, gamma=gamma)
    env.reset()
    shaping = []
    terminal_info = None
    done = False
    while not done:
        _, _, done, terminal_info = env.step(np.array([0.5, 0.5]))
        shaping.append(terminal_info['intrinsic_reward'])

    assert terminal_info['potential_next'] == 0.0
    assert terminal_info['raw_potential_next'] == pytest.approx(1.24)
    assert terminal_info['intrinsic_reward'] == pytest.approx(-1.23)
    discounted = sum((gamma ** idx) * value
                     for idx, value in enumerate(shaping))
    assert discounted == pytest.approx(-1.20)


def test_terminal_zero_ablation_retains_raw_terminal_potential(tmp_path):
    data_path = tmp_path / 'market.pkl'
    _write_market(data_path)
    env = PortfolioEnv(
        str(data_path),
        _config(enabled=True, gamma=0.9, terminal_zero=False),
        revise_state_fn=_identity,
        intrinsic_reward_fn=_price_potential,
    )
    env.reset()
    done = False
    terminal_info = None
    while not done:
        _, _, done, terminal_info = env.step(np.array([0.5, 0.5]))
    assert terminal_info['potential_next'] == pytest.approx(1.24)
    assert terminal_info['pbir_terminal_zero'] is False


def test_disabled_pbir_reproduces_pure_gift_direct_signal(tmp_path):
    env = _env(tmp_path, enabled=False)
    env.reset()
    _, _, _, info = env.step(np.array([0.5, 0.5]))
    assert info['intrinsic_reward'] == pytest.approx(1.21)


def test_pbir_gamma_cannot_diverge_from_ppo_gamma(tmp_path):
    data_path = tmp_path / 'market.pkl'
    _write_market(data_path)
    with pytest.raises(ValueError, match='PBIR gamma must equal ppo.gamma'):
        PortfolioEnv(
            str(data_path),
            _config(enabled=True, gamma=0.99, configured_gamma=0.90),
            revise_state_fn=_identity,
            intrinsic_reward_fn=_price_potential,
        )


def test_generation_prompt_defines_intrinsic_reward_as_phi():
    prompt = build_init_prompt('synthetic market statistics')
    assert 'state potential Phi(s)' in prompt
    assert 'gamma * Phi(s_next) - Phi(s_t)' in prompt
    assert 'DO NOT encode any of the following in Phi(s)' in prompt
    assert 'realized portfolio return' in prompt


def test_pure_gift_prompt_defines_direct_intrinsic_reward():
    prompt = build_init_prompt(
        'synthetic market statistics', pbir_enabled=False)
    assert 'DIRECT INTRINSIC REWARD SEMANTICS (PURE GIFT CONTROL)' in prompt
    assert 'directly produces the' in prompt
    assert 'does NOT compute gamma*Phi' in prompt
    assert 'POTENTIAL-BASED INTRINSIC REWARD SEMANTICS' not in prompt


def test_explicit_reward_arms_keep_observations_rules_and_market_returns(tmp_path):
    path = tmp_path / 'market.pkl'
    _write_market(path)
    actions = np.array([0.75, 0.25])

    def revised(state):
        return np.append(state, state[114])

    def fixed_rule(**kwargs):
        return 0.15, {'fixed_rule': True}

    paths = {}
    for mode in ('direct', 'matched_direct', 'pbir', 'zero'):
        cfg = _config(enabled=(mode != 'pbir'))
        cfg['pbir'].update(reward_mode=mode, shaping_clip=0.20, scale=1.5)
        env = PortfolioEnv(str(path), cfg, revise_state_fn=revised,
                           intrinsic_reward_fn=_price_potential, reward_rules_fn=fixed_rule)
        if mode == 'matched_direct':
            calibration = env.fit_direct_reward_scale()
        initial = env.reset()
        observations, financial, aux, base_with_rules = [initial], [], [], []
        done = False
        while not done:
            state, reward, done, info = env.step(actions)
            observations.append(state)
            financial.append(info['portfolio_return'])
            aux.append(info['intrinsic_reward'])
            base_with_rules.append(reward - info['intrinsic_reward'])
            assert info['trigger_log'] == {'fixed_rule': True}
        paths[mode] = np.array(aux)
        assert np.allclose(base_with_rules, np.asarray(financial) + 0.15)
        if mode == 'direct':
            reference_states, reference_returns = observations, financial
        else:
            np.testing.assert_allclose(observations, reference_states)
            np.testing.assert_allclose(financial, reference_returns)
    np.testing.assert_array_equal(paths['zero'], 0.0)
    np.testing.assert_allclose(paths['direct'], [1.21, 1.22, 1.23, 1.24])
    assert paths['pbir'][-1] == pytest.approx(-0.2)
    assert calibration['n_transitions'] == 4
    assert calibration['direct_std'] == pytest.approx(np.std(paths['direct']))
    assert calibration['pbir_std'] == pytest.approx(np.std(paths['pbir']))
    np.testing.assert_allclose(paths['matched_direct'], calibration['direct_scale'] * paths['direct'])
    assert np.std(paths['matched_direct']) == pytest.approx(np.std(paths['pbir']))


def test_matched_direct_requires_and_reuses_frozen_training_scale(tmp_path):
    path = tmp_path / 'market.pkl'
    _write_market(path, n_days=65)
    cfg = _config()
    cfg['pbir']['reward_mode'] = 'matched_direct'
    kwargs = dict(revise_state_fn=_identity, intrinsic_reward_fn=_price_potential)
    train = PortfolioEnv(str(path), cfg, train_period=('2020-01-01', '2020-01-30'), **kwargs)
    audit = train.fit_direct_reward_scale()
    test_period = ('2020-02-01', '2020-03-05')
    actions = np.array([0.5, 0.5])
    unfitted = PortfolioEnv(str(path), cfg, train_period=test_period, **kwargs)
    unfitted.reset()
    with pytest.raises(ValueError, match='fitted on the training period'):
        unfitted.step(actions)
    env = PortfolioEnv(str(path), cfg, train_period=test_period,
                       direct_scale=audit['direct_scale'], **kwargs)
    env.reset()
    _, _, _, info = env.step(actions)
    assert audit['period'] == ['2020-01-01', '2020-01-30']
    assert audit['scored_period'] == ['2020-01-22', '2020-01-30']
    assert info['intrinsic_reward'] == pytest.approx(info['raw_potential_next'] * audit['direct_scale'])


def test_scale_matching_constant_signal(tmp_path):
    path = tmp_path / 'market.pkl'
    _write_market(path)
    cfg = _config()
    cfg['pbir']['reward_mode'] = 'matched_direct'
    env = PortfolioEnv(str(path), cfg, revise_state_fn=_identity,
                       intrinsic_reward_fn=lambda state: 1.0)
    with pytest.raises(ValueError, match='Constant direct reward cannot match'):
        env.fit_direct_reward_scale()
    env.intrinsic_reward_fn = lambda state: 0.0
    audit = env.fit_direct_reward_scale()
    assert audit['status'] == 'both_constant'
    assert audit['direct_scale'] == 1.0


@pytest.mark.parametrize('basis, target, turnover, fee', [
    (None, [0.5, 0.5], 0.0, 0.0),
    ('previous_target', [1.0, 0.0], 0.5, 0.05),
    ('drifted', [0.5, 0.5], 1 / 6, 0.025),
    ('drifted', [2 / 3, 1 / 3], 0.0, 0.0),
])
def test_turnover_at_rebalance(tmp_path, basis, target, turnover, fee):
    path = tmp_path / 'market.pkl'
    _write_market(path)
    with path.open('rb') as handle:
        market = pickle.load(handle)
    # On this step the equity doubles, cash earns zero and pretrade NAV is 1.5.
    market['2020-01-22']['price']['AAA'].update(close=240.0, adjusted_close=240.0)
    with path.open('wb') as handle:
        pickle.dump(market, handle)
    cfg = _config()
    if basis is not None:
        cfg['portfolio']['turnover_basis'] = basis

    def turnover_rule(weights, prev_weights, **kwargs):
        return 0.0, {'rule_turnover': float(np.abs(weights - prev_weights).sum() / 2)}

    env = PortfolioEnv(str(path), cfg, reward_rules_fn=turnover_rule, transaction_cost=0.1)
    env.reset()
    _, _, _, info = env.step(np.asarray(target))
    assert info['turnover_basis'] == (basis or 'previous_target')
    assert info['turnover'] == pytest.approx(turnover)
    assert info['trigger_log']['rule_turnover'] == pytest.approx(turnover)
    assert info['transaction_cost'] == pytest.approx(fee)
    assert info['portfolio_value'] == pytest.approx(1.5 - fee)
