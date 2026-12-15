import json

import pytest
import yaml

from analyze_reward_mechanism import MATCH_FIELDS, analyze
from metrics import sharpe_ratio
from run_reward_mechanism import ARMS, MARKER
from supplemental_experiment_utils import file_sha256


def _save_arm(root, arm, index, seed=11, code_sha='code'):
    (root / MARKER).touch()
    folder = root / f'target/D1/W1/seed_42/pbir/generated/ppo_{seed}' / arm
    folder.mkdir(parents=True)
    periods = dict(train_period=['2019-01-01', '2019-12-31'], val_period=['2020-01-01', '2020-06-30'],
                   test_period=['2020-07-01', '2020-12-31'])
    ppo = {'max_episodes': 2}
    cost = {'turnover_basis': 'target', 'transaction_cost': 0.001}
    cfg = dict(ppo=ppo, portfolio=cost, pbir={'reward_mode': arm},
               experiment=dict(periods, fixed_artifact_sha256='artifact'))
    row = dict.fromkeys(MATCH_FIELDS, 'same across arms')
    returns = [-0.02, 0.01, 0.02 * (1 + index)]
    row.update(arm=arm, source_method='pbir', score_source='generated', target='target',
               function_seed=42, ppo_seed=seed, periods=periods, ppo=ppo, llm_calls=0,
               code_sha256=code_sha, artifact_sha256='artifact', total_training_steps=10,
               normalized_validation_sharpe_auc=index, fingerprint=f'{seed}-{arm}',
               daily_returns=returns, test_metrics={'test_sharpe': sharpe_ratio(returns)}, **cost)
    points = [{'training_steps': steps, 'validation_sharpe': index, 'validation_scored_steps': 26}
              for steps in (0, 10)]
    curve = dict(points=points, training_period=periods['train_period'], validation_period=periods['val_period'],
                 test_period=periods['test_period'], total_training_steps=10, normalized_validation_sharpe_auc=index)
    (folder / 'result.json').write_text(json.dumps(row))
    (folder / 'learning_curve.json').write_text(json.dumps(curve))
    (folder / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg))
    hashes = {p.name: file_sha256(p) for p in folder.iterdir()}
    (folder / 'completed.json').write_text(json.dumps(dict(fingerprint=row['fingerprint'], hashes=hashes)))
    return folder


def test_reports_paired_differences_and_seed_means(tmp_path):
    for seed, multiplier in [(11, 1), (29, 3)]:
        for i, arm in enumerate(ARMS):
            _save_arm(tmp_path, arm, i * multiplier, seed)
    report = analyze(tmp_path, [11, 29])
    group, = report['function_groups']
    assert len(group['contrasts']) == 6
    contrast = group['contrasts']['pbir_minus_matched_direct']
    assert [p['delta_validation_sharpe_auc'] for p in contrast['pairs']] == [1, 3]
    assert contrast['seed_mean']['delta_validation_sharpe_auc'] == 2
    with pytest.raises(ValueError, match='expected PPO seeds'):
        analyze(tmp_path, [11, 29, 47])


def test_incomplete_and_mismatched_sources_do_not_pair(tmp_path):
    for i, arm in enumerate(ARMS[:-1]):
        _save_arm(tmp_path, arm, i)
    with pytest.raises(ValueError, match='missing matching arms'):
        analyze(tmp_path)
    _save_arm(tmp_path, 'pbir', 3, code_sha='different program')
    with pytest.raises(ValueError, match='missing matching arms'):
        analyze(tmp_path)


def test_hash_mismatch_fails_before_analysis(tmp_path):
    folder = _save_arm(tmp_path, 'zero', 0)
    (folder / 'learning_curve.json').write_text('{}')
    with pytest.raises(ValueError, match='integrity failure'):
        analyze(tmp_path)
