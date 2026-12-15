"""Summarize paired four-arm mechanism replays over PPO seeds within each function."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean

import yaml

from metrics import sharpe_ratio
from run_reward_mechanism import ARMS, MARKER, check_completed
from supplemental_experiment_utils import canonical_yaml_sha, read_json


# These conditions must agree before comparing arms or averaging PPO seeds.
MATCH_FIELDS = (
    'dataset', 'window', 'target', 'source_method', 'function_seed', 'score_source',
    'source_artifact_sha256', 'artifact_sha256', 'code_sha256', 'reward_rules_sha256',
    'periods', 'data_sha256', 'base_config_sha256', 'selection_sha256',
    'selection_input_sha256', 'runtime_sha256', 'ppo', 'device', 'torch_version',
    'python_version', 'turnover_basis', 'transaction_cost',
)


def read_arm(directory):
    row = read_json(directory / 'result.json')
    check_completed(directory, row['fingerprint'])
    cfg = yaml.safe_load((directory / 'resolved_config.yaml').read_text(encoding='utf-8'))
    exp = cfg['experiment']
    if (row['arm'] != directory.name or cfg['pbir']['reward_mode'] != row['arm']
            or cfg['ppo'] != row['ppo'] or row['llm_calls'] != 0
            or exp['fixed_artifact_sha256'] != row['artifact_sha256']
            or any(exp[k] != v for k, v in row['periods'].items())
            or cfg['portfolio']['transaction_cost'] != row['transaction_cost']
            or cfg['portfolio']['turnover_basis'] != row['turnover_basis']):
        raise ValueError(f"Inconsistent run metadata in {directory}")
    curve = read_json(directory / 'learning_curve.json')
    points = curve['points']
    steps = [point['training_steps'] for point in points]
    if (len(steps) < 2 or steps[0] != 0 or any(a >= b for a, b in zip(steps, steps[1:]))
            or steps[-1] != curve['total_training_steps'] or steps[-1] != row['total_training_steps']
            or curve['validation_period'] != exp['val_period'] or curve['test_period'] != exp['test_period']
            or curve['training_period'] != exp['train_period']):
        raise ValueError(f"Incomplete learning curve in {directory}")
    auc = sum((b['validation_sharpe'] + a['validation_sharpe']) / 2
              * (b['training_steps'] - a['training_steps']) for a, b in zip(points, points[1:])) / steps[-1]
    daily_returns = row['daily_returns']
    if len(daily_returns) < 2 or not all(math.isfinite(v) for v in daily_returns):
        raise ValueError(f"Invalid daily returns in {directory}")
    sharpe = sharpe_ratio(daily_returns)
    if not all(math.isfinite(x) and math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-10)
               for x, y in ((auc, curve['normalized_validation_sharpe_auc']),
                            (auc, row['normalized_validation_sharpe_auc']),
                            (sharpe, row['test_metrics']['test_sharpe']))):
        raise ValueError(f"Recalculated AUC or test Sharpe differs in {directory}")
    condition = {k: row[k] for k in MATCH_FIELDS}
    split_data = cfg.get('data', {})
    if 'observation_splits' in row or 'observation_splits' in split_data:
        if (row.get('observation_splits') != split_data.get('observation_splits')
                or row.get('split_ledger_sha256') != split_data.get('split_ledger_sha256')):
            raise ValueError(f"Inconsistent split adjustment in {directory}")
        condition.update(observation_splits=row['observation_splits'],
                         split_ledger_sha256=row.get('split_ledger_sha256'))
    condition.update(checkpoint_training_steps=steps, test_scored_days=len(daily_returns),
                     validation_scored_days=[p['validation_scored_steps'] for p in points])
    return condition, row['ppo_seed'], row['arm'], (auc, sharpe)


def analyze(root, expected_seeds=None, *, seed_folders=None):
    if not (root / MARKER).is_file():
        raise ValueError(f"Expected a mechanism results directory at {root}")
    groups = {}
    found_seeds = set()
    if seed_folders is None:
        seed_folders = sorted(root.glob('*/*/*/seed_*/*/*/ppo_*'))
    for folder in seed_folders:
        for arm in ARMS:
            directory = folder / arm
            if not directory.exists():
                continue
            condition, seed, observed_arm, metrics = read_arm(directory)
            _, by_seed = groups.setdefault(canonical_yaml_sha(condition),
                                           (condition, defaultdict(dict)))
            if observed_arm in by_seed[seed]:
                raise ValueError(f"Duplicate {observed_arm} for PPO seed {seed} at {directory}")
            by_seed[seed][observed_arm] = metrics
            found_seeds.add(seed)
    if not groups:
        raise ValueError(f"No completed four-arm runs found under {root}")
    wanted = set(expected_seeds) if expected_seeds is not None else found_seeds
    report = {'metrics': ['delta_validation_sharpe_auc', 'delta_test_sharpe'],
              'expected_ppo_seeds': sorted(wanted), 'function_groups': []}
    for condition, by_seed in groups.values():
        context = (f"{condition['target']} / {condition['source_method']} / "
                   f"{condition['score_source']} / function seed {condition['function_seed']}")
        if set(by_seed) != wanted:
            raise ValueError(f"{context}: expected PPO seeds {sorted(wanted)}, found {sorted(by_seed)}")
        contrasts = defaultdict(list)
        for seed, arms in sorted(by_seed.items()):
            missing = sorted(set(ARMS) - arms.keys())
            if missing:
                raise ValueError(f"{context} / PPO seed {seed}: missing matching arms {missing}")
            for reference, treatment in combinations(ARMS, 2):
                left, right = arms[treatment], arms[reference]
                contrasts[f'{treatment}_minus_{reference}'].append({
                    'ppo_seed': seed, 'delta_validation_sharpe_auc': left[0] - right[0],
                    'delta_test_sharpe': left[1] - right[1],
                })
        summaries = {}
        for name, pairs in contrasts.items():
            averages = {key: mean(pair[key] for pair in pairs) for key in report['metrics']}
            summaries[name] = {'seed_mean': averages, 'pairs': pairs}
        report['function_groups'].append({'condition': condition, 'contrasts': summaries})
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--expected-ppo-seeds', type=int, nargs='+',
                        help='Require exactly these seeds in every group; defaults to their observed union')
    parser.add_argument('--output', type=Path, help='Write a new JSON file; default prints to stdout')
    args = parser.parse_args(argv)
    try:
        report = analyze(args.results_dir, args.expected_ppo_seeds)
        content = json.dumps(report, indent=2, allow_nan=False)
        if args.output is None:
            print(content)
        else:
            with args.output.open('x', encoding='utf-8') as out:
                out.write(content + '\n')
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.exit(1, f"Analysis failed: {exc}\n")


if __name__ == '__main__':
    main()
