"""Synthetic dated paths. These tests do not access the holdout market data or results."""
from copy import deepcopy

import numpy as np
import pytest

from bootstrap_revision_holdout import (
    ARMS, CONTRASTS, GROUPS, PPO_SEEDS, REFERENCES, block_intervals, check_points, common_calendar,
)
from metrics import sharpe_ratio


def daily_paths():
    rng = np.random.default_rng(91)
    return rng.normal(.0003, .015, (len(GROUPS), len(PPO_SEEDS), len(ARMS), 23))


def reference(paths):
    blocks, totals = [], {c: [] for c in CONTRASTS}
    for g, (target, source) in enumerate(GROUPS):
        primary = {}
        for ref, name in zip(REFERENCES, CONTRASTS):
            pairs = []
            for s, seed in enumerate(PPO_SEEDS):
                diff = sharpe_ratio(paths[g, s, ARMS.index("pbir")]) - sharpe_ratio(paths[g, s, ARMS.index(ref)])
                pairs.append({"ppo_seed": seed, "delta_test_sharpe": diff})
            totals[name].append(np.mean([p["delta_test_sharpe"] for p in pairs]))
            primary[name] = {"pairs": pairs}
        blocks.append({"target": target, "source_method": source, "primary": primary})
    return {"blocks": blocks, "overall_primary": {c: {"equal_block_mean": np.mean(totals[c])} for c in CONTRASTS}}


def test_point_agrees_with_scalar_primary_at_each_seed_and_block():
    paths = daily_paths()
    report = reference(paths)
    points = check_points(paths, report)
    np.testing.assert_allclose(points, [report["overall_primary"][c]["equal_block_mean"] for c in CONTRASTS])
    wrong_seed = deepcopy(report)
    wrong_seed["blocks"][0]["primary"][CONTRASTS[0]]["pairs"][0]["delta_test_sharpe"] += .1
    with pytest.raises(ValueError, match="Seed-paired"):
        check_points(paths, wrong_seed)
    report["overall_primary"][CONTRASTS[0]]["equal_block_mean"] += .1
    with pytest.raises(ValueError, match="Equal-block"):
        check_points(paths, report)


def test_every_path_uses_identical_circular_blocks_and_batches_are_invariant():
    paths = daily_paths()
    days, length, draws = paths.shape[-1], 5, 16
    rng = np.random.default_rng(20261204)
    means = []
    wrapped = False
    for _ in range(draws):
        sampled = []
        while len(sampled) < days:
            start = int(rng.integers(days))
            wrapped |= start + length > days
            sampled.extend((start + offset) % days for offset in range(length))
        primary = reference(paths[..., sampled[:days]])["overall_primary"]
        means.append([primary[c]["equal_block_mean"] for c in CONTRASTS])
    assert wrapped
    expected = np.quantile(means, [.025,.975], axis=0, method="linear")
    for batch in (1, 7):
        np.testing.assert_allclose(block_intervals(paths, length, draws, batch=batch), expected, atol=1e-12)


@pytest.mark.parametrize("length", [5, 10, 20])
def test_matching_arms_yield_zero_width_zero_interval(length):
    paths = daily_paths()
    for ref in REFERENCES:
        paths[:, :, ARMS.index(ref)] = paths[:, :, ARMS.index("pbir")]
    np.testing.assert_array_equal(block_intervals(paths, length, 64), np.zeros((2, 2)))


def test_scored_dates_are_unique_aligned_and_ordered():
    dates = ["2025-05-02", "2025-05-05", "2025-05-06", "2025-05-07"]
    endpoints = [dates[0], dates[-1]]
    assert common_calendar([dates, dates.copy()], 4, endpoints) == dates
    for altered in ([*dates[:2], *dates[1:2], dates[-1]], [dates[0],dates[2],dates[1],dates[3]],
                    [dates[0], "2025-05-03", dates[2], dates[3]], dates[:-1]):
        with pytest.raises(ValueError, match="unique scored dates"):
            common_calendar([dates, altered], 4, endpoints)
    with pytest.raises(ValueError, match="unique scored dates"):
        common_calendar([dates[:2] * 2, dates[:2] * 2], 4, endpoints)
