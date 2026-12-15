import json
from math import prod
from statistics import mean

import pytest
import yaml

from analyze_reward_mechanism import MATCH_FIELDS
from metrics import max_drawdown, sharpe_ratio
from run_revision_experiments import report
from summarize_revision_sensitivity import (
    ARMS, BASES, BLOCKS, FUNCTIONS, MARKER, METRICS, PPO_SEEDS, PROJECT_DIR, REFERENCES, SPLIT_WINDOWS,
    expected_folders, summarize, target_name, verified_rows,
)
from supplemental_experiment_utils import file_sha256, read_json


def synthetic_effects():
    groups = {b:{} for b in BASES}
    changes = []
    for func in FUNCTIONS:
        shifts = {ref:{} for ref in REFERENCES}
        for seed in PPO_SEEDS:
            block = (*func, seed)
            direction = [2., -1., .5][PPO_SEEDS.index(seed)] if func[:2] == SPLIT_WINDOWS[0] else 0.
            for arm, raw, split in (("zero", 1., 1.), ("direct", 2., 3.),
                                    ("matched_direct", 2., 2. + direction/2), ("pbir", 4., 4. + direction)):
                for basis, value in zip(BASES, (raw,split)):
                    groups[basis][(*block,arm)] = dict(zip(METRICS,(value, 10*value, 1., .4)))
            shifts["zero"][str(seed)] = direction
            shifts["matched_direct"][str(seed)] = direction / 2
        for ref in REFERENCES:
            changes.append(dict(dataset=func[0], window=func[1], source=func[2], contrast=f"pbir_minus_{ref}",
                                split_minus_raw_by_seed=shifts[ref], mean=mean(shifts[ref].values())))
    return groups, changes


def test_exact_effects_and_market_window_weights():
    groups, changes = synthetic_effects()
    result = summarize(groups, changes)
    pb = result["overall"]["primary"]["pbir_minus_zero"]
    assert (result["eight_arm_pairs"], pb["raw"], pb["split"], pb["change"]) == (36, 3., 3.+1/12, 1/12)
    assert pb["change_direction"] == {"positive":4, "negative":2, "zero":30}
    assert result["overall"]["primary"]["pbir_minus_matched_direct"]["change"] == pytest.approx(1/24)
    assert result["by_panel_window"][0]["primary"]["pbir_minus_zero"]["share_of_absolute_paired_changes"] == 1.
    assert result["largest_absolute_change_share"]["pbir_minus_zero"] == {
        "share":1., "panel_windows":[list(SPLIT_WINDOWS[0])]}
    assert result["overall"]["arm_levels"]["pbir"]["split_minus_raw"]["test_total_return"] == pytest.approx(10/12)
    assert {w:r["eight_arm_pairs"] for w,r in result["by_calendar_window"].items()} == {"W1":6,"W3":12,"W4":12,"W5":6}
    assert len(result["by_function"]) == 12


def test_incomplete_duplicate_and_wrong_signed_difference_fail():
    groups, changes = synthetic_effects()
    with pytest.raises(ValueError, match="duplicated"):
        summarize(groups, changes + [changes[0]])
    changes[0]["split_minus_raw_by_seed"]["11"] *= -1
    with pytest.raises(ValueError, match="Archived contrast"):
        summarize(groups, changes)
    groups["raw"].pop(next(iter(groups["raw"])))
    with pytest.raises(ValueError, match="36 complete"):
        summarize(groups, changes)


def test_full_official_report_round_trip_from_synthetic_receipts(tmp_path):
    ledger = read_json(PROJECT_DIR / "configs/actions/finsaber_historical_splits.json")
    for basis in BASES:
        folder = tmp_path / basis
        folder.mkdir()
        (folder / MARKER).touch()
    for key, folder in expected_folders(tmp_path).items():
        basis, ds, w, source, seed, arm = key
        folder.mkdir(parents=True)
        periods = {"train_period":["2017-01-03","2017-05-01"], "val_period":["2017-05-02","2017-08-31"],
                   "test_period":["2017-09-01","2017-12-29"]}
        index = ARMS.index(arm) + (seed - 11) / 50
        returns = [-.02, .01, .02 + index*.01 + (.001*index if basis=="split" else 0.)]
        auc = .25 + index
        tc = {"turnover_basis":"previous_target", "transaction_cost":.001}
        ppo = {"max_episodes":50}
        row = dict.fromkeys(MATCH_FIELDS, "fixture")
        row.update(dataset=ds, window=w, source_method=source, function_seed=42, ppo_seed=seed, arm=arm,
                   ppo=ppo, periods=periods, llm_calls=0, target=target_name(ds,w), score_source="generated",
                   fingerprint="synthetic", daily_returns=returns, total_training_steps=100, **tc,
                   normalized_validation_sharpe_auc=auc, test_metrics={
                       "test_sharpe":sharpe_ratio(returns), "test_total_return":100*(prod(1+x for x in returns)-1),
                       "test_max_drawdown":max_drawdown(returns)})
        cfg = dict(ppo=ppo, portfolio=tc, pbir={"reward_mode":arm}, experiment=dict(periods,fixed_artifact_sha256="fixture"))
        if basis=="split":
            cfg["data"] = {"observation_splits":ledger, "split_ledger_sha256":"synthetic-ledger"}
            row.update(cfg["data"])
        points = [{"training_steps":t, "validation_sharpe":auc, "validation_scored_steps":21} for t in (0,100)]
        curve = dict(points=points, total_training_steps=100, normalized_validation_sharpe_auc=auc,
                     validation_period=periods["val_period"], training_period=periods["train_period"],
                     test_period=periods["test_period"])
        (folder/"resolved_config.yaml").write_text(yaml.safe_dump(cfg))
        (folder/"learning_curve.json").write_text(json.dumps(curve))
        (folder/"result.json").write_text(json.dumps(row))
        hashes = {p.name:file_sha256(p) for p in folder.iterdir()}
        (folder/"completed.json").write_text(json.dumps(dict(fingerprint="synthetic", hashes=hashes)))
    report("sensitivity", tmp_path)
    official = read_json(tmp_path / "sensitivity_summary.json")
    rows = verified_rows(tmp_path, official)
    assert summarize(rows, official["change_in_paired_sharpe"])["verified_runs"] == 288
    bad = official["conditions"]["raw"]["function_groups"][0]["contrasts"]["pbir_minus_zero"]["pairs"][0]
    bad["delta_test_sharpe"] += 1
    with pytest.raises(ValueError, match="Archived raw contrast"):
        verified_rows(tmp_path, official)
    extra = tmp_path / "raw/completed.json"
    extra.write_text("{}")
    with pytest.raises(ValueError, match="unexpected formal"):
        verified_rows(tmp_path, official)
