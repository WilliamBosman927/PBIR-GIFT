import json
from datetime import date, timedelta

import pytest

from final_paired_runner import materialize_shared_code_artifact
from run_reward_mechanism import (
    check_completed, require_output, split_market_dates, verified_source,
)
from supplemental_experiment_utils import file_sha256


def test_replay_preserves_last_test_half_after_holding_out_validation():
    # Use 180 dates so each interval has sufficient warm-up history.
    dates = [(date(2020, 1, 1) + timedelta(days=n)).isoformat() for n in range(180)]
    assert split_market_dates(dates, [dates[0], dates[-1]], "2019-12-31") == {
        "train_period": [dates[0], dates[59]],
        "val_period": [dates[60], dates[89]],
        "test_period": [dates[90], dates[-1]],
    }
    with pytest.raises(ValueError, match="overlaps"):
        split_market_dates(dates, [dates[0], dates[-1]], dates[0])
    with pytest.raises(ValueError, match="trading dates"):
        split_market_dates(dates, [dates[0], dates[60]], "2019-12-31")


def test_pure_gift_sources_use_their_own_selected_iteration_and_rules(tmp_path):
    source = tmp_path / "source"
    cell = source / "portfolio_5stocks/W1/seed_42"
    method = cell / "methods/pure_gift"
    iteration = method / "iteration_2"
    iteration.mkdir(parents=True)
    (cell / "final_pair_summary.json").write_text(json.dumps({
        "status": "completed", "selection_sha256": "frozen",
    }))
    (method / "summary.json").write_text('{"best_iteration":2}')
    (iteration / "config.json").write_text('{"reward_rules":[],"lambda":0.75}')
    (iteration / "code.py").write_text(
        "import numpy as np\ndef revise_state(s):\n    return np.concatenate([s,[0.1]])\n"
        "def intrinsic_reward(updated_s):\n    return float(updated_s[-1])\n")
    manifest, _, digest = materialize_shared_code_artifact(
        source, tmp_path / "out", "portfolio_5stocks", "W1", 42, source_method="pure_gift")
    assert digest == file_sha256(manifest)
    checked = verified_source(manifest, "portfolio_5stocks", "W1", 42, "pure_gift", "frozen")
    assert checked["source"]["best_iteration"] == 2
    rules = manifest.parent / checked["reward_config_file"]
    assert json.loads(rules.read_text())["lambda"] == 0.75
    with pytest.raises(ValueError, match="provenance"):
        verified_source(manifest, "portfolio_5stocks", "W1", 42, "pbir", "frozen")
    rules.write_text("{}")
    with pytest.raises(ValueError, match="reward_config"):
        verified_source(manifest, "portfolio_5stocks", "W1", 42, "pure_gift", "frozen")


def test_resume_checks_inputs_and_archived_outputs(tmp_path):
    dest = tmp_path / "root"
    dest.mkdir()
    (dest / "unrelated").touch()
    with pytest.raises(ValueError, match="unrelated"):
        require_output(dest, [])
    for name in ("result.json", "learning_curve.json", "resolved_config.yaml"):
        (dest / name).write_text("{}")
    (dest / "completed.json").write_text(json.dumps({
        "fingerprint": "a", "hashes": {name: file_sha256(dest / name)
        for name in ("result.json", "learning_curve.json", "resolved_config.yaml")},
    }))
    assert check_completed(dest, "a")
    with pytest.raises(ValueError, match="inputs changed"):
        check_completed(dest, "b")
    (dest / "learning_curve.json").write_text("[]")
    with pytest.raises(ValueError, match="integrity"):
        check_completed(dest, "a")

def test_external_holdout_checks_both_original_panels_and_latest_window():
    from run_reward_mechanism import verify_target

    external = ["A", "B", "C", "D", "E"]
    verify_target(external, "2024-01-01", disjoint=True, unseen=True)
    with pytest.raises(ValueError, match="historical tickers"):
        verify_target(external[:-1] + ["CAT"], "2024-01-01", disjoint=True, unseen=True)
    with pytest.raises(ValueError, match="historical evaluation"):
        verify_target(external, "2023-09-01", disjoint=True, unseen=True)
