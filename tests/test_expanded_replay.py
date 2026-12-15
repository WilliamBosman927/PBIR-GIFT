"""Portfolio-width and paired-holdout regressions on synthetic training data."""
from datetime import date, timedelta
import hashlib
import json
import pickle

import numpy as np
import pytest
import yaml

from reward_rules import (
    rule_momentum_alignment, rule_penalize_concentration, rule_regime_defensive,
    rule_reward_diversification,
)
from run_reward_mechanism import ARMS, PROJECT_DIR, main, verify_revision_holdout


def test_sixth_stock_and_cash_have_distinct_rule_roles():
    sixth = np.eye(7)[5]
    cash = np.eye(7)[6]
    risk = np.array([0., 0., 1.])
    assert rule_penalize_concentration(sixth, {}) < 0
    assert rule_penalize_concentration(cash, {}) == 0
    assert rule_regime_defensive(sixth, {}, regime_vector=risk) == 0
    assert rule_regime_defensive(cash, {}, regime_vector=risk) > 0
    assert rule_reward_diversification(np.array([.4, .3, 0, 0, 0, .3, 0]), {}) > 0
    assert rule_momentum_alignment(sixth, {}, portfolio_features={"momentum_rank": sixth[:-1]}) > 0


def test_revision_preflight_checks_both_configs_and_design_cutoff(tmp_path):
    a, b = list("ABCDEF"), list("GHIJKL")
    period = ["2024-07-01", "2025-12-31"]
    configs = {}
    for label, peer, stocks in (("A", "B", a), ("B", "A", b)):
        configs[label] = {"data": {"tickers": stocks}, "experiment": {
            "test_period": period, "holdout_peer_config": f"holdout_{peer}.yaml"}}
    universe = {"panels": {"A": a, "B": b}, "window": period, "excluded": ["MSFT"],
                "roster": a + b}

    def verify():
        for label in configs:
            (tmp_path / f"holdout_{label}.yaml").write_text(yaml.safe_dump(configs[label]))
        (tmp_path / "holdout_universe.yaml").write_text(yaml.safe_dump(universe))
        return verify_revision_holdout(configs["A"], tmp_path / "holdout_A.yaml")

    assert len(verify()["holdout_peer_config_sha256"]) == 64
    universe["excluded"].append("G")
    with pytest.raises(ValueError, match="previously named"):
        verify()
    universe["excluded"].pop()
    b[0] = "A"
    with pytest.raises(ValueError, match="overlap"):
        verify()
    b[0] = "G"
    period[0] = "2024-06-28"
    with pytest.raises(ValueError, match="after 2024-06-28"):
        verify()


def test_six_stock_four_arm_replay_uses_seven_actions(tmp_path, monkeypatch):
    monkeypatch.setenv("GIFT_TORCH_DEVICE", "cpu")
    # Exercise the real CLI, optimizer, four reward modes and final evaluation.
    tickers = list("ABCDEF")
    data = {}
    for i in range(144):
        day = (date(2025, 1, 1) + timedelta(days=i)).isoformat()
        prices = {}
        for j, ticker in enumerate(tickers):
            close = 50 + j + i * .02 + np.sin(i / (j + 3))
            prices[ticker] = dict(open=close, high=close+.1, low=close-.1,
                                  close=close, adjusted_close=close, volume=1000+i)
        data[day] = {"price": prices}
    data_path = tmp_path / "prices.pkl"
    data_path.write_bytes(pickle.dumps(data))
    config = yaml.safe_load((PROJECT_DIR / "config_W1.yaml").read_text())
    config["data"] = dict(tickers=tickers, pickle_file=str(data_path))
    config["experiment"]["test_period"] = [min(data), max(data)]
    config["ppo"]["hidden_dim"] = 16
    target = tmp_path / "expanded.yaml"
    target.write_text(yaml.safe_dump(config))
    selection = tmp_path / "selection.yaml"
    selection.write_text(yaml.safe_dump({
        "protocol": {"stage": "A_selected", "validation_period": ["2018-01-01", "2018-06-30"],
                     "combined_confirmation": {"status": "completed"}},
        "ppo": {key: config["ppo"][key] for key in (
            "epochs_per_update", "max_episodes", "actor_lr", "clip_epsilon", "entropy_coef")},
    }))
    source = tmp_path / "source"
    cell = source / "portfolio_5stocks/W1/seed_42"
    method = cell / "methods/pure_gift"
    iteration = method / "iteration_1"
    iteration.mkdir(parents=True)
    (cell / "final_pair_summary.json").write_text(json.dumps({
        "status": "completed", "selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(),
    }))
    (method / "summary.json").write_text('{"best_iteration":1}')
    (iteration / "config.json").write_text('{"reward_rules":[],"lambda":0.5}')
    (iteration / "code.py").write_text(
        "import numpy as np\ndef revise_state(s):\n"
        "    return np.concatenate([s,[np.sin(s[-1])]])\n"
        "def intrinsic_reward(updated_s):\n    return float(updated_s[-1])\n")
    root = tmp_path / "results"
    assert main(["--target-config", str(target), "--source-methods", "pure_gift",
                 "--source-root", str(source), "--selection", str(selection),
                 "--function-seeds", "42", "--ppo-seeds", "11", "--episodes", "1",
                 "--results-dir", str(root)]) == 0
    outputs = list(root.rglob("result.json"))
    assert {p.parent.name for p in outputs} == set(ARMS)
    for path in outputs:
        result = json.loads(path.read_text())
        weights = result["test_metrics"]["test_avg_weights"]
        assert set(weights) == set(tickers) | {"CASH"}
        assert sum(weights.values()) == pytest.approx(1, abs=1e-5)
        assert result["llm_calls"] == 0
