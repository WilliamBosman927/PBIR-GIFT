"""Offline validation of D2 fixed target cost and learning diagnostics."""
import copy
import pickle
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import d2_diagnostics as dx
from scripts import d2_evaluate as ev
from scripts.d2_study import prepared


def test_constant_target_still_has_drift_turnover_and_pretrade_cost():
    # Start at 50 percent stock and 50 percent cash. The stock doubles on day one.
    w = np.array([[.5, .5], [.5, .5]])
    returns = np.array([[1., 0.], [0., 0.]])
    net, turn, cost = dx.reprice(w, w[0], returns, "drifted", 10, False)
    np.testing.assert_allclose(turn, [1/6, 0])
    np.testing.assert_allclose(cost, [.001/4, 0])
    np.testing.assert_allclose(net, [.5-.001/4, 0])
    net, turn, cost = dx.reprice(w, w[0], returns, "previous_target", 10, False)
    np.testing.assert_allclose(turn, 0)
    np.testing.assert_allclose(net, [.5, 0])
    with pytest.raises(ValueError):
        dx.reprice(w, w[0], returns, "unknown", 10, True)
    with pytest.raises(ValueError):
        dx.reprice(w, w[0], returns, "drifted", -1, True)


def test_real_w1_equal_weight_matches_both_accounting_modes(tmp_path):
    if not (Path(__file__).resolve().parents[1]/"data/revision/historical_disjoint_v1").exists():
        pytest.skip("Requires the private D2 input directory")
    spec = prepared("W1")
    _, cfg, row = ev.unit(spec, tmp_path, "equal_weight", 11)
    result, _ = ev.train(spec, cfg, row, tmp_path)
    original = copy.deepcopy(result)
    market = pickle.loads(Path(spec["data"]).read_bytes())
    costs = dx.replays(result, market)
    assert len(costs) == 8
    for item in costs:
        trial = copy.deepcopy(cfg)
        trial["portfolio"]["transaction_cost"] = item["bp"] / 10000
        trial["portfolio"]["turnover_basis"] = item["basis"]
        env = ev.score_test(spec, trial, {}, {})
        m = env["test_metrics"]
        assert item["sharpe"] == pytest.approx(m["test_sharpe"], abs=1e-10)
        assert item["total_return_pct"] == pytest.approx(m["test_total_return"], abs=1e-10)
        assert item["one_way_turnover"] == pytest.approx(sum(env["daily_turnover"]), abs=1e-10)
        assert item["summed_daily_cost"] == pytest.approx(sum(env["daily_cost"]), abs=1e-10)
    assert result == original
    result["daily_returns"][1] += .01
    with pytest.raises(ValueError, match="official"):
        dx.replays(result, market)


def test_training_update_means_do_not_pool_seeds():
    curve = dict(training_updates=[dict(value_rmse_discounted_return=1,raw_advantage_variance=.2),
                                   dict(value_rmse_discounted_return=3,raw_advantage_variance=.4)])
    m = dx.update_means(curve)
    assert m["value_rmse_discounted_return"] == 2
    assert m["raw_advantage_variance"] == pytest.approx(.3)
    curve["training_updates"][0]["raw_advantage_variance"] = float("nan")
    with pytest.raises(ValueError, match="diagnostic"):
        dx.update_means(curve)
