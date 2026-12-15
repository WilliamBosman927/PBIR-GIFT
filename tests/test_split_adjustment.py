from datetime import date, timedelta
import pickle

import numpy as np
import pytest

from portfolio_env import PortfolioEnv, WINDOW
from split_adjustment import split_factors


@pytest.mark.parametrize("volume_basis", ["as_supplied", "raw_shares"])
def test_split_observation_is_causal_and_preserves_fixed_policy_pnl(tmp_path, volume_basis):
    dates = [(date(2022, 6, 1) + timedelta(days=i)).isoformat() for i in range(46)]
    first, second = 21, 24
    ledger = dict(start=dates[0], end=dates[-1], tickers=["A"], volume_basis=volume_basis,
                  events=[dict(ticker="A", date=dates[i], ratio=r, source="test")
                          for i, r in [(first, 5), (second, 2)]])
    prices = {}
    for i, day in enumerate(dates):
        units = (5 if i >= first else 1) * (2 if i >= second else 1)
        px = (100 + i) / units
        prices[day] = {"price": {"A": dict(close=px, open=px, high=px, low=px,
                                           volume=200 * units, adjusted_close=(100 + i) / 10)}}
    path = tmp_path / "quotes.pkl"
    path.write_bytes(pickle.dumps(prices))
    def make_env(data):
        return PortfolioEnv(path, {"data": dict(tickers=["A"], **data)},
                            revise_state_fn=lambda s: np.append(s, s[-6] / s[-12] - 1),
                            intrinsic_reward_fn=lambda s: s[-1])
    old, adjusted = make_env({}), make_env({"observation_splits": ledger})
    assert np.array_equal(old.reset(), adjusted.reset())
    for i in range(WINDOW + 1, len(dates)):
        _, _, _, old_info = old.step([0.7, 0.3])
        _, _, _, new_info = adjusted.step([0.7, 0.3])
        assert old_info["portfolio_return"] == new_info["portfolio_return"]
        old_window = old._get_raw_state("A", i).reshape(WINDOW, 6)
        window = adjusted._get_raw_state("A", i).reshape(WINDOW, 6)
        units = (5 if i >= first else 1) * (2 if i >= second else 1)
        expected = (100 + np.arange(i-WINDOW+1, i+1)) / units
        np.testing.assert_allclose(window[:, :4], np.tile(expected[:, None], (1, 4)))
        np.testing.assert_array_equal(window[:, 5], old_window[:, 5])
        expected_volume = 200 * units if volume_basis == "raw_shares" else old_window[:, 4]
        np.testing.assert_array_equal(window[:, 4], expected_volume)
        assert np.isclose(adjusted._mean_potential(i), expected[-1] / expected[-2] - 1)
        np.testing.assert_allclose(adjusted._compress_raw_state(window.ravel())[-5:],
                                   np.diff(expected[-6:]) / expected[-6:-1])


def test_split_ledger_checks_panel_and_time():
    ledger = dict(start="2022-01-01", end="2022-12-31", tickers=["A"],
                  volume_basis="as_supplied", events=[])
    with pytest.raises(ValueError, match="coverage"):
        split_factors(ledger, ["B"], ["2022-01-03"])
    with pytest.raises(ValueError, match="coverage"):
        split_factors(ledger, ["A"], ["2023-01-03"])
