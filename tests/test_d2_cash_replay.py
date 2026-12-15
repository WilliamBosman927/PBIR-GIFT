"""Deterministic controls must preserve cash, time ordering and pair identities."""
import numpy as np
import pytest
from scripts.d2_cash_replay import cash_control, compare, effects, replay


def test_reallocation_keeps_cash_and_removes_all_stock_preferences():
    w = np.array([[.2, .5, .3], [0, 0, 1], [.8, .2, 0]])
    target = cash_control(w)
    np.testing.assert_allclose(target, [[.35,.35,.3], [0,0,1], [.5,.5,0]])
    np.testing.assert_allclose(target[:, -1], w[:, -1], rtol=0, atol=0)
    np.testing.assert_allclose(cash_control(target), target)
    for bad in [[], [[1]], [[1., 1., 0]], [[-.1, .1, 1]], [[np.nan,0.,0.]]]:
        with pytest.raises(ValueError):
            cash_control(bad)


def test_target_cash_cannot_protect_current_day_return():
    r = dict(initial_weights=[1/3]*3, daily_weights=[[0,0,1],[1,0,0],[0,1,0]], arm="pbir")
    ret = np.array([[-.3,0,0], [.3,.2,0], [.3,-.1,0]])
    net, _ = replay(r, True, ret, "previous_target", 0)
    np.testing.assert_allclose(net, [-.1, 0, .1])
    charged, _ = replay(r, True, ret, "previous_target", 10)
    np.testing.assert_allclose(charged, [-.1-.001*2/3, -.001, .1])


def test_shared_equal_weight_baseline_and_exact_contrast():
    scores = np.array([[3, 4, 1, 5, 2.]])
    np.testing.assert_allclose(effects(scores), [[2, -1, -1, -4, 3, 1, -1]])
    hist = np.cos(np.arange(25)) * .01
    x = np.broadcast_to(hist,(9,5,len(hist))).copy()
    a = compare(x,5,35,42)
    assert all(row["ci"] == [0,0] and row["mean"] == 0 for row in a.values())
    x[2,4,22] = 1
    with pytest.raises(ValueError, match="equal-weight"):
        compare(x,5,35,42)
