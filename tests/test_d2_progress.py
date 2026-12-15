"""Check date pairing across policies, windows and stock panels without model calls."""
import numpy as np
import pytest

from scripts.d2_progress import (CONTRASTS, KEYS, block_estimates, check_sequence,
                                 effect_means, sr, validate_calendar)
from scripts.d2_intervals import calculate


def sample(win=1, n=25):
    rng = np.random.default_rng(43+win)
    return [f"{win:02d}-{t+1:02d}" for t in range(n)], rng.normal(.0001,.01,(3,3,2,4,n))


def convert(x):
    fields = {k:[] for k in CONTRASTS}
    for f in range(3):
        for p in range(3):
            fields["end_to_end"].append([x[f,p,1,3],x[f,p,0,1]])
            for src in (0,1):
                for k,a in zip(CONTRASTS[1:], (0,2)):
                    fields[k].append([x[f,p,src,3],x[f,p,src,a]])
    return {k:np.stack(v) for k,v in fields.items()}


def test_interim_requires_prefix_and_full_requires_six():
    plan = {"windows":[f"W{i}" for i in range(1,7)]}
    check_sequence(["W1","W2"],plan,False)
    check_sequence(plan["windows"],plan,True)
    for wrong in ([],["W2"],["W1","W3"],["W1","W1"],plan["windows"]+["W7"]):
        with pytest.raises(ValueError):
            check_sequence(wrong,plan,False)
    with pytest.raises(ValueError):
        check_sequence(["W1","W2"],plan,True)


def test_shared_dates_have_single_effective_count_and_no_artificial_spread():
    a,b = sample(), sample(2,23)
    report = block_estimates([[a,a],[b,b]],5,65,810)
    assert report["common_dates"]==48
    for k in KEYS:
        d = report["estimates"]["D2_minus_D1"][k]
        assert d["mean"]==0 and d["interval"]==[0,0]
        assert report["estimates"]["D2"][k] == report["estimates"]["D1"][k]
    assert report["estimates"]["D2"]["end_to_end"]["interval"] != [0,0]


def test_distinct_windows_match_original_algorithm_and_equal_weights():
    a,b = sample(1,24),sample(2,12)
    x = block_estimates([[a],[b]],4,47,121)["estimates"]["D2"]
    avg = .5*(effect_means(sr(a[1]))+effect_means(sr(b[1])))
    expected, ci = calculate([convert(a[1]),convert(b[1])],4,47,121)
    for j,k in enumerate(CONTRASTS):
        np.testing.assert_allclose(x[k]["interval"],ci[j],atol=1e-11)
        assert x[k]["mean"] == pytest.approx(expected[j])
    for i,k in enumerate(KEYS):
        assert x[k]["mean"] == pytest.approx(avg[i])
        assert x[k]["omit_one_window"] == x[k]["by_window"][::-1]


def test_mismatched_dates_cannot_be_pooled_even_if_same_length():
    a, b = sample(), sample(2)
    assert validate_calendar([[a,a]]) == 25
    for entries in ([[a,b]], [[a],[a]], [[b],[a]], [[a,a],[b]],
                    [[(a[0][::-1],a[1])]], [[(a[0],a[1][...,1:])]], []):
        with pytest.raises(ValueError):
            validate_calendar(entries)


def test_two_panel_order_matches_d2_minus_d1_sign():
    days, a = sample()
    b = a.copy()
    b[:,:,1,3] -= .0015
    x = block_estimates([[(days,a),(days,b)]],4,51,104)["estimates"]
    assert x["D2_minus_D1"]["end_to_end"]["interval"][0] > 0
    assert x["D2_minus_D1"]["matched_minus_direct"]["interval"] == [0,0]
