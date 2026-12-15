"""CPU-only checks. No calls to a language model and no research checkpoints written."""
import copy
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import d2_evaluate as d2
from scripts.d2_study import prepared


@pytest.fixture(scope="module")
def w1():
    if not (Path(__file__).resolve().parents[1]/"data/revision/historical_disjoint_v1").exists():
        pytest.skip("Requires the private D2 input directory")
    return prepared("W1")


def test_real_equal_weight_dates_and_receipt(w1, tmp_path, monkeypatch):
    from run_stage_d_ppo_baselines import _equal_weight_result
    dest, cfg, row = d2.unit(w1,tmp_path,"equal_weight",11)
    d2.run_unit(w1,dest,cfg,row)
    result = d2.accepted(dest,row["fingerprint"])
    curve = json.loads((dest/"learning_curve.json").read_bytes())
    d2.audit_result(w1,result,curve,pickle.loads(Path(w1["data"]).read_bytes()))
    historical = _equal_weight_result(cfg, tuple(w1["splits"]["test_period"]))
    np.testing.assert_allclose(result["daily_returns"], historical["daily_returns"],atol=1e-14)
    assert len(result["daily_weights"]) == len(result["scored_dates"]) == 105
    assert result["scored_dates"] == w1["scored_dates"]
    assert result["daily_cost"][0] == pytest.approx(0.001 / 6)
    assert max(abs(x) for x in result["daily_cost"][1:]) == 0
    assert result["ppo_seed"] is None
    monkeypatch.setattr(d2,"train",lambda *args:pytest.fail("completed equal weight was executed twice"))
    d2.run_unit(w1,dest,cfg,row)
    (dest/"result.json").write_text("{}",encoding="utf-8")
    with pytest.raises(ValueError,match="Hash mismatch"):
        d2.run_unit(w1,dest,cfg,row)


def test_four_arm_requires_new_source_and_only_reward_mode_changes(w1,tmp_path):
    manifest = tmp_path/"manifest.json"
    manifest.write_text('{"code_sha256":"x","reward_config_sha256":"y"}')
    units = [d2.unit(w1,tmp_path,arm,11,"pure_gift",42,manifest) for arm in
             ("zero","direct","matched_direct","pbir")]
    cfgs = [copy.deepcopy(x[1]) for x in units]
    for cfg in cfgs:
        cfg.pop("pbir")
        assert cfg["experiment"]["disable_intrinsic_reward"] is False
        assert cfg["experiment"]["disable_reward_rules"] is False
    assert all(c == cfgs[0] for c in cfgs)
    assert len({r["fingerprint"] for _,_,r in units}) == 4
    assert len({r["artifact_sha256"] for _,_,r in units}) == 1
    with pytest.raises(ValueError):
        d2.unit(w1,tmp_path,"pbir",11)
    baseline = d2.unit(w1,tmp_path,"ppo_matched",11)
    assert baseline[1]["experiment"]["disable_intrinsic_reward"]
    assert baseline[1]["experiment"]["disable_reward_rules"]
    assert baseline[1]["ppo"] == units[0][1]["ppo"]
    assert baseline[1]["experiment"]["train_period"] == w1["splits"]["train_period"]


def test_corrupted_daily_weights_and_dates(w1,tmp_path):
    _,cfg,row=d2.unit(w1,tmp_path,"equal_weight",29)
    r,c=d2.train(w1,cfg,row,tmp_path)
    market=pickle.loads(Path(w1["data"]).read_bytes())
    broken=copy.deepcopy(r)
    broken["daily_weights"][0] = list(reversed(broken["daily_weights"][0]))
    with pytest.raises(ValueError,match="equal weight"):
        d2.audit_result(w1,broken,c,market)
    broken=copy.deepcopy(r)
    broken["daily_returns"][0] += .002
    with pytest.raises(ValueError,match="net returns"):
        d2.audit_result(w1,broken,c,market)
    broken=copy.deepcopy(r)
    broken["scored_dates"].reverse()
    with pytest.raises(ValueError,match="Cross-window"):
        d2.compare(r,broken,"test","both",42,11)


def test_preflight_and_incomplete_report(w1,tmp_path):
    assert d2.main(["check-baseline","--results-root",str(tmp_path)]) == 0
    assert not list(tmp_path.iterdir())
    with pytest.raises(FileNotFoundError,match="complete launch"):
        d2.main(["report","--results-root",str(tmp_path)])
    with pytest.raises(SystemExit):
        d2.main(["four-arm","--results-root",str(tmp_path)])
    assert not list(tmp_path.iterdir())


def test_report_uses_explicit_verified_baseline_directory(w1, tmp_path):
    old = tmp_path / "old"
    current = tmp_path / "current"
    args = ["--results-root", str(current), "--baseline-root", str(old)]
    with pytest.raises(FileNotFoundError) as missing:
        d2.main(["report", *args])
    assert str(old / "W1/baselines/equal_weight") in str(missing.value)
    dest, cfg, row = d2.unit(w1, old, "equal_weight", 11)
    d2.run_unit(w1, dest, cfg, row)
    receipts = {f.name:f.read_bytes() for f in dest.iterdir()}
    with pytest.raises(FileNotFoundError) as missing:
        d2.main(["report", *args])
    assert str(old / "W1/baselines/ppo_11/ppo_matched") in str(missing.value)
    assert receipts == {f.name:f.read_bytes() for f in dest.iterdir()}
    with pytest.raises(SystemExit):
        d2.main(["check-baseline", *args])
    assert not current.exists()


def test_reject_different_numpy_versions_across_fitted_policies(w1, tmp_path):
    _, _, a = d2.unit(w1, tmp_path, "ppo_matched", 11)
    a["scored_dates"] = w1["scored_dates"]
    with pytest.raises(ValueError, match="numpy_version"):
        d2.compare(a, dict(a, numpy_version="different"), "test", "both", 42, 11)


def test_real_test_trajectory_matches_original_controller(w1,tmp_path):
    from gift_controller import GIFTController
    class Policy:
        def select_action(self,state,deterministic=False):
            assert deterministic
            # Typical Dirichlet actor precision and changing long-only weights.
            values=np.float32(1+np.abs(state[:6]))
            return values/values.sum(), None
    _,cfg,row=d2.unit(w1,tmp_path,"ppo_matched",11)
    ctrl = GIFTController(cfg,str(tmp_path),seed=11)
    a=ctrl._evaluate(Policy(),{}, {},tuple(w1["splits"]["test_period"]),"Test")
    r=d2.score_test(w1,cfg,{}, {},Policy())
    np.testing.assert_allclose(r["daily_returns"],a["test_returns"],atol=1e-14)
    for k,v in r["test_metrics"].items():
        if k != "test_avg_weights":
            assert v == pytest.approx(a[k])
    adapted=dict(row, **r,llm_calls=0,total_training_steps=0)
    # The independent accounting replay must pass before the intentionally absent budget.
    with pytest.raises(KeyError, match="points"):
        d2.audit_result(w1,adapted,{},pickle.loads(Path(w1["data"]).read_bytes()))


def test_cpu_training_curve_smoke_never_writes_formal_receipt(w1,tmp_path,monkeypatch):
    import torch
    monkeypatch.setenv("GIFT_TORCH_DEVICE","cpu")
    test_spec=copy.deepcopy(w1)
    test_spec.update(study="unit-test only", fingerprint="unit-test only")
    test_spec["cfg"]["ppo"].update(max_episodes=5,hidden_dim=8,epochs_per_update=1)
    threads=torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        _,cfg,row=d2.unit(test_spec,tmp_path,"ppo_matched",11)
        result,curve=d2.train(test_spec,cfg,row,tmp_path)
    finally:
        torch.set_num_threads(threads)
    assert len(curve["points"]) == 2
    assert len(curve["training_updates"]) == 5
    assert result["device"] == "cpu" and result["llm_calls"] == 0
    d2.audit_result(test_spec,result,curve,pickle.loads(Path(w1["data"]).read_bytes()))
    assert not list(tmp_path.rglob("completed.json"))


def test_t4_actual_april23_turnover_roundoff():
    # Two consecutive JSON-exported T4 actions for seed 11, 2021-04-22/23.
    # Original baseline_11 ZIP sha256 starts ebd4d093cfac64d1.
    w=np.array([[0.14950193464756012,0.025679871439933777,0.15403048694133759,
                 0.3675011396408081,0.02748042158782482,0.27580612897872925],
                [0.5398117303848267,0.12265833467245102,0.03291482478380203,
                 0.06723739206790924,0.1409527212381363,0.09642505645751953]])
    received=0.6007605791091919
    assert np.abs(w[1]-w[0]).sum()*0.5 == 0.6007605204358697
    assert d2.replay_turnover(w,np.full(6,1/6),True)[1] == received
    assert abs(d2.replay_turnover(w,np.full(6,1/6),False)[1]-received) > 5e-8
