"""No training, external model calls or real D1 results needed."""
from copy import deepcopy
from datetime import date, timedelta
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"),str(ROOT)]
import matched_panel_readout as m


def fake():
    plan = json.loads(m.PLAN.read_bytes())
    dates = [(date(2022,1,1)+timedelta(days=i)).isoformat() for i in range(25)]
    rng = np.random.default_rng(34)
    x = rng.normal(size=(3,3,2,4,len(dates))) / 100
    out = []
    for p in ("D2","D1"):
        row = dict(window="W1", scored_dates=dates.copy(), source_period=["a","b"], splits={"train_period":[0,1]},
                   model=plan["llm"]["model"], tickers=plan["panels"][p].copy(), assembly_sha256=p,
                   candidates=90, ids=[p+str(i) for i in range(120)])
        out.append(([row], {"W1":x.copy(),"W1_equal":rng.normal(size=len(dates))/100}))
    return out[0], out[1], plan


def test_same_policies_cancel_under_synchronous_sampling():
    a,b,plan = fake()
    entries, evidence, n = m.paired_inputs(a,b,["W1"],plan)
    assert len(evidence)==1 and n==25
    result = m.block_estimates(entries,10,49,26)["estimates"]
    for k in m.KEYS:
        assert result["D2_minus_D1"][k]["interval"]==[0.,0.]
        assert result["D1"][k]==result["D2"][k]
    assert result["D1"]["end_to_end"]["interval"][0] < result["D1"]["end_to_end"]["interval"][1]
    md = m.brief(dict(protocol=plan["analysis"],windows=["W1"],stage="interim",paths=144,
                      pending=plan["windows"][1:],common_dates=n,inputs=evidence,equal_return_correlation=.2,
                      effects={"10":result}))
    assert "25 个计分日" in md and "中期核查" in md and "W6" in md


@pytest.mark.parametrize("mistake",["reused_response","missing_response","asset","calendar","trained",
                                    "model","baseline","partial","overlap","wrong_window"])
def test_refuse_unmatched_or_incomplete_panels(mistake):
    a,b,plan = fake()
    row = b[0][0]
    if mistake=="reused_response":
        row["ids"][3]=a[0][0]["ids"][5]
    if mistake=="missing_response":
        row["ids"].pop()
    if mistake=="asset":
        row["tickers"][0]="XYZ"
    if mistake=="calendar":
        row["scored_dates"].reverse()
    if mistake=="trained":
        row["splits"]["train_period"][1]=2
    if mistake=="model":
        row["model"]="qwen-plus"
    if mistake=="baseline":
        b[1]["W1_equal"][1]=np.inf
    if mistake=="partial":
        b[1]["W1"]=b[1]["W1"][:2]
    if mistake=="overlap":
        plan["panels"]["D1"][0]=plan["panels"]["D2"][1]
    if mistake=="wrong_window":
        row["window"]="W2"
    with pytest.raises(ValueError):
        m.paired_inputs(a,b,["W1"],plan)


def test_no_historical_substitution_or_premature_final(tmp_path):
    obj = dict(scope="w1",runtime=deepcopy(m.PILOT_RUNTIME),
               completed={str(i):dict(bundle_sha256=m.D2_PACKAGE) for i in range(28)})
    def dump():
        (tmp_path/"assembly.json").write_text(json.dumps(obj))
    dump()
    with pytest.raises(ValueError,match="legacy"):
        m.gate(tmp_path,"D1","W1")
    with pytest.raises(ValueError,match="D2 W1"):
        m.gate(tmp_path,"D2","W1")
    for row in obj["completed"].values():
        row["bundle_sha256"]=m.D1_PACKAGE
    dump()
    assert m.gate(tmp_path,"D1","W1")
    obj["runtime"]["python"]="3.13.16"
    dump()
    with pytest.raises(ValueError,match="runtime"):
        m.gate(tmp_path,"D1","W1")
    with pytest.raises(ValueError,match="all six"):
        m.gather([tmp_path/"d2"],[tmp_path],None)
    with pytest.raises(ValueError,match="reused"):
        m.gather([tmp_path],[tmp_path],None,interim=True)


def test_frozen_calendars_if_available():
    tpl = m.DEFAULT/"private/PBIR_D1_W1W2_Parallel_T4.ipynb"
    if not tpl.exists():
        pytest.skip("Private inputs absent")
    names = json.loads(m.PLAN.read_bytes())["windows"]
    rows1,_ = m.read_panel("D1",[None]*6,names,tpl)
    rows2,_ = m.read_panel("D2",[None]*6,names)
    assert sum(len(r["scored_dates"]) for r in rows1)==629
    for x,y in zip(rows1,rows2,strict=True):
        assert not set(x.pop("tickers")).intersection(y.pop("tickers"))
        assert x==y


def test_real_first_window_when_available():
    p=ROOT/"results/d2_w1_followup_20261212/analysis_input"
    if not (p/"assembly.json").is_file():
        pytest.skip("Private receipts absent")
    rows,paths=m.read_panel("D2",[p],["W1"])
    assert len(rows[0]["ids"])==120
    assert paths["W1"].shape[:4]==(3,3,2,4)
    assert rows[0]["point"]["end_to_end"]==pytest.approx(.308542456650225)
