"""Cross-check the D2 protocol against archived D1, without executing generated code."""
from __future__ import annotations
from pathlib import Path
from zipfile import ZipFile
from hashlib import sha256
from itertools import product
import json
import yaml
import pickle
import argparse
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.d2_study import PLAN, prepared
from scripts.d2_evaluate import configuration
from scripts.d2_intervals import sr

REF = ROOT / "results/revision_20261204"
PILOT = ROOT / "output/Colab_T4_pilot_24_runs.zip"
RAW = REF/"colab_historical_archive_72/81a0b83abebef1d6/reward_mechanism/config_W1"
ADJ = REF/"colab_sensitivity_complete/sensitivity/formal/split/config_W1"
FROZEN = ROOT / "results/d2_w1_paired_20261212/analysis_input"
key_hash = lambda raw: sha256(raw).hexdigest()
read = lambda path: json.loads(path.read_bytes())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def reference():
    plan=read(PLAN)
    sel=ROOT/"results/stage_a_tuning/portfolio_5stocks/W1/seed_42/selection/selected_ppo.yaml"
    require(key_hash(sel.read_bytes()) == plan["selection_file_sha256"] and
            yaml.safe_load(sel.read_bytes())["ppo"]==plan["selected_ppo"],"Stage A selection differs")
    data=ROOT/"data/portfolio_5stocks.pkl"
    h=key_hash(data.read_bytes())
    require(h=="046ff739f07b56b97a1c2d52a7e30f46e2e665d9a8ee6db865794ced623d31f9","Unexpected D1 data")
    d1=pickle.loads(data.read_bytes())
    calendar=sorted(k for k in d1 if "2019-01-01"<=k<="2023-12-31")
    require(len(calendar)==1258 and all(set(d1[k]["price"])==set(plan["panels"]["D1"]) for k in calendar),
            "D1 basket differs")
    records=[]
    days=set()
    for w in plan["windows"]:
        spec=prepared(w)
        if w=="W1":require(calendar==sorted(pickle.loads(Path(spec["data"]).read_bytes())),"Different calendars")
        for f,source in product(plan["function_seeds"],plan["sources"]):
            sub=Path("portfolio_5stocks")/w/("seed_"+str(f))
            cfg=yaml.safe_load((ROOT/"configs/_stage_b_final"/sub/(source+".yaml")).read_bytes())
            gen=ROOT/"results/stage_b_final"/sub/"methods"/source
            old=read(gen/"run_protocol.json")
            summary=read(gen/"summary.json")
            require(old["config_sha256"]==key_hash(yaml.safe_dump(cfg,sort_keys=True).encode()) and
                    old["selection_sha256"]==plan["selection_file_sha256"] and
                    (old["window"],old["seed"],old["method"])==(w,f,source),f"Unexpected historical identity: {sub}")
            ex=cfg["experiment"]
            require(cfg["data"]["tickers"]==plan["panels"]["D1"] and ex["train_period"]==spec["source_period"]
                    and cfg["ppo"]==spec["cfg"]["ppo"],f"Data, dates or PPO differ: {sub}")
            for k in ("window","transaction_cost","default_lambda"):
                require(cfg["portfolio"][k]==plan["portfolio"][k], k)
            require(cfg["pbir"]==dict(plan["pbir"],enabled=source=="pbir"),f"PBIR definitions differ: {sub}")
            require(cfg["llm"]["temperature"]==plan["llm"]["temperature"] and
                    all(ex[k]==v for k,v in plan["generation"].items()) and
                    summary["iterations"]==ex["max_iterations"] and
                    summary["code_samples_attempted"]==ex["max_iterations"]*ex["sample_count"],
                    f"Generation budget differs: {sub}")
            # Independently reconstruct the revised adaptation/validation split, excluding the warm-up.
            t0,t1=ex["test_period"]
            d=[k for k in calendar if t0<=k<=t1]
            mid=len(d)//2
            cut=2*mid//3
            groups=(d[:cut],d[cut:mid],d[mid:])
            for segment,dates in zip(("train_period","val_period","test_period"),groups):
                require([dates[0],dates[-1]]==spec["splits"][segment],"Split differs: "+w)
            scored=groups[-1][plan["portfolio"]["window"]+1:]
            require(scored==spec["scored_dates"],"Different scoring days "+w)
            records.append(dict(window=w,function_seed=f,source=source,d1_model=cfg["llm"]["model"],
                d2_model=spec["model"],historical_config=old["config_sha256"],scored=len(scored),
                train_steps=(cut-21)*cfg["ppo"]["max_episodes"],start=scored[0],end=scored[-1]))
        require(not days.intersection(scored),"Overlapping score windows")
        days.update(scored)
    require(len(records)==36 and len(days)==629, "Unexpected matrix")
    return plan,records,h


def packets(path):
    files=("completed.json","resolved_config.yaml","learning_curve.json","result.json")
    if path.is_file():
        with ZipFile(path) as archive:
            require(len(archive.namelist())==len(set(archive.namelist())),"Duplicate ZIP entry")
            for n in archive.namelist():
                if n.endswith("/completed.json"):
                    yield {k:archive.read(n.rsplit("/",1)[0]+"/"+k) for k in files}
    else:
        for j in path.rglob("completed.json"):
            yield {k:(j.parent/k).read_bytes() for k in files}


def check_packets(inputs, spec, plan, panel, seeds, split, data_hash):
    versions=set()
    found={}
    original={}
    for p in inputs:
        for b in packets(p):
            receipt=json.loads(b["completed.json"])
            require(receipt["hashes"]=={k:key_hash(v) for k,v in b.items() if k!="completed.json"},"Invalid receipt")
            result=json.loads(b["result.json"])
            curve=json.loads(b["learning_curve.json"])
            cfg=yaml.safe_load(b["resolved_config.yaml"])
            require(result["fingerprint"]==receipt["fingerprint"],"Run ID differs")
            k=tuple(result[n] for n in ("function_seed","source_method","ppo_seed","arm"))
            require(k not in found,"Duplicate W1 policy")
            expected=configuration(spec,k[3])
            require(result["window"]=="W1" and result["periods"]==spec["splits"] and
                    result["data_sha256"]==data_hash and result.get("target_tickers",result.get("tickers"))==plan["panels"][panel],
                    "Receipt assigned to wrong market or dates")
            require(result["ppo"]==expected["ppo"] and result["transaction_cost"]==0.001 and
                    result["turnover_basis"]=="previous_target" and result["llm_calls"]==0 and
                    result["device"]=="Tesla T4","Replay conditions differ")
            for field in ("experiment","ppo","pbir","portfolio"):
                require(all(cfg[field].get(x)==v for x,v in expected[field].items()),"Resolved config: "+field)
            if panel=="D1":
                require(result["selection_sha256"]==plan["selection_file_sha256"] and
                        cfg["llm"]["model"]=="qwen-plus","Unexpected D1 pedigree")
                ledger=cfg["data"].get("observation_splits")
                expected_ledger=read(ROOT/"configs/actions/finsaber_historical_splits.json") if split else None
                require(ledger==expected_ledger,"Mixed raw and split-adjusted observations")
            else:
                require(result["model"]==spec["model"] and result["scored_dates"]==spec["scored_dates"] and
                        cfg["data"]["observation_splits"]==spec["cfg"]["data"]["observation_splits"] and
                        result["study_fingerprint"]==spec["fingerprint"],"Unexpected D2 data or model")
            require(result["total_training_steps"]==curve["total_training_steps"]==3150 and
                    len(curve["training_updates"])==50 and [x["episode"] for x in curve["points"]]==list(range(0,51,5))
                    and [x["training_steps"] for x in curve["points"]]==list(range(0,3151,315)),"Training budget differs")
            if k[-1]=="matched_direct":
                require(result["reward_calibration"]["period"]==spec["splits"]["train_period"],"Scale leakage")
            r=np.array(result["daily_returns"])
            require(r.shape==(105,) and np.isfinite(r).all() and
                    np.isclose(sr(r),result["test_metrics"]["test_sharpe"],atol=1e-9,rtol=1e-9),"Invalid daily result")
            source=(result["code_sha256"],result["reward_rules_sha256"])
            require(original.setdefault(k[:2],source)==source,"Functions or rules changed within source")
            found[k]=receipt["hashes"]["result.json"]
            versions.add((result["python_version"],result["torch_version"],result["device"]))
    require(set(found)==set(product(seeds,plan["sources"],plan["ppo_seeds"],plan["arms"])),"Incomplete W1 design")
    return dict(verified=len(found),frozen_pairs=len(original),versions=sorted(versions),result_hashes={
        "/".join(map(str,k)):v for k,v in sorted(found.items())})


def audit(d2, all_seeds):
    plan,records,old_hash=reference()
    spec=prepared("W1")
    d1raw=check_packets([PILOT,RAW],spec,plan,"D1",plan["function_seeds"],False,old_hash)
    adjusted=check_packets([ADJ],spec,plan,"D1",[42],True,old_hash)
    new=check_packets([d2/"W1/paired"],spec,plan,"D2",plan["function_seeds"] if all_seeds else [42],
                      True,plan["hashes"]["portfolio_historical_d2.pkl"])
    return dict(scope="W1 all seeds" if all_seeds else "W1 first seed",calendar_days=1258,score_days=629,
                checked_source_configs=records,D1_raw=d1raw,D1_split=adjusted,D2=new,
                end_to_end_identical=False,unmatched=["unversioned D1 provider alias","prompt and rule validation",
                "D1 raw observations in historical generation","Python patch version",
                "D1 was used for tuning; the second panel is a retrospective application"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--d2-root",type=Path,default=FROZEN)
    p.add_argument("--all-w1",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    record=audit(a.d2_root,a.all_w1)
    raw=(json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+"\n").encode()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists() and a.output.read_bytes()!=raw:raise ValueError("Existing evidence differs")
    if not a.output.exists():a.output.write_bytes(raw)
    print("Source configs",len(record["checked_source_configs"]),"unique scored dates",record["score_days"])
    for panel in ("D1_raw","D1_split","D2"):
        q=record[panel]
        print(panel,q["verified"],"W1 runs",q["frozen_pairs"],"source functions",q["versions"])
    print("End-to-end identical?",record["end_to_end_identical"])
