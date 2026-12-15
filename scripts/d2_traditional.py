"""Run the frozen Stage H technical and tree baselines on D2 scored sessions."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import yaml
from scripts.d2_study import prepared, digest
from traditional_baselines import run_traditional_baseline, METHODS
from metrics import sharpe_ratio


def run(window, root, methods=METHODS, xgb_seeds=(42,123,456)):
    info = prepared(window)
    spec = ROOT / "config_traditional_baselines.yaml"
    params = yaml.safe_load(spec.read_bytes())["methods"]
    identities = {p:sha256((ROOT/p).read_bytes()).hexdigest() for p in (
        "traditional_baselines.py","config_traditional_baselines.yaml","portfolio_env.py","metrics.py","scripts/d2_traditional.py")}
    for method in methods:
        for seed in (xgb_seeds if method=="xgboost" else (None,)):
            folder = root / window / "traditional" / method
            folder.mkdir(parents=True,exist_ok=True)
            dest = folder / ("deterministic.json" if seed is None else f"seed_{seed}.json")
            stamp = digest([info["fingerprint"],identities,method,seed,np.__version__,
                version("pandas"),version("xgboost") if seed is not None else None])
            if dest.exists():
                old=json.loads(dest.read_bytes())
                if old["fingerprint"]!=stamp or digest(old["record"])!=old["record_hash"]:
                    raise ValueError(f"Conflicting checkpoint {dest}")
                continue
            cfg=info["cfg"]
            # Prior studies' tree baseline can learn from the full pre-adaptation
            # history. All labels in this fit must end by the last adaptation day.
            cfg["experiment"]["train_period"]=info["source_period"]
            rec=run_traditional_baseline(cfg,method,params[method],tuple(info["splits"]["test_period"]),
                    tuple(info["splits"]["train_period"]),seed)
            ret=rec["daily_returns"]
            if len(ret)!=len(info["scored_dates"]) or not np.isfinite(ret).all() or not np.isclose(
                    sharpe_ratio(ret),rec["test_result"]["test_sharpe"]):
                raise ValueError(f"Inconsistent scored returns {window} {method}")
            rec.update(window=window,tickers=info["tickers"],scored_dates=info["scored_dates"],seed=seed,method=method)
            payload=dict(fingerprint=stamp,record=rec,record_hash=digest(rec))
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload,allow_nan=False),encoding="utf-8")
            tmp.replace(dest)
            print(window,method,seed,len(ret),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window",default="W1")
    ap.add_argument("--results-root",type=Path,required=True)
    ap.add_argument("--methods",nargs="+",choices=METHODS,default=METHODS)
    ap.add_argument("--xgb-seeds",nargs="+",type=int,default=[42,123,456])
    args=ap.parse_args()
    run(args.window,args.results_root,args.methods,args.xgb_seeds)
