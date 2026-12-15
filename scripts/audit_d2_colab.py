"""Independently check saved D2 T4 receipts. Only complete result leaves enter the readout."""
import argparse
import json
import pickle
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts")]
from build_d2_colab import FUNCTION_SEEDS, WINDOWS, labels, checkpoint, sha
from build_revision_colab import prior_bundle
from d2_evaluate import accepted, audit_result, measurements
from d2_study import prepared, digest
from metrics import sharpe_ratio


def audit(folder, notebook, window="W1", fseed=42):
    runs = folder/"runs"
    spec = prepared(window)
    expected = set(labels(window, fseed))
    market = pickle.loads(Path(spec["data"]).read_bytes())
    original = prior_bundle(notebook)
    identity = sha(original)
    receipts = []
    verified_files = {}
    for file in sorted((runs/"receipts").glob("*.zip")):
        blob = file.read_bytes()
        m, contents = checkpoint(blob, identity)
        if m["label"] not in expected:
            raise ValueError(f"Unexpected batch in {folder}. Extract each window and function seed in its own folder.")
        if not file.name.endswith("_"+sha(blob)[:16]+".zip"):
            raise ValueError(f"Unrecognized archive name {file.name}")
        for name, raw in contents.items():
            full = runs/name
            if raw != full.read_bytes():
                raise ValueError(f"Archive/extraction mismatch: {name}")
            verified_files[name] = raw
        receipts.append(dict(label=m["label"],complete=m["complete"],sha256=sha(blob),files=len(contents)))
    complete = {r["label"] for r in receipts if r["complete"]}
    partial = {r["label"] for r in receipts if not r["complete"]} - complete
    output = []
    for rel in sorted(verified_files):
        if not rel.endswith("/completed.json"):
            continue
        f = runs/rel
        r = accepted(f.parent)
        label = r["arm"]
        if label != "equal_weight" and r["device"] not in ("Tesla T4","NVIDIA T4"):
            raise ValueError(f"Unexpected device: {r['device']}")
        if r["ppo_seed"] not in ((None,) if label=="equal_weight" else (11,29,47)):
            raise ValueError("Unexpected PPO seed")
        if (r["window"] != window or
                r["function_seed"] != (None if label in ("equal_weight","ppo_matched") else fseed)):
            raise ValueError("Unexpected window or function seed")
        audit_result(spec,r,json.loads((f.parent/"learning_curve.json").read_bytes()),market)
        output.append(dict(arm=label,ppo_seed=r["ppo_seed"],source=r["source_method"],function_seed=r["function_seed"],
                           training_steps=r["total_training_steps"],scored_days=len(r["scored_dates"]),
                           device=r["device"],runtime_sha256=r["runtime_sha256"],fingerprint=r["fingerprint"],
                           cal_period=(r.get("reward_calibration") or {}).get("period"),**measurements(r)))
    trad = []
    for rel in sorted(verified_files):
        if not rel.startswith(f"{window}/traditional/"):
            continue
        val = json.loads(verified_files[rel])
        r = val["record"]
        if (r["window"] != window or r["scored_dates"] != spec["scored_dates"] or r["tickers"] != spec["tickers"]
                or digest(r) != val["record_hash"]
                or not np.isclose(r["test_result"]["test_sharpe"],sharpe_ratio(r["daily_returns"]))):
            raise ValueError(f"Traditional baseline validation failed: {rel}")
        trad.append(dict(method=r["method"],seed=r["seed"],scored_days=len(r["scored_dates"]),
                         test_sharpe=r["test_result"]["test_sharpe"]))
    return dict(frozen_notebook_sha256=sha(notebook.read_bytes()),package_sha256=identity,
            window=window,function_seed=fseed,study_fingerprint=spec["fingerprint"],tickers=spec["tickers"],
            scored_period=[spec["scored_dates"][0],spec["scored_dates"][-1]],completed=sorted(complete),
            partial=sorted(partial),no_saved_output=sorted(expected-complete-partial),
            receipts=receipts,verified_units=output,traditional=trad)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder",type=Path,default=ROOT/"results"/"d2_w1_colab_20261210")
    p.add_argument("--notebook",type=Path,default=ROOT/"output"/"PBIR_Disjoint_D2_W1_T4_20261210.ipynb")
    p.add_argument("--write",action="store_true")
    p.add_argument("--window",choices=WINDOWS,default="W1")
    p.add_argument("--function-seed",type=int,choices=FUNCTION_SEEDS,default=42)
    a=p.parse_args()
    result=audit(a.folder,a.notebook,a.window,a.function_seed)
    if a.write:
        a.folder.mkdir(parents=True,exist_ok=True)
        target=a.folder/"verified_units.json"
        tmp=target.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        tmp.replace(target)
    print(json.dumps({"complete":result["completed"],"partial":result["partial"],
                      "units":result["verified_units"],"traditional":result["traditional"]},ensure_ascii=False,indent=1))
