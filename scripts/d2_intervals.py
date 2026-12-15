"""Synchronized within-window date-block intervals for the D2 paired study."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.d2_study import PLAN, prepared

CONTRASTS=("end_to_end","pbir_minus_zero","pbir_minus_matched_direct")
SCOPES = ("launch", *(f"w{i}" for i in range(1, 7)), "full")


def scope_plan(plan, scope):
    """Narrow report coverage only. Never recompute a study fingerprint from this view."""
    if scope == "launch":
        return dict(plan, **plan["launch"])
    if scope == "full":
        return plan
    if scope not in SCOPES or scope.upper() not in plan["windows"]:
        raise ValueError(f"Unknown report scope {scope!r}")
    return dict(plan, windows=[scope.upper()])


def sr(x):
    sd=np.std(x,axis=-1)
    return np.divide(np.mean(x,axis=-1)*np.sqrt(252),sd,out=np.zeros_like(sd,dtype=float),where=sd>0)


def load(root,scope):
    plan=json.loads(PLAN.read_bytes())
    design=scope_plan(plan, scope)
    window_paths=[]
    seen=set()
    all_hashes={}
    for w in design["windows"]:
        spec=prepared(w)
        if seen & set(spec["scored_dates"]):
            raise ValueError("Cannot double-count test dates")
        seen.update(spec["scored_dates"])
        paths={}
        runtimes=set()
        for f in design["function_seeds"]:
            for seed in design["ppo_seeds"]:
                for src in plan["sources"]:
                    for arm in plan["arms"]:
                        p=root/w/"paired"/src/f"seed_{f}"/f"ppo_{seed}"/arm
                        receipt=json.loads((p/"completed.json").read_bytes())
                        for file in ("result.json","resolved_config.yaml","learning_curve.json"):
                            h=sha256((p/file).read_bytes()).hexdigest()
                            if h!=receipt["hashes"][file]:
                                raise ValueError(f"Checksum mismatch {p/file}")
                        v=json.loads((p/"result.json").read_bytes())
                        expected=(w,f,seed,src,arm,spec["model"],spec["fingerprint"],spec["scored_dates"])
                        actual=tuple(v[k] for k in ("window","function_seed","ppo_seed","source_method","arm","model","study_fingerprint","scored_dates"))
                        if expected!=actual or v["fingerprint"]!=receipt["fingerprint"]:
                            raise ValueError(f"Study identity or dates differ {p}")
                        r=np.asarray(v["daily_returns"],dtype=float)
                        if (r.shape!=(len(spec["scored_dates"]),) or not np.isfinite(r).all() or
                            not np.isclose(sr(r),v["test_metrics"]["test_sharpe"],rtol=1e-9,atol=1e-9)):
                            raise ValueError(f"Invalid Sharpe path {p}")
                        runtimes.add(tuple(v[k] for k in ("device","numpy_version","python_version","torch_version")))
                        paths[f,seed,src,arm]=r
                        all_hashes[(p/"result.json").relative_to(root).as_posix()]=receipt["hashes"]["result.json"]
        if len(runtimes)!=1:
            raise ValueError("Mixed paired evaluation runtimes in a window")
        blocks={name:[] for name in CONTRASTS}
        for f in design["function_seeds"]:
            for seed in design["ppo_seeds"]:
                blocks["end_to_end"].append([paths[f,seed,"pbir","pbir"],paths[f,seed,"pure_gift","direct"]])
                for src in plan["sources"]:
                    for key,arm in [("pbir_minus_zero","zero"),("pbir_minus_matched_direct","matched_direct")]:
                        blocks[key].append([paths[f,seed,src,"pbir"],paths[f,seed,src,arm]])
        window_paths.append({k:np.stack(a) for k,a in blocks.items()})
    return window_paths,all_hashes


def calculate(windows,length,reps,seed):
    rng=np.random.default_rng(seed)
    if not windows or length<=0 or reps<=0:
        raise ValueError("Nonempty windows and positive replicate/block sizes required")
    boot=np.zeros((reps,len(CONTRASTS)))
    points=np.zeros(len(CONTRASTS))
    for data in windows:
        n=data[CONTRASTS[0]].shape[-1]
        if length>n: raise ValueError("Block longer than window")
        for i,k in enumerate(CONTRASTS):
            scores=sr(data[k])
            points[i]+=np.mean(scores[:,0]-scores[:,1])
        for start in range(0,reps,12):
            count=min(12,reps-start)
            idx=(rng.integers(n,size=(count,(n+length-1)//length))[:,:,None]+np.arange(length))%n
            idx=idx.reshape(count,-1)[:,:n]
            for i,k in enumerate(CONTRASTS):
                # The same dates are drawn for all policies, function sources and training seeds.
                scores=sr(data[k][:,:,idx])
                boot[start:start+count,i]+=(scores[:,0]-scores[:,1]).mean(axis=0)
    return points/len(windows), np.quantile(boot/len(windows),[.025,.975],axis=0).T


def intervals(root, scope):
    cfg=json.loads(PLAN.read_bytes())["analysis"]
    data,hashes=load(root,scope)
    output=dict(scope=scope, verified_result_sha256=hashes,
        method="Equal weight across windows and paired conditions, synchronized circular date blocks within each window; conditional on fitted policies and observed periods.",
        replicates=cfg["replicates"],seed=cfg["bootstrap_seed"],primary_block=cfg["bootstrap_block"],intervals={})
    for length in [cfg["bootstrap_block"],*cfg["sensitivity"]]:
        mean,ci=calculate(data,length,cfg["replicates"],cfg["bootstrap_seed"])
        output["point"]=dict(zip(CONTRASTS,mean.tolist()))
        output["intervals"][str(length)]=dict(zip(CONTRASTS,ci.tolist()))
    return output


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root",type=Path,required=True)
    ap.add_argument("--scope",choices=SCOPES,default="launch")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    output=intervals(args.results_root, args.scope)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        if json.loads(args.output.read_bytes())!=output: raise ValueError("Existing report differs")
    else:
        with args.output.open("x",encoding="utf-8") as f: json.dump(output,f,indent=2,allow_nan=False)


if __name__=="__main__": main()
