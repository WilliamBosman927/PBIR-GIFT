"""Generate/choose one D2 source artifact on its historical source period only.

python scripts/d2_generate.py --window W1 --source pure_gift --seed 42 --root RUNS
"""
import argparse
import ast
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import tempfile
import uuid
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL = "qwen-plus-2025-12-01"
BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
SYMS = ["CSCO","NKE","UNH","XOM","CAT"]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                       separators=(",",":"))+"\n").encode()


def immutable(path, b):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != b:
            raise ValueError(f"Conflict in {path.name}; do not combine studies")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as h:
        h.write(b)
        tmp = Path(h.name)
    try:
        # os.link is unavailable on some mounted Google Drive filesystems.
        # Caller holds an OS lock and writes metadata last.
        if path.exists():
            if path.read_bytes() != b:
                raise ValueError("Conflicting concurrent write")
        else:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def put(path, context, data):
    body = dict(context=context, data=data)
    immutable(path, encoded({**body, "sha256":sha(encoded(body))}))


def get(path, context):
    obj = json.loads(path.read_bytes())
    digest = obj.pop("sha256")
    if obj["context"] != context or sha(encoded(obj)) != digest:
        raise ValueError(f"Receipt mismatch: {path.name}")
    return obj["data"]


@contextmanager
def locked(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/".lock").open("a+b") as h:
        if not h.tell():
            h.write(b"0")
            h.flush()
        h.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(h.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(h.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield  # OS releases when file closes, including process death


def secret_like(text):
    return bool(re.search(r"(?i)\b(?:sk-[a-z0-9_-]{12,}|bearer\s+[a-z0-9_.-]{12,})",text))


def broker():
    """Private transport process; never imports or executes generated functions."""
    from openai import OpenAI
    import httpx
    key = os.environ["DASHSCOPE_API_KEY"]
    client = OpenAI(api_key=key, base_url=BASE, timeout=120, max_retries=0,
                    http_client=httpx.Client(trust_env=False, timeout=120))
    for line in sys.stdin:
        try:
            req = json.loads(line)
            if req["model"] != MODEL or key in str(req) or secret_like(str(req)):
                raise ValueError("Invalid request")
            response = client.chat.completions.create(**req)
            choice = response.choices[0]
            out = dict(content=choice.message.content or "", model=response.model,
                       finish_reason=choice.finish_reason, id=response.id,
                       total_tokens=getattr(response.usage, "total_tokens", None))
            wire = json.dumps(out, ensure_ascii=True)
            if key in wire or secret_like(wire) or out["model"] != MODEL:
                raise ValueError("Unexpected or secret-bearing response")
            print(wire, flush=True)
        except Exception as exc:
            # Never persist SDK error text, headers, request body, or credentials.
            print(json.dumps({"transport_error":type(exc).__name__,
                              "status":getattr(exc,"status_code",None)}), flush=True)


class Provider:
    def __enter__(self):
        key = os.environ.pop("DASHSCOPE_API_KEY", None)
        if not key:
            self.proc = None
            return self
        self.proc = subprocess.Popen([sys.executable,str(Path(__file__).resolve()),"_broker"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding="utf-8", env={**os.environ, "DASHSCOPE_API_KEY": key,
                                                  "PYTHONIOENCODING":"utf-8"})
        return self
    def __call__(self, req):
        if self.proc is None:
            raise RuntimeError("Missing DASHSCOPE_API_KEY")
        self.proc.stdin.write(json.dumps(req,ensure_ascii=True)+"\n")
        self.proc.stdin.flush()
        out = json.loads(self.proc.stdout.readline())
        if "transport_error" in out:
            raise RuntimeError(f"Provider failure: {out['transport_error']} [{out['status']}]")
        return out
    def __exit__(self,*exc):
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait(timeout=150)


def ensure_code(src):
    """Accept the numerical NumPy subset used in the prompt, before legacy validation."""
    from code_sandbox import validate
    tree = ast.parse(src)
    funcs = {"revise_state","intrinsic_reward"}
    safe = set("abs all any arange argmax argmin array asarray astype average bool_ catch_warnings ceil "
        "clip concatenate corrcoef cos count_nonzero cumsum diff dot exp expm1 fabs finfo float32 "
        "float64 floor full gradient hstack inf int32 int64 isfinite isinf isnan log log10 log1p max "
        "maximum mean median min minimum nan nan_to_num nanmax nanmean nanmedian nanmin nanstd ones "
        "ones_like percentile pi power prod ptp quantile ravel repeat reshape round sign sin size "
        "shape sqrt square squeeze stack std sum take tanh var where zeros zeros_like flatten copy "
        "abs argpartition argsort linspace linalg norm ndim item sort append concatenate".split())
    safe.discard("catch_warnings")
    def reject():
        raise ValueError("Generated code outside numerical protocol")
    if len(src)>30000 or secret_like(src):
        reject()
    for x in tree.body:
        if isinstance(x,ast.Import):
            if [(a.name,a.asname) for a in x.names] != [("numpy","np")]:
                reject()
        elif isinstance(x,ast.FunctionDef):
            if x.name not in funcs or x.decorator_list or x.args.defaults or x.args.kw_defaults or x.returns:
                reject()
        elif not (isinstance(x,ast.Expr) and isinstance(x.value,ast.Constant) and isinstance(x.value.value,str)):
            reject()
    if sorted(x.name for x in tree.body if isinstance(x,ast.FunctionDef)) != sorted(funcs):
        reject()
    numeric_builtins = {"float","int","bool","len","range","abs","min","max","sum","round"}
    for fn in (node for node in tree.body if isinstance(node,ast.FunctionDef)):
        locals_ = {a.arg for a in ast.walk(fn) if isinstance(a,ast.arg)}
        locals_.update(n.id for n in ast.walk(fn) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store))
        globals_ = numeric_builtins | funcs | {"np"}
        if locals_ & globals_ or any(n.id not in locals_ | globals_ for n in ast.walk(fn) if isinstance(n,ast.Name)):
            reject()
    for x in ast.walk(tree):
        if isinstance(x,(ast.ImportFrom, ast.ClassDef, ast.With, ast.Try, ast.Global, ast.Nonlocal,
                         ast.Lambda, ast.Yield,ast.AsyncFunctionDef,ast.While,ast.Delete,ast.Raise)):
            reject()
        if isinstance(x,ast.Import) and (x not in tree.body or [(a.name,a.asname) for a in x.names] != [("numpy","np")]):
            reject()
        if isinstance(x,ast.FunctionDef) and x not in tree.body:
            reject()
        if isinstance(x,ast.arg) and x.annotation is not None:
            reject()
        if isinstance(x,ast.Name) and x.id.startswith("_"):
            reject()
        if isinstance(x,ast.Attribute) and (x.attr not in safe or not isinstance(x.ctx,ast.Load)):
            reject()
        if isinstance(x,ast.Call) and not (isinstance(x.func,ast.Attribute) or
              isinstance(x.func,ast.Name) and x.func.id in
              {"float","int","bool","len","range","abs","min","max","sum","round",*funcs}):
            reject()
    r = validate(src)
    if not r["ok"]:
        raise ValueError("Generated code failed original GIFT validation")
    return dict(code=src, revise_state_fn=r["revise_state"], intrinsic_reward_fn=r["intrinsic_reward"],
                feature_dim=r["feature_dim"], state_dim=r["state_dim"])


def reward_system_prompt():
    """Keep both D2 branches aligned with the exact keys accepted by rules_from."""
    from reward_rules import REWARD_RULE_REGISTRY
    schema = {}
    for name, entry in REWARD_RULE_REGISTRY.items():
        schema[name] = {
            key: {"type": type(default).__name__, "range": entry["param_ranges"][key],
                  "default": default}
            for key, default in entry["default_params"].items()
        }
    return (
        "You are a quantitative portfolio manager. Respond with one valid JSON object. "
        "Choose 2 to 4 distinct rules. For each rule, use only the exact parameter keys "
        "listed for that rule below. Each params value must be a number in the stated "
        "inclusive range. Use an integer for int. Omit a parameter to use its default. "
        "Do not include the schema metadata in your answer.\n"
        + json.dumps(schema, sort_keys=True, separators=(",", ":"))
    )


def rules_from(text):
    from prompts import _extract_json
    from reward_rules import REWARD_RULE_REGISTRY
    obj = _extract_json(text)
    seq = obj["reward_rules"]
    lam = float(obj["lambda"])
    if not math.isfinite(lam) or not 2 <= len(seq) <= 4 or len({s["rule"] for s in seq}) != len(seq):
        raise ValueError("Invalid generated reward configuration")
    out = []
    for r in seq:
        entry = REWARD_RULE_REGISTRY[r["rule"]]
        params = dict(entry["default_params"])
        given = r.get("params",{})
        if not set(given) <= set(params):
            raise ValueError("Unknown reward parameter")
        for k,v in given.items():
            lo,hi = entry["param_ranges"][k]
            v = float(v)
            if not math.isfinite(v):
                raise ValueError("Nonfinite rule parameter")
            params[k] = type(params[k])(max(lo,min(hi,v)))
        out.append({"rule":r["rule"],"params":params})
    return {"reward_rules":out,"lambda":lam,"rationale":str(obj.get("rationale",""))}


def directory(root, window, source, seed):
    if window not in {f"W{i}" for i in range(1,7)} or source not in {"pure_gift","pbir"} or seed not in {42,123,456}:
        raise ValueError("Invalid generation cell")
    return Path(root)/"generation"/window/source/f"seed_{seed}"


def identity(spec,window,source,seed):
    directory(".",window,source,seed)
    if spec["model"] != MODEL or spec["cfg"]["llm"]["base_url"] != BASE or spec["cfg"]["data"]["tickers"] != SYMS:
        raise ValueError("Unexpected provider, model or equity order")
    if spec.get("window",window) != window or spec["source_period"][1] >= spec["splits"]["train_period"][0]:
        raise ValueError("Source period overlaps replay")
    files = ["scripts/d2_generate.py","scripts/d2_study.py","gift_controller.py","portfolio_env.py",
             "metrics.py","ppo_agent.py","ic_analyzer.py","market_stats.py","prompts.py","code_sandbox.py",
             "reward_rules.py","portfolio_features.py","regime_detector.py","feature_library.py","split_adjustment.py"]
    return {"study":spec["fingerprint"],"source_period":spec["source_period"],"source":source,"window":window,
            "seed":seed,"model":MODEL,"base_url":BASE,"protocol":{n:sha((ROOT/n).read_text(encoding="utf-8").encode()) for n in files}}


def source_cfg(spec, source, folder):
    cfg = copy.deepcopy(spec["cfg"])
    start,end = spec["source_period"]
    with Path(spec["data"]).open("rb") as h:
        whole = pickle.load(h)  # prepared() verified the frozen input SHA-256
    subset = {k:whole[k] for k in sorted(whole) if start<=k<=end}
    if len(subset)<23 or any(list(x["price"]) != SYMS for x in subset.values()):
        raise ValueError("Incomplete source-period observations")
    b = pickle.dumps(subset, protocol=4)
    p = Path(folder)/"source_only.pkl"
    p.write_bytes(b)
    ledger = cfg["data"]["observation_splits"]
    if ledger["events"]:
        raise ValueError("This frozen historical D2 ledger should contain no splits")
    cfg["data"] = {"pickle_file":str(p),"tickers":list(SYMS),
                   "observation_splits":{k:v for k,v in dict(ledger,start=start,end=end).items()
                                         if k in {"start","end","events","tickers","volume_basis"}}}
    ex = cfg["experiment"]
    cfg["experiment"] = {k:ex[k] for k in ("max_iterations","sample_count")}
    cfg["experiment"].update({k:[start,end] for k in ("train_period","val_period","test_period")})
    cfg["experiment"].update(no_llm=True,run_ppo_baselines=False)
    cfg["pbir"].update(reward_mode="pbir" if source=="pbir" else "direct", enabled=source=="pbir")
    return cfg, dict(first=min(subset),last=max(subset),days=len(subset),sha256=sha(b))


def request(folder, ctx, provider, spec, seed, i, slot, prompt, system):
    req = dict(model=MODEL,messages=[{"role":"system","content":system},{"role":"user","content":prompt}],
               temperature=spec["cfg"]["llm"]["temperature"], max_tokens=1000,seed=seed+10*(i-1)+slot)
    if secret_like(str(req)):
        raise ValueError("Credential-like prompt")
    ident = sha(encoded([ctx,req]))
    path = folder/f"response_{slot}.json"
    if not path.exists():
        try:
            res = provider(req)
        except Exception as exc:
            put(folder/f"failure_{slot}_{uuid.uuid4().hex}.json",ident,{"error_type":type(exc).__name__})
            raise
        if (set(res) != {"content","model","finish_reason","id","total_tokens"} or
                res["model"]!=MODEL or secret_like(str(res)) or not isinstance(res["content"],str)):
            raise ValueError("Provider reply did not pass receipt validation")
        put(path,ident,{"request":req,"response":res})
    rec = get(path,ident)
    return rec["response"]


def brief(result):
    perf = {k:float(result[k]) for k in ("sharpe","total_return","max_drawdown")}
    if not all(math.isfinite(v) for v in perf.values()):
        raise ValueError("Nonfinite source ranking metric")
    def clean(x):
        if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
        if isinstance(x,str): return x
        return float(x)
    return dict(performance=perf, **{k:clean(result.get(k,{})) for k in
                ("ic_profile","shap_profile","regime_ic","intrinsic_reward_stats")},
                training_diagnostics=result.get("training_diagnostics",""))


def path_check(env, code):
    """Test every scored source observation before the legacy numerical fallback can hide a bad score."""
    import numpy as np
    from portfolio_env import WINDOW
    for idx in range(WINDOW,len(env.dates)):
        for raw in env._get_raw_states_dict(idx).values():
            revised = code["revise_state_fn"](raw.copy())
            if (not isinstance(revised,np.ndarray) or revised.shape!=(code["state_dim"],)
                    or not np.isfinite(revised).all() or not np.array_equal(revised[:len(raw)],raw)
                    or not np.isfinite(float(code["intrinsic_reward_fn"](revised)))):
                raise ValueError("Invalid generated features or score on source history")


def verify_selected(root,spec,window,source,seed=42):
    folder = directory(root,window,source,seed)
    path = folder/"selected"/"manifest.json"
    ctx = sha(encoded(identity(spec,window,source,seed)))
    proof = get(folder/"selection.json",ctx)
    best = max(proof["ranked"],key=lambda item:item["train_sharpe"])
    for name, expected in proof["evidence_sha256"].items():
        rel = Path(name)
        if (rel.is_absolute() or ".." in rel.parts or rel.suffix!=".json"
                or sha((folder/rel).read_bytes()) != expected):
            raise ValueError("Invalid generation evidence")
    artifacts = {"code_file":"code.py","reward_config_file":"reward_config.json"}
    m = json.loads(path.read_bytes())
    if m["schema_version"]!=1 or sha(path.read_bytes()) != proof["manifest_sha256"]:
        raise ValueError("Invalid selected source")
    for field,name in artifacts.items():
        if m[field]!=name or m[field.replace("_file","_sha256")] != sha((path.parent/name).read_bytes()):
            raise ValueError(f"Invalid selected {name}")
    if (m["source"]["study_fingerprint"]!=spec["fingerprint"] or m["source"]["generation_fingerprint"]!=ctx
            or m["source"]["method"]!=source or m["source"]["window"]!=window or m["source"]["seed"]!=seed):
        raise ValueError("Selected source mismatch")
    if any(m["source"][k]!=best[k] for k in ("round","slot","train_sharpe")):
        raise ValueError("Manifest does not identify the best source candidate")
    return path


def generate(root,spec,window,source,seed,provider):
    from gift_controller import GIFTController
    from portfolio_env import PortfolioEnv
    from market_stats import get_market_stats,compute_strategy_hint
    from prompts import build_init_prompt,build_next_iteration_prompt,build_reward_config_prompt,_extract_python_code
    from ic_analyzer import build_ic_cot_prompt
    from reward_rules import build_reward_rules
    import numpy as np
    import torch
    folder = directory(root,window,source,seed)
    ident = identity(spec,window,source,seed)
    ctx = sha(encoded(ident))
    with locked(folder), tempfile.TemporaryDirectory() as temp:
        if (folder/"selection.json").exists():
            return verify_selected(root,spec,window,source,seed)
        cfg,data = source_cfg(spec,source,temp)
        runtime = dict(python=sys.version.split()[0],torch=str(torch.__version__),numpy=np.__version__,
                       cuda=str(torch.version.cuda),device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
        put(folder/"cell.json",ctx,dict(identity=ident,clipped_input=data,runtime=runtime))
        ctrl = GIFTController(cfg,temp,seed=seed)
        pbir = source=="pbir"
        feedback = ""
        candidates = []
        env = PortfolioEnv(ctrl.data_path,cfg,train_period=ctrl.train_period,transaction_cost=ctrl.transaction_cost)
        for i in range(1,ctrl.max_iterations+1):
            stage = folder/f"round_{i:02d}"
            np.random.seed(seed+i)
            states,_ = env.get_training_states(n_samples=200)
            stats = get_market_stats(states)
            prompt = (build_init_prompt(stats,pbir_enabled=pbir) if i==1 else
                build_next_iteration_prompt(stats,ctrl._format_history(),feedback,pbir_enabled=pbir))
            system = ("You are a quantitative portfolio manager. Write Python code for revise_state and "
                      "intrinsic_reward; intrinsic_reward must return a bounded "+(
                      "state potential Phi(s), not a direct reward." if pbir else "direct intrinsic reward for the pure GIFT control."))
            valid = []
            for j in range(1,ctrl.sample_count+1):
                res = request(stage,ctx,provider,spec,seed,i,j,prompt,system)
                try:
                    if res["finish_reason"]!="stop": raise ValueError()
                    code = ensure_code(_extract_python_code(res["content"]))
                    path_check(env, code)
                    valid.append((j,code))
                except (ValueError,TypeError,SyntaxError,KeyError,ArithmeticError,IndexError) as exc:
                    put(stage/f"invalid_{j}.json",ctx,{"error_type":type(exc).__name__})
            np.random.seed(seed+100+i)
            states,_ = env.get_training_states(n_samples=100)
            prompt = build_reward_config_prompt(market_stats=get_market_stats(states),iteration=i,
                      history=ctrl.iteration_history, feature_rationale="Code-generated features",
                      strategy_hint=compute_strategy_hint(states))
            res = request(stage,ctx,provider,spec,seed,i,9,prompt,reward_system_prompt())
            try:
                if res["finish_reason"]!="stop": raise ValueError()
                rules = rules_from(res["content"])
            except (ValueError,TypeError,KeyError,AttributeError) as exc:
                put(stage/"invalid_rules.json",ctx,{"error_type":type(exc).__name__})
                continue
            live = dict(rules,reward_rules_fn=build_reward_rules(rules["reward_rules"]))
            rows=[]
            for j,code in valid:
                job = sha(encoded([ctx,i,j,data,sha(code["code"].encode()),rules]))
                path = stage/f"train_{j}.json"
                if not path.exists():
                    try:
                        result = ctrl._train_ppo(dict(code),live)
                        summary = brief(result)
                        del result
                        put(path,job,summary)
                    except Exception as exc:
                        put(stage/f"train_failure_{j}_{uuid.uuid4().hex}.json",job,{"error_type":type(exc).__name__})
                        raise
                row = dict(get(path,job),code=code["code"])
                rows.append(row)
                candidates.append((row["performance"]["sharpe"],i,j,code,rules))
            if not rows:
                continue
            win = max(range(len(rows)),key=lambda j:rows[j]["performance"]["sharpe"])
            best = rows[win]
            np.random.seed(seed+200+i)
            feedback = build_ic_cot_prompt(rows,win,market_period_summary=ctrl._get_market_summary(),
                    training_diagnostics=best["training_diagnostics"],pbir_enabled=pbir)
            record = dict(iteration=i,n_samples=len(rows),best_sample_idx=win,
                    reward_rules=[x["rule"] for x in rules["reward_rules"]],**{"lambda":rules["lambda"]},
                    **best["performance"],ic_profile={k:f"{v:.4f}" for k,v in best["ic_profile"].items()},
                    intrinsic_reward_stats=best["intrinsic_reward_stats"],pbir=ctrl._pbir_settings())
            ctrl.iteration_history.append(record)
            put(stage/"feedback.json",ctx,dict(summary=record,feedback=feedback))
        if not candidates:
            raise ValueError("No usable provider-generated trained candidate. No source was selected.")
        score,i,j,code,rules = max(candidates,key=lambda item:item[0])
        dst = folder/"selected"
        code_b = code["code"].encode()
        rules_b = encoded(rules)
        immutable(dst/"code.py",code_b)
        immutable(dst/"reward_config.json",rules_b)
        manifest = dict(schema_version=1,code_file="code.py",reward_config_file="reward_config.json",
                code_sha256=sha(code_b),reward_config_sha256=sha(rules_b),state_dim=code["state_dim"],
                feature_dim=code["feature_dim"],source=dict(dataset="historical_D2_disjoint_v1",method=source,
                window=window,seed=seed,train_period=spec["source_period"],study_fingerprint=spec["fingerprint"],
                generation_fingerprint=ctx,model=MODEL,round=i,slot=j,source_input=data,train_sharpe=score))
        immutable(dst/"manifest.json",encoded(manifest))
        evidence = {"cell.json":sha((folder/"cell.json").read_bytes())}
        evidence.update({p.relative_to(folder).as_posix():sha(p.read_bytes()) for p in
                         sorted(folder.glob("round_*/*.json")) if "failure_" not in p.name})
        put(folder/"selection.json",ctx,dict(manifest_sha256=sha(encoded(manifest)),
            evidence_sha256=evidence,
            ranked=[dict(round=r,slot=s,train_sharpe=x) for x,r,s,_,_ in candidates],
            best_round=i,best_slot=j,criterion="Maximum source-period training Sharpe. Earliest slot breaks ties."))
        return verify_selected(root,spec,window,source,seed)


def main():
    from scripts.d2_study import prepared
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--window",choices=[f"W{i}" for i in range(1,7)],required=True)
    ap.add_argument("--source",choices=["pure_gift","pbir"],required=True)
    ap.add_argument("--seed",type=int,choices=[42,123,456],default=42)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--verify-only",action="store_true")
    a=ap.parse_args()
    spec = prepared(a.window)
    if a.verify_only:
        path=verify_selected(a.root,spec,a.window,a.source,a.seed)
    else:
        with Provider() as transport:
            path=generate(a.root,spec,a.window,a.source,a.seed,transport)
    print(path)


if __name__=="__main__":
    if sys.argv[1:]==["_broker"]:
        broker()
    else:
        main()
