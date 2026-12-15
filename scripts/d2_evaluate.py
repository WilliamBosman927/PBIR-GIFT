"""Run new-D2 frozen-function PPO and independent baselines, without any model calls."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import inspect
import itertools
import json
import os
import pickle
import platform
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.d2_study import PLAN, digest, prepared

FILES = ("result.json", "learning_curve.json", "resolved_config.yaml")
ENGINE = ("gift_controller.py", "portfolio_env.py", "ppo_agent.py", "feature_library.py",
          "portfolio_features.py", "regime_detector.py", "metrics.py", "code_sandbox.py",
          "ic_analyzer.py", "learning_curve.py", "split_adjustment.py", "reward_rules.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def runtime(arm):
    import torch
    forced = os.environ.get("GIFT_TORCH_DEVICE", "").lower().strip()
    cuda = arm != "equal_weight" and forced != "cpu" and torch.cuda.is_available()
    if arm != "equal_weight" and forced == "cuda" and not cuda:
        raise RuntimeError("GIFT_TORCH_DEVICE=cuda but CUDA is unavailable")
    return dict(device=torch.cuda.get_device_name() if cuda else "cpu", torch_version=str(torch.__version__),
                python_version=platform.python_version(), numpy_version=np.__version__)


def configuration(spec, arm):
    cfg = copy.deepcopy(spec["cfg"])
    baseline = arm in ("equal_weight", "ppo_matched")
    cfg["experiment"].update(spec["splits"], no_llm=True, max_iterations=1, sample_count=1,
        run_ppo_baselines=False, disable_reward_rules=baseline, disable_intrinsic_reward=baseline,
        learning_curve=dict(validation_period=spec["splits"]["val_period"],
                            test_period=spec["splits"]["test_period"], every_episodes=5))
    cfg["pbir"].update(enabled=arm == "pbir", reward_mode="zero" if baseline else arm)
    return cfg


def unit(spec, root, arm, seed, source=None, fseed=None, manifest=None):
    baseline = arm in ("equal_weight", "ppo_matched")
    if baseline != (manifest is None) or (not baseline and not source):
        raise ValueError("A frozen source is required only for the four generated-function arms")
    if arm == "equal_weight":
        seed = None
    cfg = configuration(spec, arm)
    repro = copy.deepcopy(cfg)
    repro["data"]["pickle_file"] = Path(spec["data"]).name
    row = dict(study=spec["study"], window=spec["window"], study_fingerprint=spec["fingerprint"],
               tickers=spec["tickers"], source_method=source, function_seed=fseed, ppo_seed=seed,
               arm=arm, periods=spec["splits"], source_period=spec["source_period"], model=spec["model"],
               artifact_sha256=None if baseline else sha(manifest), data_sha256=sha(spec["data"]),
               ppo=cfg["ppo"], transaction_cost=cfg["portfolio"]["transaction_cost"],
               turnover_basis=cfg["portfolio"]["turnover_basis"], **runtime(arm))
    if not baseline:
        artifact = json.loads(Path(manifest).read_bytes())
        row.update(code_sha256=artifact["code_sha256"], reward_rules_sha256=artifact["reward_config_sha256"])
        cfg["experiment"].update(fixed_artifact_path=str(Path(manifest).resolve()),
                                 fixed_artifact_sha256=row["artifact_sha256"])
    row["runtime_sha256"] = digest({name: sha(ROOT / name) for name in ENGINE})
    row["evaluator_sha256"] = digest([inspect.getsource(f) for f in (configuration, score_test, train)])
    row["fingerprint"] = digest({"unit":row, "config":repro})
    base = Path(root) / spec["window"]
    if not baseline:
        dest = base / "paired" / source / f"seed_{fseed}" / f"ppo_{seed}" / arm
    elif seed is None:
        dest = base / "baselines" / arm
    else:
        dest = base / "baselines" / f"ppo_{seed}" / arm
    return dest, cfg, row


def score_test(spec, cfg, code, rules, agent=None, direct_scale=None):
    """Match GIFT's final deterministic policy and PortfolioEnv accounting, retaining each step."""
    from metrics import calmar_ratio, max_drawdown, sharpe_ratio, sortino_ratio
    from portfolio_env import PortfolioEnv
    from regime_detector import detect_market_regime
    envcfg = copy.deepcopy(cfg)
    envcfg["portfolio"]["default_lambda"] = rules.get("lambda", cfg["portfolio"]["default_lambda"])
    env = PortfolioEnv(spec["data"], envcfg, revise_state_fn=code.get("revise_state_fn"),
        reward_rules_fn=rules.get("reward_rules_fn"), intrinsic_reward_fn=code.get("intrinsic_reward_fn"),
        detect_regime_fn=detect_market_regime, direct_scale=direct_scale,
        train_period=tuple(spec["splits"]["test_period"]), transaction_cost=cfg["portfolio"]["transaction_cost"])
    state, done = env.reset(), False
    n = len(spec["tickers"])
    equal = np.r_[np.full(n, 1 / n), 0.]
    returns, dates, weights, turnover, costs = [], [], [], [], []
    initial = env.weights.tolist()
    while not done:
        action = equal if agent is None else agent.select_action(state, deterministic=True)[0]
        state, _, done, info = env.step(action)
        dates.append(env.dates[env.current_step])
        returns.append(float(info["portfolio_return"]))
        weights.append(info["weights"].tolist())
        turnover.append(float(info["turnover"]))
        costs.append(float(info["transaction_cost"]))
    if dates != spec["scored_dates"]:
        raise ValueError("Scored dates differ from the frozen evaluation calendar")
    av = dict(zip([*spec["tickers"], "CASH"], map(float, np.mean(weights, axis=0))))
    metrics = dict(test_sharpe=sharpe_ratio(returns), test_sortino=sortino_ratio(returns),
            test_max_drawdown=max_drawdown(returns), test_calmar=calmar_ratio(returns),
            test_total_return=float(100*(env.portfolio_value-1)), test_avg_weights=av)
    return dict(scored_dates=dates, daily_returns=returns, initial_weights=initial,
                daily_weights=weights, daily_turnover=turnover, daily_cost=costs, test_metrics=metrics)


def train(spec, cfg, row, stage):
    if row["arm"] == "equal_weight":
        result = score_test(spec, cfg, {}, {})
        curve = dict(status="not_applicable", total_training_steps=0, normalized_validation_sharpe_auc=None)
        calibration = None
    else:
        from gift_controller import GIFTController
        controller = GIFTController(cfg, str(stage), seed=row["ppo_seed"])
        artifact = controller.fixed_artifact
        if row["artifact_sha256"] != (artifact and artifact["manifest_sha256"]):
            raise ValueError("Incorrect training source")
        code, rules = (artifact["code_sample"], artifact["reward_config"]) if artifact else ({}, {})
        trained = controller._train_ppo(code, rules, override_period=tuple(spec["splits"]["train_period"]))
        curve, calibration = trained["learning_curve"], trained.get("reward_calibration")
        if controller.llm_call_attempts or len(curve["training_updates"]) != cfg["ppo"]["max_episodes"]:
            raise ValueError("Unexpected generation call or PPO budget")
        if row["arm"] == "matched_direct" and (not calibration or calibration["period"] != spec["splits"]["train_period"]):
            raise ValueError("Matched-direct coefficient was not fitted only on training dates")
        result = score_test(spec, cfg, code, rules, trained["agent"], trained["env"].direct_scale)
    result.update(row, reward_calibration=calibration, llm_calls=0,
                  normalized_validation_sharpe_auc=curve["normalized_validation_sharpe_auc"],
                  total_training_steps=curve["total_training_steps"])
    return result, curve


def accepted(dest, fingerprint=None):
    if not dest.exists():
        return None
    receipt = json.loads((dest / "completed.json").read_bytes())
    if set(receipt.get("hashes", {})) != set(FILES) or any(
            sha(dest / name) != receipt["hashes"][name] for name in FILES):
        raise ValueError(f"Hash mismatch: {dest}")
    result = json.loads((dest / "result.json").read_bytes())
    if result["fingerprint"] != receipt["fingerprint"] or (fingerprint and fingerprint != result["fingerprint"]):
        raise ValueError(f"Run fingerprint mismatch: {dest}")
    return result


def run_unit(spec, dest, cfg, row, check=False):
    complete = accepted(dest, row["fingerprint"])
    if complete is not None or check:
        print("verified" if complete is not None else "planned", dest, flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".d2-attempt-", dir=dest.parent) as work:
        stage = Path(work) / "unit"
        stage.mkdir()
        result, curve = train(spec, cfg, row, stage)
        save_json(stage/"result.json", result)
        save_json(stage/"learning_curve.json", curve)
        (stage/"resolved_config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        save_json(stage/"completed.json", dict(fingerprint=row["fingerprint"], hashes={p:sha(stage/p) for p in FILES}))
        try:
            stage.rename(dest)
        except OSError:
            if accepted(dest, row["fingerprint"]) is None:
                raise
    print("completed", dest, flush=True)


def selected(root, spec, source, fseed):
    from scripts.d2_generate import verify_selected
    return verify_selected(root, spec, spec["window"], source, fseed)


def replay_turnover(weights, initial, trained_policy):
    # The environment starts from float64 equal weights. Later PPO trades subtract
    # consecutive float32 actor outputs and sum in float32 before conversion to float.
    # JSON round-trips the values but loses the arrays' arithmetic dtype.
    weights = np.asarray(weights, dtype=float)
    turns = np.abs(weights-np.vstack([initial,weights[:-1]])).sum(axis=1)*0.5
    if trained_policy:
        turns[1:] = np.abs(np.diff(weights.astype(np.float32),axis=0)).sum(axis=1).astype(float)*0.5
    return turns


def audit_result(spec, result, curve, market):
    """Rebuild every charged fee and net return from positions and adjusted closing prices."""
    from metrics import calmar_ratio, max_drawdown, sharpe_ratio, sortino_ratio
    d = result["scored_dates"]
    if (d != spec["scored_dates"] or result["tickers"] != spec["tickers"]
            or result["periods"] != spec["splits"] or result["study_fingerprint"] != spec["fingerprint"]):
        raise ValueError("Wrong study, panel, or dates")
    def close(actual, expected, label):
        a, b = np.asarray(actual), np.asarray(expected)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.allclose(a, b, rtol=1e-8, atol=2e-8):
            raise ValueError(f"Failed numerical replay of {label}")
    tickers = result["tickers"]
    weights = np.asarray(result["daily_weights"], dtype=float)
    if (weights.shape != (len(d), len(tickers)+1) or (weights < 0).any()
            or not np.isfinite(weights).all() or np.max(abs(weights.sum(axis=1)-1)) > 2e-7):
        raise ValueError("Invalid daily portfolio weights")
    close(result["initial_weights"], np.ones(len(tickers)+1)/(len(tickers)+1), "initial weights")
    if result["arm"] == "equal_weight":
        close(weights, np.tile(np.r_[np.ones(len(tickers))/len(tickers), 0.], (len(d),1)), "equal weight")
    prev = np.vstack([result["initial_weights"], weights[:-1]])
    dates = sorted(market)
    prices = lambda day: [market[day]["price"][t]["adjusted_close"] for t in tickers]
    day_before = dates[dates.index(d[0])-1]
    levels = np.asarray([prices(day) for day in [day_before, *d]])
    stock_returns = np.diff(levels, axis=0)/levels[:-1]
    gross = np.sum(prev[:,:-1] * stock_returns, axis=1)
    if result["turnover_basis"] != "previous_target":
        raise ValueError("Unexpected turnover convention for frozen D2")
    turn = replay_turnover(weights,result["initial_weights"],result["arm"] != "equal_weight")
    cost = turn*spec["cfg"]["portfolio"]["transaction_cost"]
    close(result["daily_turnover"], turn, "daily turnover")
    close(result["daily_cost"], cost, "daily costs")
    returns = np.asarray(result["daily_returns"])
    close(returns, gross-cost, "net returns")
    metrics = result["test_metrics"]
    for name, value in (("sharpe", sharpe_ratio(returns)), ("sortino", sortino_ratio(returns)),
                        ("max_drawdown", max_drawdown(returns)), ("calmar", calmar_ratio(returns)),
                        ("total_return", 100*(np.prod(1+returns)-1))):
        close(metrics["test_"+name], value, name)
    close([metrics["test_avg_weights"][k] for k in [*tickers, "CASH"]], weights.mean(axis=0), "average weights")
    if result["llm_calls"] or result["transaction_cost"] != spec["cfg"]["portfolio"]["transaction_cost"]:
        raise ValueError("Replay used generation or different fees")
    if result["arm"] == "equal_weight":
        if curve["total_training_steps"] != 0 or result["normalized_validation_sharpe_auc"] is not None:
            raise ValueError("Equal weight must have no policy learning curve")
        return
    cfg, splits = spec["cfg"], spec["splits"]
    period_days = lambda k: sum(splits[k][0] <= d <= splits[k][1] for d in dates)
    rollout = period_days("train_period") - cfg["portfolio"]["window"] - 1
    val_steps = period_days("val_period") - cfg["portfolio"]["window"] - 1
    budget = cfg["ppo"]["max_episodes"]
    pts, updates = curve["points"], curve["training_updates"]
    if (result["ppo"] != cfg["ppo"] or curve["training_period"] != splits["train_period"]
            or curve["validation_period"] != splits["val_period"] or curve["test_period"] != splits["test_period"]
            or curve["every_episodes"] != 5 or len(updates) != budget
            or result["total_training_steps"] != budget*rollout or curve["total_training_steps"] != budget*rollout
            or [p["episode"] for p in pts] != list(range(0,budget+1,5))
            or any(p["training_steps"] != p["episode"]*rollout or p["validation_scored_steps"] != val_steps for p in pts)
            or any(u["rollout_steps"] != rollout or u["episode"] != i or u["training_steps"] != i*rollout
                   for i,u in enumerate(updates,1))):
        raise ValueError("Incomplete or different PPO/validation budget")
    area = sum((b["training_steps"]-a["training_steps"])*(a["validation_sharpe"]+b["validation_sharpe"])/2
               for a,b in zip(pts,pts[1:])) / (budget*rollout)
    close(result["normalized_validation_sharpe_auc"], area, "validation curve area")
    close(curve["normalized_validation_sharpe_auc"], area, "validation curve area receipt")
    if result["arm"] == "matched_direct":
        calibration = result["reward_calibration"]
        if calibration["period"] != splits["train_period"] or calibration["n_transitions"] != rollout:
            raise ValueError("Wrong fitted scale period")
        close(calibration["direct_std"]*calibration["direct_scale"], calibration["pbir_std"], "scale matching")


def measurements(result):
    return dict(sharpe=result["test_metrics"]["test_sharpe"], sortino=result["test_metrics"]["test_sortino"],
                total_return_pct=result["test_metrics"]["test_total_return"],
                max_drawdown_pct=result["test_metrics"]["test_max_drawdown"],
                calmar=result["test_metrics"]["test_calmar"],
                mean_daily_turnover=float(np.mean(result["daily_turnover"])),
                summed_daily_cost=float(sum(result["daily_cost"])),
                validation_sharpe_auc=result["normalized_validation_sharpe_auc"])


def compare(a, b, label, source, fseed, seed):
    if (a["window"] != b["window"] or a["scored_dates"] != b["scored_dates"]
            or a["study_fingerprint"] != b["study_fingerprint"]):
        raise ValueError("Cross-window or cross-panel pairing")
    if any(r["arm"] != "equal_weight" and r["ppo_seed"] != seed for r in (a,b)):
        raise ValueError("Mismatched PPO seed")
    if any(r["source_method"] and r["function_seed"] != fseed for r in (a,b)):
        raise ValueError("Mismatched source-generation seed")
    if (a["source_method"] and a["source_method"] == b["source_method"]
            and a["artifact_sha256"] != b["artifact_sha256"]):
        raise ValueError("Within-source contrast changed frozen functions")
    for k in ("device","torch_version","python_version","numpy_version","runtime_sha256","evaluator_sha256"):
        if "equal_weight" not in (a["arm"], b["arm"]) and a[k] != b[k]:
            raise ValueError(f"Inconsistent execution environment: {k}")
    l, r = measurements(a), measurements(b)
    return dict(window=a["window"],contrast=label,source=source,function_seed=fseed,ppo_seed=seed,
                left_fingerprint=a["fingerprint"],right_fingerprint=b["fingerprint"],
                **{k:None if l[k] is None or r[k] is None else l[k]-r[k] for k in l})


def write_csv(path, rows):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent,
                                     delete=False, suffix=".tmp") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, path)


def report(root, plan, scope="launch", baseline_root=None):
    design = plan["launch"] if scope == "launch" else plan
    pairs, rows = [], []
    for window in design["windows"]:
        spec = prepared(window)
        market = pickle.loads(Path(spec["data"]).read_bytes())
        def fetch(path, arm, seed, source=None, fseed=None, manifest=None):
            r = accepted(path)
            if r is None:
                raise FileNotFoundError(f"Report requires the complete {scope} design: {path}")
            expected = (spec["study"], window, arm, seed, source, fseed, sha(manifest) if manifest else None)
            if tuple(r[k] for k in ("study","window","arm","ppo_seed","source_method","function_seed","artifact_sha256")) != expected:
                raise ValueError(f"Receipt belongs to different experiment: {path}")
            cfg = configuration(spec,arm)
            cfg["data"]["pickle_file"] = Path(spec["data"]).name
            fields = ("study","window","study_fingerprint","tickers","source_method","function_seed","ppo_seed","arm",
                      "periods","source_period","model","artifact_sha256","data_sha256","ppo","transaction_cost",
                      "turnover_basis","device","torch_version","python_version","numpy_version","runtime_sha256",
                      "evaluator_sha256")
            row = {k:r[k] for k in fields}
            if manifest:
                m = json.loads(manifest.read_bytes())
                row.update(code_sha256=m["code_sha256"], reward_rules_sha256=m["reward_config_sha256"])
            if (r["data_sha256"] != sha(spec["data"]) or r["model"] != spec["model"]
                    or r["source_period"] != spec["source_period"] or r["fingerprint"] != digest(dict(unit=row,config=cfg))):
                raise ValueError(f"Cannot reproduce the run identity: {path}")
            audit_result(spec,r,json.loads((path/"learning_curve.json").read_bytes()),market)
            rows.append(dict(window=window,source=source,function_seed=fseed,ppo_seed=seed,arm=arm,
                             fingerprint=r["fingerprint"],**measurements(r)))
            return r
        wdir = root/window
        base_dir = (baseline_root or root)/window/"baselines"
        eq = fetch(base_dir/"equal_weight", "equal_weight", None)
        baselines = {s:fetch(base_dir/f"ppo_{s}"/"ppo_matched", "ppo_matched", s) for s in design["ppo_seeds"]}
        for fseed in design["function_seeds"]:
            selected_paths = {src:selected(root,spec,src,fseed) for src in plan["sources"]}
            for seed in design["ppo_seeds"]:
                cells = {}
                for src, manifest in selected_paths.items():
                    for arm in plan["arms"]:
                        dest = wdir/"paired"/src/f"seed_{fseed}"/f"ppo_{seed}"/arm
                        cells[src,arm] = fetch(dest,arm,seed,src,fseed,manifest)
                    for arm in ("zero","matched_direct","direct"):
                        pairs.append(compare(cells[src,"pbir"],cells[src,arm],"pbir_minus_"+arm,src,fseed,seed))
                a, b = cells["pbir","pbir"], cells["pure_gift","direct"]
                pairs.append(compare(a,b,"end_to_end_pbir_minus_gift","both",fseed,seed))
                for src, candidate in (("pbir",a),("pure_gift",b)):
                    for base in (baselines[seed],eq):
                        pairs.append(compare(candidate,base,"end_to_end_"+src+"_minus_"+base["arm"],src,fseed,seed))
    metrics = list(measurements(eq))
    summaries = []
    for key, group in itertools.groupby(sorted(pairs,key=lambda x:(x["window"],x["contrast"],x["source"])),
                                         key=lambda x:(x["window"],x["contrast"],x["source"])):
        group = list(group)
        summaries.append(dict(window=key[0],contrast=key[1],source=key[2],pairs=len(group),
            positive_sharpe_differences=sum(p["sharpe"]>0 for p in group),
            median_delta_sharpe=float(np.median([p["sharpe"] for p in group])),
            **{m:float(np.mean([p[m] for p in group])) if all(p[m] is not None for p in group) else None for m in metrics}))
    overall = []
    for key, group in itertools.groupby(sorted(summaries,key=lambda x:(x["contrast"],x["source"])),
                                         key=lambda x:(x["contrast"],x["source"])):
        group = list(group)
        overall.append(dict(contrast=key[0],source=key[1],windows=len(group),pairs=sum(p["pairs"] for p in group),
            positive_window_means=sum(p["sharpe"]>0 for p in group),
            **{m:float(np.mean([p[m] for p in group])) if all(p[m] is not None for p in group) else None for m in metrics}))
    folder = root/"reports"/scope
    folder.mkdir(parents=True, exist_ok=True)
    for name, records in (("units",rows),("paired_differences",pairs),("window_means",summaries),
                          ("equal_window_means",overall)):
        write_csv(folder/(name+".csv"), records)
    print(f"{scope}: verified {len(rows)} distinct arms/baselines, {len(pairs)} contrasts; {folder}")
    return 0


def main(argv=None):
    plan = json.loads(PLAN.read_bytes())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["check-baseline","baseline","check-four-arm","four-arm","report"])
    p.add_argument("--results-root", type=Path, default=ROOT/"results"/"historical_disjoint_v1"/"end_to_end")
    p.add_argument("--window", choices=plan["windows"], default="W1")
    p.add_argument("--source", choices=plan["sources"])
    p.add_argument("--function-seed", type=int, choices=plan["function_seeds"], default=42)
    p.add_argument("--seed", type=int, choices=plan["ppo_seeds"], default=11)
    p.add_argument("--scope", choices=["launch","full"], default="launch")
    p.add_argument("--baseline-root", type=Path, help="Report only. Read verified independent baselines from this runs directory.")
    args = p.parse_args(argv)
    root = args.results_root.resolve()
    if args.action == "report":
        return report(root, plan, args.scope, args.baseline_root.resolve() if args.baseline_root else None)
    if args.baseline_root is not None:
        p.error("--baseline-root is only valid for report")
    spec = prepared(args.window)
    if "four-arm" in args.action:
        if not args.source:
            p.error("four-arm requires --source")
        manifest = selected(root, spec, args.source, args.function_seed)
        units = [unit(spec, root, arm, args.seed, args.source, args.function_seed, manifest) for arm in plan["arms"]]
    else:
        units = [unit(spec, root, arm, args.seed) for arm in ("equal_weight","ppo_matched")]
    for dest, cfg, row in units:
        run_unit(spec, dest, cfg, row, check=args.action.startswith("check-"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
