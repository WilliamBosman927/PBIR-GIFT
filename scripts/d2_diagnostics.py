"""Audit the complete D2 design and reprice frozen target paths, without training or LLM calls."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics import max_drawdown, sharpe_ratio
from scripts.d2_evaluate import accepted, replay_turnover, report, write_csv
from scripts.d2_study import PLAN, prepared
from scripts.d2_intervals import SCOPES, scope_plan

BPS = (0, 5, 10, 20)
BASES = ("previous_target", "drifted")
DIAGNOSTICS = ("value_rmse_discounted_return", "raw_advantage_variance")
COST_FIELDS = ("sharpe", "total_return_pct", "max_drawdown_pct", "one_way_turnover", "summed_daily_cost")


def reprice(target, initial, returns, basis, bp, trained):
    """Keep all saved targets fixed. Charge drifted turnover on pretrade NAV."""
    if basis not in BASES or not np.isfinite(bp) or bp < 0:
        raise ValueError("Invalid accounting convention or cost rate")
    if (target.shape != returns.shape or target.ndim != 2 or initial.shape != target.shape[1:]
            or not np.isfinite(returns).all() or not np.isfinite(target).all()):
        raise ValueError("Invalid fixed path")
    previous = np.vstack([initial, target[:-1]])
    gross = np.sum(previous * returns, axis=1)
    if basis == "drifted":
        nav = 1 + gross
        if np.any(nav <= 0):
            raise ValueError("Invalid pretrade NAV")
        pretrade = previous * (1 + returns) / nav[:, None]
        turn = np.abs(target - pretrade).sum(axis=1) / 2
    else:
        nav = np.ones(len(gross))
        turn = replay_turnover(target, initial, trained)
    cost = turn * (bp / 10000) * nav
    return gross - cost, turn, cost


def replays(row, market):
    days = row["scored_dates"]
    calendar = sorted(market)
    i = calendar.index(days[0])
    if not i or calendar[i:i+len(days)] != days:
        raise ValueError("Missing price before evaluation or noncontiguous dates")
    prices = np.array([[market[d]["price"][t]["adjusted_close"] for t in row["tickers"]]
                       for d in [calendar[i-1], *days]], dtype=float)
    if np.any(prices <= 0) or not np.isfinite(prices).all():
        raise ValueError("Invalid adjusted prices")
    returns = np.c_[np.diff(prices, axis=0) / prices[:-1], np.zeros(len(days))]
    w = np.asarray(row["daily_weights"], dtype=float)
    initial = np.asarray(row["initial_weights"], dtype=float)
    scenarios = []
    if row["transaction_cost"] != .001 or row["turnover_basis"] != "previous_target":
        raise ValueError("Not the frozen D2 fee protocol")
    for basis in BASES:
        for bp in BPS:
            net, turn, cost = reprice(w, initial, returns, basis, bp, row["arm"] != "equal_weight")
            if basis == "previous_target" and bp == 10:
                for key, v in (("daily_returns", net), ("daily_cost", cost), ("daily_turnover", turn)):
                    if not np.allclose(v, row[key], rtol=1e-8, atol=2e-8):
                        raise ValueError(f"Repricing disagrees with official {key}")
            scenarios.append(dict(basis=basis, bp=bp, sharpe=sharpe_ratio(net),
                total_return_pct=float(100 * (np.prod(1 + net) - 1)), max_drawdown_pct=max_drawdown(net),
                one_way_turnover=float(turn.sum()), summed_daily_cost=float(cost.sum())))
    return scenarios


def update_means(curve):
    values = np.array([[item[k] for k in DIAGNOSTICS] for item in curve["training_updates"]])
    if not values.size or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Missing or invalid training diagnostic")
    return dict(zip(DIAGNOSTICS, values.mean(axis=0).tolist()))


def receipt_path(unit, root, baseline):
    arm = unit["arm"]
    seed = "ppo_" + unit["ppo_seed"]
    if arm == "equal_weight":
        return baseline/unit["window"]/"baselines"/arm
    if arm == "ppo_matched":
        return baseline/unit["window"]/"baselines"/seed/arm
    return root/unit["window"]/"paired"/unit["source"]/("seed_" + unit["function_seed"])/seed/arm


def read_table(path):
    with path.open(encoding="utf-8", newline="") as inp:
        return list(csv.DictReader(inp))


def analyze(root, baseline, scope):
    plan = scope_plan(json.loads(PLAN.read_bytes()), scope)
    # Rebuild the paired ledger before joining any trajectories. This verifies all receipts,
    # manifests, calculation budgets and calendars, including the external baselines.
    report(root, plan, scope, baseline)
    folder = root/"reports"/scope
    units = read_table(folder/"units.csv")
    pairs = read_table(folder/"paired_differences.csv")
    price_data = {}
    scenarios, training, points, contrasts, diagnostics, dispersion = [], [], [], [], [], []
    by_id, by_seed = {}, defaultdict(dict)
    for u in units:
        path = receipt_path(u, root, baseline)
        fid = u["fingerprint"]
        row = accepted(path, fid)
        if row is None or fid in by_id:
            raise ValueError("Missing or duplicate run in the verified ledger")
        curve = json.loads((path/"learning_curve.json").read_bytes())
        window = u["window"]
        if window not in price_data:
            price_data[window] = pickle.loads(Path(prepared(window)["data"]).read_bytes())
        costs = replays(row, price_data[window])
        fields = {k:u[k] for k in ("window","source","function_seed","ppo_seed","arm","fingerprint")}
        scenarios.extend({**fields, **c} for c in costs)
        updates = None
        if row["arm"] != "equal_weight":
            updates = update_means(curve)
            updates["validation_sharpe_auc"] = row["normalized_validation_sharpe_auc"]
            training.append({**fields, **updates})
            points.extend({**fields, **p} for p in curve["points"])
            group = (window, u["source"], u["function_seed"], u["arm"])
            if row["ppo_seed"] in by_seed[group]:
                raise ValueError("Duplicate PPO seed")
            by_seed[group][row["ppo_seed"]] = row["test_metrics"]["test_sharpe"]
        by_id[fid] = {(c["basis"], c["bp"]):c for c in costs}, updates

    for (w, source, function_seed, arm), values in sorted(by_seed.items()):
        if set(values) != set(plan["ppo_seeds"]):
            raise ValueError("Incomplete within-function seed set")
        dispersion.append(dict(window=w, source=source, function_seed=function_seed, arm=arm,
            seeds=len(values), test_sharpe_sd=float(np.std(list(values.values()), ddof=1))))
    for p in pairs:
        a, ua = by_id[p["left_fingerprint"]]
        b, ub = by_id[p["right_fingerprint"]]
        fields = {k:p[k] for k in ("window","source","function_seed","ppo_seed","contrast",
                                   "left_fingerprint","right_fingerprint")}
        for key, left in a.items():
            contrast = {k:left[k]-b[key][k] for k in COST_FIELDS}
            if key == ("previous_target", 10) and not np.isclose(
                    contrast["sharpe"], float(p["sharpe"]), atol=1e-7, rtol=1e-8):
                raise ValueError("Official paired Sharpe mismatch")
            contrasts.append(dict(**fields, basis=key[0], bp=key[1], **contrast))
        if ua and ub:
            diagnostics.append({**fields, **{k:ua[k]-ub[k] for k in ua}})
    for name, rows in (("fixed_path_costs", scenarios), ("fixed_path_differences", contrasts),
                       ("validation_points", points), ("training_diagnostics", training),
                       ("paired_diagnostics", diagnostics), ("within_function_seed_sd", dispersion)):
        write_csv(folder/(name+".csv"), rows)
    print(f"{len(units)} paths, {len(scenarios)} fixed-path scenarios, {len(points)} validation points")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--scope", choices=SCOPES, default="launch")
    args = parser.parse_args()
    analyze(args.results_root.resolve(), (args.baseline_root or args.results_root).resolve(), args.scope)
