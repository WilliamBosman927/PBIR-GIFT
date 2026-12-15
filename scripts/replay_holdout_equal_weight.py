"""Replay the Stage-D equal-weight policy on the two verified revision holdouts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bootstrap_revision_holdout import load_paths, GROUPS
from metrics import max_drawdown, sharpe_ratio
from run_reward_mechanism import ARMS
from run_stage_d_ppo_baselines import _equal_weight_result
from summarize_revision_holdout import PERIODS, summarize
from supplemental_experiment_utils import file_sha256


def performance(returns):
    return {"sharpe": float(sharpe_ratio(returns)),
            "net_period_return_pct": float(100 * (np.prod(1 + returns) - 1)),
            "max_drawdown_pct": float(max_drawdown(returns))}


def accounting(data, tickers, dates):
    sessions = sorted(data)
    prior = sessions[sessions.index(dates[0]) - 1]
    prices = np.array([[data[d]["price"][t]["adjusted_close"] for t in tickers]
                       for d in [prior, *dates]])
    if not np.all(np.isfinite(prices)) or not np.all(prices > 0):
        raise ValueError("Invalid close in frozen holdout")
    moves = np.column_stack((prices[1:] / prices[:-1] - 1, np.zeros(len(dates))))
    target = np.array([1 / len(tickers)] * len(tickers) + [0.0])
    held = np.tile(target, (len(dates), 1))
    held[0] = 1 / len(target)  # Legacy reset allocates equally across stocks AND cash.
    gross = np.sum(held * moves, axis=1)
    drifted = held * (1 + moves) / (1 + gross[:, None])
    return gross, {"previous_target": abs(held-target).sum(axis=1)/2,
                   "drifted": abs(drifted-target).sum(axis=1)/2}


def run():
    archive = ROOT / "results/revision_20261204/colab_holdout_complete"
    formal = archive / "holdout/formal"
    checked = summarize(formal, "Tesla T4")
    if checked != json.loads((archive / "holdout_paired_readout.json").read_bytes()):
        raise ValueError("Frozen PPO readout mismatch")
    dates, policies = load_paths(formal, checked)
    panels, gaps = {}, {}
    for letter in ("A", "B"):
        name = f"holdout_{letter}"
        cfg = yaml.safe_load((ROOT / f"configs/revision/{name}.yaml").read_bytes())
        price_path = ROOT / cfg["data"]["pickle_file"]
        with price_path.open("rb") as handle:
            gross, turnover = accounting(pickle.load(handle), cfg["data"]["tickers"], dates)
        conditions = {}
        for basis, trades in turnover.items():
            for bps in (0, 5, 10, 20):
                fee = bps / 10000
                cost = trades * fee * ((1 + gross) if basis == "drifted" else 1.0)
                replay = deepcopy(cfg)
                replay["portfolio"].update(turnover_basis=basis, transaction_cost=fee)
                official = _equal_weight_result(replay, tuple(PERIODS["test_period"]))
                net = np.asarray(official["daily_returns"])
                np.testing.assert_allclose(net, gross - cost, rtol=1e-11, atol=1e-13)
                conditions[f"{basis}_{bps}bp"] = {
                    **performance(net), "total_one_way_turnover": float(trades.sum()),
                    "daily_returns": net.tolist(),
                }
        original = conditions["previous_target_10bp"]
        diffs = {}
        for arm in ARMS:
            run_gaps = []
            for group, (target, _) in enumerate(GROUPS):
                if target == name:
                    run_gaps.extend(sharpe_ratio(series) - original["sharpe"]
                                    for series in policies[group, :, ARMS.index(arm)])
            if len(run_gaps) != 6:
                raise ValueError("Expected two function sources and three seeds")
            diffs[arm] = {"mean_sharpe_minus_equal_weight": float(np.mean(run_gaps)),
                          "positive_out_of_six": int(sum(x > 0 for x in run_gaps))}
        panels[name] = {"market_sha256": file_sha256(price_path), "benchmark": conditions,
                        "at_original_fee_and_basis": diffs}
    for arm in ARMS:
        cells = [panel["at_original_fee_and_basis"][arm] for panel in panels.values()]
        gaps[arm] = {"equal_panel_mean_delta_sharpe": float(np.mean(
            [cell["mean_sharpe_minus_equal_weight"] for cell in cells])),
            "positive_out_of_twelve": sum(cell["positive_out_of_six"] for cell in cells)}
    return {"analysis": "Exploratory equal-weight replay on the previously evaluated holdout",
            "verified_ppo_runs": 48, "test_dates": dates, "panels": panels,
            "original_10bp_previous_target_policy_minus_benchmark": gaps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    data = run()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if json.loads(path.read_bytes()) != data:
            raise ValueError(f"Existing analysis differs: {path}")
    else:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(data["original_10bp_previous_target_policy_minus_benchmark"], indent=2))
    for name, panel in data["panels"].items():
        for cond in ("previous_target_10bp", "drifted_0bp", "drifted_10bp", "drifted_20bp"):
            print(name, cond, {k: round(v, 6) for k,v in panel["benchmark"][cond].items()
                               if k != "daily_returns"})
