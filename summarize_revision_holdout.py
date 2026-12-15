"""Read the complete 48-run external holdout and summarize the frozen paired contrasts."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

import yaml

from analyze_reward_mechanism import read_arm
from metrics import max_drawdown
from run_reward_mechanism import LOCAL_SELECTION, PACKAGED_SELECTION
from run_revision_experiments import ARMS, PPO_SEEDS, TARGETS, batches
from supplemental_experiment_utils import PROJECT_DIR, file_sha256, read_json


PERIODS = {"train_period": ["2024-07-01", "2024-12-27"],
           "val_period": ["2024-12-30", "2025-04-01"],
           "test_period": ["2025-04-02", "2025-12-31"]}
REFERENCES = ("zero", "matched_direct")
METRICS = ("test_sharpe", "net_cumulative_return_pct", "max_drawdown_pct", "validation_sharpe_auc")


def signs(values):
    return {"positive": sum(v > 0 for v in values), "negative": sum(v < 0 for v in values),
            "ties": sum(v == 0 for v in values)}


def verify_yaml_digest(path, recorded):
    """Match the archived digest after allowing only Git's LF/CRLF conversion."""
    lf = path.read_bytes().replace(b"\r\n", b"\n")
    if b"\r" in lf or recorded not in (sha256(lf).hexdigest(), sha256(lf.replace(b"\n", b"\r\n")).hexdigest()):
        raise ValueError(f"{path.name} differs from the frozen YAML receipt")
    return recorded


def summarize(root, device):
    plan = {}
    for panel, window, source, seed, target in batches("holdout"):
        folder = root / target / target / panel / window / "seed_42" / source / "generated" / f"ppo_{seed}"
        for arm in ARMS:
            plan[target, source, seed, arm] = folder / arm
    missing = [folder for folder in plan.values() if not (folder / "completed.json").is_file()]
    if missing:
        raise ValueError(f"Missing {len(missing)} of the 48 required receipts. First: {missing[0]}")
    for target in ("holdout_A", "holdout_B"):
        expected = {folder / "completed.json" for key, folder in plan.items() if key[0] == target}
        if set((root / target).rglob("completed.json")) != expected:
            raise ValueError(f"Unexpected receipts in {target}")
        if not (root / target / ".reward-mechanism-v1").is_file():
            raise ValueError(f"Missing experiment root marker in {target}")

    prices = PROJECT_DIR / "data" / "revision"
    ledger = read_json(prices / "holdout_splits.json")
    provenance = read_json(prices / "holdout_provenance.json")
    manifest_path = TARGETS / "holdout_universe.yaml"
    manifest_hash = verify_yaml_digest(manifest_path, provenance["universe_sha256"])
    manifest = yaml.safe_load(manifest_path.read_bytes())
    selection_path = PACKAGED_SELECTION if PACKAGED_SELECTION.is_file() else LOCAL_SELECTION
    selected_ppo = yaml.safe_load(selection_path.read_bytes())["ppo"]
    ledger_hash = file_sha256(prices / "holdout_splits.json")
    if ledger_hash != provenance["sha256"]["holdout_splits.json"]:
        raise ValueError("Split ledger differs from the data preparation receipt")
    group_conditions, functions, measurements = {}, {}, {}
    config_hashes = {}
    runtimes = set()
    for (target, source, seed, arm), folder in plan.items():
        condition, checked_seed, checked_arm, (auc, sharpe) = read_arm(folder)
        row = read_json(folder / "result.json")
        config_name = f"{target}.yaml"
        cfg = yaml.safe_load((TARGETS / config_name).read_bytes())
        peer_name = cfg["experiment"]["holdout_peer_config"]
        for name, field in ((config_name, "base_config_sha256"), (peer_name, "holdout_peer_config_sha256")):
            if name not in config_hashes:
                config_hashes[name] = verify_yaml_digest(TARGETS / name, row.get(field))
        tickers = manifest["panels"][target[-1]]
        expected = {"target": target, "dataset": "portfolio_5stocks", "window": "W1",
                    "source_method": source, "function_seed": 42, "score_source": "generated",
                    "observation_splits": ledger, "split_ledger_sha256": ledger_hash,
                    "data_sha256": provenance["sha256"][f"{target}.pkl"],
                    "holdout_universe_sha256": manifest_hash,
                    "base_config_sha256": config_hashes[config_name],
                    "holdout_peer_config_sha256": config_hashes[peer_name],
                    "disjoint_tickers_required": True, "unseen_period_required": True, "target_tickers": tickers,
                    "periods": PERIODS, "device": device, "turnover_basis": "previous_target",
                    "ppo": cfg["ppo"] | selected_ppo, "transaction_cost": 0.001}
        for field, value in expected.items():
            if row.get(field) != value:
                raise ValueError(f"Unexpected {field} for {folder}")
        if ((seed, arm) != (checked_seed, checked_arm) or condition["test_scored_days"] != 168
                or set(condition["validation_scored_days"]) != {42}
                or condition["checkpoint_training_steps"][-1] != 50 * 105
                or set(row["test_metrics"]["test_avg_weights"]) != set(tickers) | {"CASH"}):
            raise ValueError(f"Incorrect seed, arm, scored days, training budget, or assets in {folder}")
        if group_conditions.setdefault((target, source), condition) != condition:
            raise ValueError(f"Unmatched training conditions for {target} / {source}")
        shared_function = tuple(row[k] for k in ("code_sha256", "reward_rules_sha256"))
        if functions.setdefault(source, shared_function) != shared_function:
            raise ValueError(f"The frozen code or rules differ across targets for {source}")
        runtimes.add(tuple(row[k] for k in ("device", "torch_version", "python_version", "runtime_sha256")))
        daily = row["daily_returns"]
        net = 100 * (math.prod(1 + r for r in daily) - 1)
        mdd = max_drawdown(daily)
        for metric, value in (("test_total_return", net), ("test_max_drawdown", mdd)):
            if not math.isclose(value, row["test_metrics"][metric], abs_tol=1e-9, rel_tol=1e-9):
                raise ValueError(f"Recalculated {metric} differs in {folder}")
        measurements[target, source, seed, arm] = dict(zip(METRICS, (sharpe, net, mdd, auc)))
    if len(runtimes) != 1:
        raise ValueError("The 48 runs use different training runtimes")
    blocks = []
    for target, source in group_conditions:
        arm_means = {arm: {m: mean(measurements[target, source, seed, arm][m] for seed in PPO_SEEDS)
                           for m in METRICS} for arm in ARMS}
        primary = {}
        for ref in REFERENCES:
            pairs = [{"ppo_seed": seed, "delta_test_sharpe": measurements[target, source, seed, "pbir"]["test_sharpe"]
                      - measurements[target, source, seed, ref]["test_sharpe"]} for seed in PPO_SEEDS]
            deltas = [p["delta_test_sharpe"] for p in pairs]
            primary[f"pbir_minus_{ref}"] = {"pairs": pairs, "mean": mean(deltas), **signs(deltas)}
        blocks.append({"target": target, "source_method": source, "primary": primary, "arm_means": arm_means})
    primary = {}
    for ref in REFERENCES:
        name = f"pbir_minus_{ref}"
        block_means = [b["primary"][name]["mean"] for b in blocks]
        deltas = [p["delta_test_sharpe"] for b in blocks for p in b["primary"][name]["pairs"]]
        primary[name] = {"equal_block_mean": mean(block_means), "block_signs": signs(block_means),
                         "seed_pair_signs": signs(deltas)}
    methods = {a: {m: mean(b["arm_means"][a][m] for b in blocks) for m in METRICS} for a in ARMS}
    runtime = dict(zip(("device", "torch_version", "python_version", "runtime_sha256"), runtimes.pop()))
    return {"verified_runs": len(measurements), "ppo_seeds": list(PPO_SEEDS), "function_seed": 42,
            "source_window": "portfolio_5stocks/W1", "runtime": runtime, "test_scored_days": 168,
            "scored_calendar": ["2025-05-02", "2025-12-31"], "split_ledger_sha256": ledger_hash,
            "weighting": "Three matched PPO seeds per panel and function source; four equally weighted blocks. Both panels share the same dates.",
            "return_convention": "Arithmetic means of per-policy fee-net cumulative returns and positive peak-to-trough drawdowns, in percentage points. The frozen drawdown calculation starts at the first scored close.",
            "blocks": blocks, "overall_primary": primary, "overall_arm_means": methods}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal_root", type=Path, help="Directory containing holdout_A and holdout_B")
    parser.add_argument("--device", required=True, help="Exact planned training device recorded in receipts")
    parser.add_argument("--output", type=Path, required=True, help="New result JSON file")
    args = parser.parse_args()
    result = summarize(args.formal_root, args.device)
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as output:
        output.write(content)
    print(f"Verified {result['verified_runs']} external holdout runs: {args.output}")


if __name__ == "__main__":
    main()
