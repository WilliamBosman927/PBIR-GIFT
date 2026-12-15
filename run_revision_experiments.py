"""Run the frozen split sensitivity and disjoint six-stock replay protocol."""

import argparse
import json
from itertools import product
from pathlib import Path
from statistics import mean

from analyze_reward_mechanism import analyze
from run_reward_mechanism import ARMS, SOURCES, main as replay
from supplemental_experiment_utils import PROJECT_DIR


PPO_SEEDS = (11, 29, 47)
# These six panel/windows include a verified split during adaptation, validation or test.
SPLIT_WINDOWS = (("portfolio_5stocks", "W1"), ("portfolio_5stocks", "W3"),
                 ("portfolio_5stocks2", "W3"), ("portfolio_5stocks", "W4"),
                 ("portfolio_5stocks2", "W4"), ("portfolio_5stocks", "W5"))
TARGETS = PROJECT_DIR / "configs" / "revision"
OUT = PROJECT_DIR / "results" / "revision_20261204"


def batches(study):
    if study == "holdout":
        for panel, source, seed in product(("A", "B"), SOURCES, PPO_SEEDS):
            yield ("portfolio_5stocks", "W1", source, seed, f"holdout_{panel}")
    else:
        for (dataset, window), source, seed, basis in product(
                SPLIT_WINDOWS, SOURCES, PPO_SEEDS, ("raw", "split")):
            yield (dataset, window, source, seed, basis)


def run_batch(batch, root, *, check=False, smoke=False):
    dataset, window, source, seed, condition = batch
    args = ["--dataset", dataset, "--window", window, "--source-methods", source,
            "--function-seeds", "42", "--ppo-seeds", str(seed),
            "--results-dir", str(root / condition)]
    if condition.startswith("holdout_"):
        args.extend(["--target-config", str(TARGETS / f"{condition}.yaml"),
                     "--split-adjusted", "--split-events", str(PROJECT_DIR / "data/revision/holdout_splits.json"),
                     "--require-disjoint-tickers", "--require-unseen-period"])
    elif condition == "split":
        args.append("--split-adjusted")
    if check:
        args.append("--dry-run")
    if smoke:
        args.extend(["--episodes", "1", "--every-episodes", "1"])
    return replay(args)


def report(study, root):
    conditions = ("raw", "split") if study == "sensitivity" else ("holdout_A", "holdout_B")
    reports = {}
    for condition in conditions:
        planned = [b for b in batches(study) if b[-1] == condition]
        folders = []
        for dataset, window, source, seed, _ in planned:
            target = condition if study == "holdout" else (
                ("config_" if dataset == "portfolio_5stocks" else "config2_") + window)
            folders.append(root / condition / target / dataset / window / "seed_42" /
                           source / "generated" / f"ppo_{seed}")
        if any(not (f / arm / "completed.json").is_file() for f in folders for arm in ARMS):
            raise ValueError(f"Incomplete {condition} runs. Finish the planned matrix before reporting.")
        reports[condition] = analyze(root / condition, PPO_SEEDS, seed_folders=folders)
        groups = reports[condition]["function_groups"]
        if len(groups) * len(PPO_SEEDS) != len(planned):
            raise ValueError(f"Unexpected number of comparable function groups for {condition}")
        for group in groups:
            info = group["condition"]
            if info["ppo"]["max_episodes"] != 50 or info["transaction_cost"] != 0.001:
                raise ValueError("A formal report requires the frozen budget and fee")
            if ("observation_splits" in info) != (condition != "raw"):
                raise ValueError(f"Unexpected observation basis in {condition}")
        arm_rows = []
        for folder in folders:
            for arm in ARMS:
                row = json.loads((folder / arm / "result.json").read_text(encoding="utf-8"))
                arm_rows.append({k: row[k] for k in (
                    "target", "dataset", "window", "source_method", "function_seed", "ppo_seed", "arm"
                )} | {k: row["test_metrics"][k] for k in (
                    "test_total_return", "test_max_drawdown", "test_sharpe"
                )} | {"validation_sharpe_auc": row["normalized_validation_sharpe_auc"]})
        reports[condition]["arm_results"] = arm_rows
    result = {"study": study, "verified_runs": 4 * len(list(batches(study))), "conditions": reports}
    if study == "sensitivity":
        def index_groups(key):
            return {(g["condition"]["dataset"], g["condition"]["window"], g["condition"]["source_method"]): g
                    for g in reports[key]["function_groups"]}
        raw, split = index_groups("raw"), index_groups("split")
        changes = []
        for key, raw_group in raw.items():
            adjusted = split[key]
            for field in raw_group["condition"]:
                if field not in ("observation_splits", "split_ledger_sha256") and (
                        raw_group["condition"][field] != adjusted["condition"][field]):
                    raise ValueError(f"Different {field} across observation conditions: {key}")
            for contrast in ("pbir_minus_zero", "pbir_minus_matched_direct"):
                raw_pairs = raw_group["contrasts"][contrast]["pairs"]
                split_pairs = adjusted["contrasts"][contrast]["pairs"]
                delta = {a["ppo_seed"]: b["delta_test_sharpe"] - a["delta_test_sharpe"]
                         for a, b in zip(raw_pairs, split_pairs, strict=True)
                         if a["ppo_seed"] == b["ppo_seed"]}
                if set(delta) != set(PPO_SEEDS):
                    raise ValueError("PPO seed pairing failed")
                changes.append(dict(dataset=key[0], window=key[1], source=key[2], contrast=contrast,
                                    split_minus_raw_by_seed=delta, mean=mean(delta.values())))
        result["change_in_paired_sharpe"] = changes
    path = root / f"{study}_summary.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)
    print(f"Verified {result['verified_runs']} runs: {path}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", choices=("sensitivity", "holdout"))
    p.add_argument("task", choices=("check", "smoke", "run", "report"))
    p.add_argument("--batch", type=int, help="One 1-based group of four arms")
    p.add_argument("--results-root", type=Path, default=OUT)
    a = p.parse_args()
    root = a.results_root.resolve() / ("smoke" if a.task == "smoke" else "formal")
    units = list(batches(a.study))
    if a.batch is not None and (a.task == "report" or not 1 <= a.batch <= len(units)):
        p.error(f"Choose a batch from 1 to {len(units)} for check, smoke or run")
    if a.task != "report":
        for n, batch in enumerate(units, 1):
            if a.batch is None or n == a.batch:
                print(f"[{n}/{len(units)}] {batch}", flush=True)
                run_batch(batch, root, check=a.task == "check", smoke=a.task == "smoke")
    if a.task == "report" or (a.task == "run" and a.batch is None):
        report(a.study, root)


if __name__ == "__main__":
    main()
