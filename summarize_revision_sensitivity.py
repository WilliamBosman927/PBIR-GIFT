"""Verify all 288 split-sensitivity runs and summarize the 36 paired eight-arm comparisons."""
import argparse
from itertools import product
import json
import math
from pathlib import Path
from statistics import mean

from analyze_reward_mechanism import read_arm
from metrics import max_drawdown
from run_reward_mechanism import ARMS, MARKER, SOURCES
from run_revision_experiments import PPO_SEEDS, SPLIT_WINDOWS
from supplemental_experiment_utils import PROJECT_DIR, file_sha256, read_json


BASES = ("raw", "split")
REFERENCES = ("zero", "matched_direct")
METRICS = ("test_sharpe", "test_total_return", "test_max_drawdown", "validation_sharpe_auc")
FUNCTIONS = [(*cell, source) for cell in SPLIT_WINDOWS for source in SOURCES]
BLOCKS = [(*func, seed) for func in FUNCTIONS for seed in PPO_SEEDS]


def target_name(dataset, window):
    return ("config_" if dataset == "portfolio_5stocks" else "config2_") + window


def indexed(items, fields, expected):
    rows = {tuple(row[k] for k in fields): row for row in items}
    if len(rows) != len(items) or set(rows) != set(expected):
        raise ValueError(f"Unexpected, duplicated or missing rows for {fields}")
    return rows


def check_value(a, b, context):
    if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a, b, abs_tol=1e-9, rel_tol=1e-9):
        raise ValueError(f"Metric mismatch: {context}")


def expected_folders(root):
    folders = {}
    for basis, (dataset, window, source, seed), arm in product(BASES, BLOCKS, ARMS):
        target = target_name(dataset, window)
        folders[basis, dataset, window, source, seed, arm] = (
            root / basis / target / dataset / window / "seed_42" / source / "generated" / f"ppo_{seed}" / arm)
    return folders


def verified_rows(root, report):
    if report.get("study") != "sensitivity" or report.get("verified_runs") != 288 or set(report["conditions"]) != set(BASES):
        raise ValueError("A complete official sensitivity_summary.json with 288 runs is required")
    folders = expected_folders(root)
    expected = {folder / "completed.json" for folder in folders.values()}
    observed = {p for basis in BASES for p in (root / basis).rglob("completed.json")}
    if expected != observed or not all((root / basis / MARKER).is_file() for basis in BASES):
        raise ValueError("Missing or unexpected formal sensitivity receipts")
    ledger = read_json(PROJECT_DIR / "configs/actions/finsaber_historical_splits.json")
    official_rows, conditions, runtime_ids = {}, {}, set()
    ledger_hashes = set()
    for basis in BASES:
        official = report["conditions"][basis]
        official_rows[basis] = indexed(official["arm_results"],
            ("dataset", "window", "source_method", "ppo_seed", "arm"), [(*block, arm) for block in BLOCKS for arm in ARMS])
        conditions[basis] = indexed([g["condition"] for g in official["function_groups"]],
                                    ("dataset", "window", "source_method"), FUNCTIONS)
    for func in FUNCTIONS:
        raw, split = (conditions[b][func] for b in BASES)
        if raw != {k:v for k,v in split.items() if k not in ("observation_splits","split_ledger_sha256")}:
            raise ValueError(f"Frozen conditions differ across price bases: {func}")
        if (split.get("observation_splits") != ledger or not split.get("split_ledger_sha256")
                or raw["ppo"]["max_episodes"] != 50 or raw["turnover_basis"] != "previous_target"
                or raw["transaction_cost"] != .001 or raw["function_seed"] != 42 or raw["score_source"] != "generated"
                or raw["target"] != target_name(*func[:2])):
            raise ValueError(f"Unexpected formal observation, budget or fee settings: {func}")
        ledger_hashes.add(split["split_ledger_sha256"])
        runtime_ids.add(tuple(raw[k] for k in ("device","torch_version","python_version","runtime_sha256")))
    if len(runtime_ids) != 1:
        raise ValueError("Different runtimes in the sensitivity matrix")
    if len(ledger_hashes) != 1:
        raise ValueError("Different archived split ledgers in the sensitivity matrix")
    groups = {b:{} for b in BASES}
    for (basis, dataset, window, source, seed, arm), folder in folders.items():
        condition, checked_seed, checked_arm, (auc, sharpe) = read_arm(folder)
        if condition != conditions[basis][dataset, window, source] or (checked_seed, checked_arm) != (seed, arm):
            raise ValueError(f"Inconsistent archived condition: {folder}")
        single = read_json(folder / "result.json")
        daily = single["daily_returns"]
        metrics = dict(zip(METRICS, (sharpe, 100 * (math.prod(1 + r for r in daily) - 1), max_drawdown(daily), auc)))
        official = official_rows[basis][dataset, window, source, seed, arm]
        if official["function_seed"] != 42 or official["target"] != condition["target"]:
            raise ValueError(f"Wrong function or target: {folder}")
        for name, value in metrics.items():
            check_value(value, official[name], f"{folder}: {name}")
            if name in ("test_total_return", "test_max_drawdown"):
                check_value(value, single["test_metrics"][name], f"{folder}: {name}")
        groups[basis][dataset, window, source, seed, arm] = metrics
    for basis in BASES:
        rows = groups[basis]
        for group in report["conditions"][basis]["function_groups"]:
            cfg = group["condition"]
            func = (cfg["dataset"], cfg["window"], cfg["source_method"])
            for ref in REFERENCES:
                records = group["contrasts"][f"pbir_minus_{ref}"]["pairs"]
                paired = indexed(records, ("ppo_seed",), [(s,) for s in PPO_SEEDS])
                for seed in PPO_SEEDS:
                    key = (*func, seed)
                    gap = rows[(*key,"pbir")]["test_sharpe"] - rows[(*key,ref)]["test_sharpe"]
                    check_value(gap, paired[seed,]["delta_test_sharpe"], f"Archived {basis} contrast: {key}")
    return groups


def compute_pairs(groups, changes):
    change_rows = indexed(changes, ("dataset","window","source","contrast"),
                          [(*f, f"pbir_minus_{r}") for f in FUNCTIONS for r in REFERENCES])
    pairs = {}
    for func in FUNCTIONS:
        for ref in REFERENCES:
            saved = change_rows[(*func, f"pbir_minus_{ref}")]
            saved_by_seed = saved["split_minus_raw_by_seed"]
            if set(saved_by_seed) != {str(s) for s in PPO_SEEDS}:
                raise ValueError(f"Missing matched PPO seeds: {func}, {ref}")
            diffs = []
            for seed in PPO_SEEDS:
                block = (*func, seed)
                raw, split = (groups[b][(*block,"pbir")]["test_sharpe"] - groups[b][(*block,ref)]["test_sharpe"]
                              for b in BASES)
                change = split - raw
                check_value(change, saved_by_seed[str(seed)], f"Archived contrast: {block}, {ref}")
                pairs.setdefault(block, {})[ref] = {"raw": raw, "split": split, "change": change}
                diffs.append(change)
            check_value(mean(diffs), saved["mean"], f"Archived mean change: {func}, {ref}")
    return pairs


def contrasts(pairs, blocks):
    result = {}
    for ref in REFERENCES:
        values = [pairs[block][ref] for block in blocks]
        delta = [v["change"] for v in values]
        result[f"pbir_minus_{ref}"] = {
            "raw": mean(v["raw"] for v in values), "split": mean(v["split"] for v in values),
            "change":mean(delta), "mean_absolute_change":mean(abs(v) for v in delta),
            "change_direction":{"positive":sum(v > 0 for v in delta), "negative":sum(v < 0 for v in delta),
                                "zero":delta.count(0)},
        }
    return result


def arm_levels(groups, blocks):
    result = {}
    for arm in ARMS:
        levels = {basis:{m:mean(groups[basis][(*block,arm)][m] for block in blocks) for m in METRICS}
                  for basis in BASES}
        levels["split_minus_raw"] = {m: levels["split"][m] - levels["raw"][m] for m in METRICS}
        result[arm] = levels
    return result


def summarize(groups, changes):
    expected = {(*block,arm) for block in BLOCKS for arm in ARMS}
    if set(groups) != set(BASES) or any(set(groups[b]) != expected for b in BASES):
        raise ValueError("All 36 complete eight-arm pairs are required")
    pairs = compute_pairs(groups, changes)
    overall = contrasts(pairs, BLOCKS)
    cells = []
    for dataset, window in SPLIT_WINDOWS:
        blocks = [k for k in BLOCKS if k[:2] == (dataset, window)]
        effects = contrasts(pairs, blocks)
        for name, effect in effects.items():
            total = overall[name]["mean_absolute_change"] * len(BLOCKS)
            effect["share_of_absolute_paired_changes"] = (effect["mean_absolute_change"] * len(blocks) / total
                                                         if total else None)
        cells.append({"dataset":dataset, "window":window, "eight_arm_pairs":len(blocks),
                      "primary":effects, "arm_levels":arm_levels(groups, blocks)})
    windows = {}
    for window in sorted({w for _,w in SPLIT_WINDOWS}):
        blocks = [k for k in BLOCKS if k[1] == window]
        windows[window] = {"panels":sorted({k[0] for k in blocks}), "eight_arm_pairs":len(blocks),
                           "primary":contrasts(pairs, blocks)}
    largest_shares = {}
    for name in overall:
        shares = [cell["primary"][name]["share_of_absolute_paired_changes"] for cell in cells]
        maximum = shares[0] if shares[0] is None else max(shares)
        largest_shares[name] = {
            "share":maximum, "panel_windows":[] if maximum is None else
            [[c["dataset"], c["window"]] for c, share in zip(cells, shares)
             if math.isclose(share, maximum, rel_tol=1e-12, abs_tol=1e-15)]}
    return {"verified_runs":288, "eight_arm_pairs":36,
            "estimand":"For each reference, corrected (PBIR - reference) minus raw (PBIR - reference), on test Sharpe.",
            "weighting":"Equal weights per PPO seed, per historical source and per planned panel-window. Four distinct test windows; W3 and W4 each contain two panels on common dates. Results describe the six planned cells.",
            "units":"test_total_return and test_max_drawdown are means of per-policy percentages (positive drawdown); their changes are percentage points. Sharpe and normalized validation Sharpe AUC are unitless.",
            "concentration":"A cell's share sums the absolute values of its six seed/source changes and divides by the sum over all 36 changes. It is undefined when every change is zero.",
            "overall":{"primary":overall, "arm_levels":arm_levels(groups, BLOCKS)},
            "largest_absolute_change_share":largest_shares,
            "by_panel_window":cells, "by_calendar_window":windows,
            "by_function":[{"dataset":f[0], "window":f[1], "source":f[2],
                            "primary":contrasts(pairs, [(*f,s) for s in PPO_SEEDS]),
                            "paired_deltas_by_seed":{s:pairs[(*f,s)] for s in PPO_SEEDS}} for f in FUNCTIONS]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal_root", type=Path, help="Complete archive containing raw/, split/ and sensitivity_summary.json")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    path = args.formal_root / "sensitivity_summary.json"
    official = read_json(path)
    result = summarize(verified_rows(args.formal_root, official), official["change_in_paired_sharpe"])
    result["source_summary_sha256"] = file_sha256(path)
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Verified all 288 runs and 36 complete eight-arm pairs: {args.output}")


if __name__ == "__main__":
    main()
