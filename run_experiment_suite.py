"""Run the fixed-function PBIR mechanism experiments in reproducible batches."""

import argparse
from itertools import product
import json
from pathlib import Path
import sys
import tempfile

import yaml

import run_reward_mechanism as replay
from analyze_reward_mechanism import analyze
from supplemental_experiment_utils import (
    DATASETS, WINDOWS, SEEDS, PROJECT_DIR, base_config_path, file_sha256, resolve_path,
)


def matrix(scope):
    if scope == "full":
        return list(product(DATASETS, WINDOWS)), SEEDS, (11, 29, 47)
    return [(DATASETS[0], WINDOWS[0])], (42,), (11,) if scope == "smoke" else (11, 29, 47)


def result_root(scope, options):
    if options.results_dir:
        return resolve_path(options.results_dir)
    parts = ["mechanism_smoke" if scope == "smoke" else "reward_mechanism"]
    if options.score_source != "generated":
        parts.append(options.score_source)
    if options.turnover_basis != "previous_target":
        parts.append(options.turnover_basis)
    if options.transaction_cost is not None:
        parts.append(f"fee_{options.transaction_cost}")
    if options.holdout_config:
        parts.append(options.holdout_config.stem)
    return PROJECT_DIR / "results" / "_".join(parts)


def summarize(scope, root, options):
    cells, function_seeds, ppo_seeds = matrix(scope)
    folders = []
    expected = {}
    for dataset, window in cells:
        target = resolve_path(options.holdout_config) if options.holdout_config else base_config_path(dataset, window)
        config = yaml.safe_load(target.read_text(encoding="utf-8"))
        cost = config["portfolio"]["transaction_cost"] if options.transaction_cost is None else options.transaction_cost
        target_hash = file_sha256(target)
        for function_seed, source in product(function_seeds, replay.SOURCES):
            group = (target.stem, dataset, window, function_seed, source, options.score_source)
            expected[group] = (cost, target_hash)
            for seed in ppo_seeds:
                folders.append(root / target.stem / dataset / window / f"seed_{function_seed}"
                               / source / options.score_source / f"ppo_{seed}")

    missing = [folder / arm for folder in folders for arm in replay.ARMS
               if not (folder / arm / "completed.json").is_file()]
    if missing:
        raise ValueError(f"{len(missing)} expected runs lack a completion receipt. First: {missing[0]}")
    report = analyze(root, ppo_seeds, seed_folders=folders)
    for group_report in report["function_groups"]:
        c = group_report["condition"]
        key = tuple(c[k] for k in ("target", "dataset", "window", "function_seed", "source_method", "score_source"))
        if (key not in expected or (c["transaction_cost"], c["base_config_sha256"]) != expected[key]
                or c["turnover_basis"] != options.turnover_basis
                or c["ppo"]["max_episodes"] != (1 if scope == "smoke" else 50)):
            raise ValueError(f"Results do not match the requested {scope} protocol: {key}")
        del expected[key]
    if expected:
        raise ValueError(f"Missing expected function groups: {list(expected)}")
    report.update(scope=scope, verified_runs=len(folders) * len(replay.ARMS))
    path = root / f"suite_{scope}_summary.json"
    # Replace the derived report only after the entire requested scope has passed.
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, delete=False) as fh:
        tmp = Path(fh.name)
    try:
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Verified {report['verified_runs']} runs. Paired contrasts: {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "smoke", "pilot", "full", "report"), nargs="?", default="check")
    parser.add_argument("--scope", choices=("smoke", "pilot", "full"),
                        help="Matrix to check or summarize (default: full)")
    parser.add_argument("--results-dir", type=Path, help="Override the default condition-specific results directory")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--artifact-root", type=Path, help="Extracted frozen interface directory")
    inputs.add_argument("--source-root", type=Path, help="Existing complete Stage B results directory")
    parser.add_argument("--score-source", choices=("generated", "manual"), default="generated")
    parser.add_argument("--turnover-basis", choices=("previous_target", "drifted"), default="previous_target")
    parser.add_argument("--transaction-cost", type=float)
    parser.add_argument("--holdout-config", type=Path, help="Target YAML for five disjoint stocks in a later period")
    options = parser.parse_args(argv)
    if options.scope and options.command not in ("check", "report"):
        parser.error("--scope applies to check and report only")
    if options.transaction_cost is not None and not 0 <= options.transaction_cost < 1:
        parser.error("--transaction-cost must be in [0, 1)")
    scope = (options.scope or "full") if options.command in ("check", "report") else options.command
    cells, function_seeds, ppo_seeds = matrix(scope)
    root = result_root(scope, options)
    count = len(cells) * len(function_seeds) * len(ppo_seeds) * len(replay.SOURCES) * len(replay.ARMS)
    print(f"{options.command}: {scope}, {count} runs, output {root}", flush=True)
    if options.command != "report":
        for index, (dataset, window) in enumerate(cells, 1):
            args = ["--dataset", dataset, "--window", window, "--results-dir", str(root),
                    "--function-seeds", *map(str, function_seeds), "--ppo-seeds", *map(str, ppo_seeds),
                    "--score-source", options.score_source, "--turnover-basis", options.turnover_basis]
            if options.transaction_cost is not None:
                args.extend(["--transaction-cost", str(options.transaction_cost)])
            if options.holdout_config:
                args.extend(["--target-config", str(options.holdout_config),
                             "--require-disjoint-tickers", "--require-unseen-period"])
            if options.artifact_root:
                args.extend(["--artifact-root", str(options.artifact_root)])
            if options.source_root:
                args.extend(["--source-root", str(options.source_root)])
            if scope == "smoke":
                args.extend(["--episodes", "1", "--every-episodes", "1"])
            if options.command == "check":
                args.append("--dry-run")
            print(f"[{index}/{len(cells)}] {dataset} {window}", flush=True)
            status = replay.main(args)
            if status:
                return status
    if options.command != "check":
        summarize(scope, root, options)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"Experiment suite failed: {exc}")
