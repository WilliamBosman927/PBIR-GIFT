"""Replay both historical function sources across four rewards and independent PPO seeds."""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import math
import os
import pickle
import sys
from shutil import copytree
import tempfile
from pathlib import Path

import yaml

from final_paired_runner import materialize_shared_code_artifact, prepare_frozen_configs
from hparam_sweep_runner import _validate_data
from portfolio_env import WINDOW
from supplemental_experiment_utils import (
    DATASETS, WINDOWS, PROJECT_DIR, base_config_path, canonical_yaml_sha,
    ensure_isolated_output, file_sha256, read_json, resolve_path, write_json,
)

ARMS = ("zero", "direct", "matched_direct", "pbir")
SOURCES = ("pure_gift", "pbir")
MARKER = ".reward-mechanism-v1"
PACKAGED_SOURCES = PROJECT_DIR / "evidence/mechanism_sources"
PACKAGED_SELECTION = PROJECT_DIR / "evidence/stage_a_tuning/selection/selected_ppo.yaml"
LOCAL_SELECTION = PROJECT_DIR / (
    "results/stage_a_tuning/portfolio_5stocks/W1/seed_42/selection/selected_ppo.yaml")


def historical_selection_hash(path: Path) -> str:
    # The public archive redacts two absolute source paths. Pin that exact
    # published document (ignoring checkout line endings) to its Stage-A source.
    text = path.read_text(encoding="utf-8")
    normalized = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if normalized == "cd9fd2be6e56c168a4fa70d122d90c689338a5d33a61ae617d249b11bd65e71f":
        return "9b842765352e1cc39245fd4a9bec771a7aeeabe4d803ad5d73a4051d971e205f"
    return file_sha256(path)


def split_market_dates(dates, period, source_train_end):
    """Use the same final test half as GIFT, reserving 1/3 of adaptation for validation."""
    days = sorted(d for d in dates if period[0] <= d <= period[1])
    midpoint = len(days) // 2
    training_end = 2 * midpoint // 3
    segments = (days[:training_end], days[training_end:midpoint], days[midpoint:])
    if any(len(segment) < WINDOW + 3 for segment in segments):
        raise ValueError("Training, validation and test each need at least 23 trading dates")
    if source_train_end >= days[0]:
        raise ValueError("The source code-selection training window overlaps the replay period")
    return {key: [segment[0], segment[-1]]
            for key, segment in zip(("train_period", "val_period", "test_period"), segments)}


def verify_target(tickers, start, *, disjoint, unseen):
    symbols = {str(t).strip().upper() for t in tickers}
    if len(symbols) != len(tickers) or "" in symbols or len(symbols) < 5:
        raise ValueError("Use at least five distinct target equities")
    if not (disjoint or unseen):
        return
    history = [yaml.safe_load(base_config_path(dataset, window).read_text(encoding="utf-8"))
               for dataset in DATASETS for window in WINDOWS]
    original = {str(t).upper() for cfg in history for t in cfg["data"]["tickers"]}
    shared = original.intersection(str(t).upper() for t in tickers)
    if disjoint and shared:
        raise ValueError(f"Target shares historical tickers: {sorted(shared)}")
    if unseen and start <= max(cfg["experiment"]["test_period"][1] for cfg in history):
        raise ValueError("Target replay starts before or within a historical evaluation window")


def verify_revision_holdout(target, target_path):
    """Validate both actual configurations against the outcome-independent frozen roster."""
    peers = {"holdout_A.yaml": "A", "holdout_B.yaml": "B"}
    peer_name = target["experiment"]["holdout_peer_config"]
    if {target_path.name, peer_name} != set(peers):
        raise ValueError("Revised holdout requires the paired holdout_A.yaml and holdout_B.yaml configs")
    peer_path = target_path.with_name(peer_name)
    manifest_path = target_path.with_name("holdout_universe.yaml")
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    peer = yaml.safe_load(peer_path.read_text(encoding="utf-8"))
    if peer["experiment"].get("holdout_peer_config") != target_path.name:
        raise ValueError("Holdout peer config must reference its counterpart")
    panels = []
    for path, cfg in ((target_path, target), (peer_path, peer)):
        stocks = cfg["data"]["tickers"]
        dates = cfg["experiment"]["test_period"]
        if stocks != manifest["panels"][peers[path.name]] or dates != manifest["window"]:
            raise ValueError(f"{path.name}: tickers or dates differ from the frozen holdout manifest")
        symbols = {s.strip().upper() for s in stocks}
        if len(symbols) != len(stocks) or len(symbols) < 6 or not symbols.issubset(manifest["roster"]):
            raise ValueError(f"{path.name}: expected at least six distinct stocks from the frozen roster")
        if symbols.intersection(manifest["excluded"]):
            raise ValueError(f"{path.name}: contains historical or previously named development stocks")
        # The development figures cover market data through 28 June 2024.
        if dates[0] <= "2024-06-28":
            raise ValueError(f"{path.name}: revised holdout must start after 2024-06-28")
        panels.append(symbols)
    if panels[0].intersection(panels[1]):
        raise ValueError("Revised holdout panels overlap")
    return {"holdout_universe_sha256": file_sha256(manifest_path),
            "holdout_peer_config_sha256": file_sha256(peer_path)}


def verified_source(path, dataset, window, function_seed, method, selection_sha):
    manifest = read_json(path)
    expected = dict(dataset=dataset, window=window, seed=function_seed,
                    method=method, selection_sha256=selection_sha)
    if any(manifest["source"].get(key) != val for key, val in expected.items()):
        raise ValueError(f"Source provenance or frozen selection mismatch at {path}")
    for component in ("code", "reward_config"):
        child = (path.parent / manifest[f"{component}_file"]).resolve()
        if child.parent != path.parent.resolve() or file_sha256(child) != manifest[f"{component}_sha256"]:
            raise ValueError(f"Invalid {component} in {path}")
    return manifest


def manual_score_artifact(original: Path, scratch: Path) -> Path:
    from manual_potential import MANUAL_POTENTIAL_ID, replace_score_with_manual_potential
    from code_sandbox import validate

    manifest = read_json(original)
    parent_hash = file_sha256(original)
    folder = copytree(original.parent, scratch)
    code_file = folder / manifest["code_file"]
    manual_code = replace_score_with_manual_potential(code_file.read_text(encoding="utf-8"))
    check = validate(manual_code)
    if not check["ok"] or check["state_dim"] != manifest["state_dim"]:
        raise ValueError(f"Manual potential violates the source interface: {check['errors']}")
    code_file.write_bytes(manual_code.encode("utf-8"))
    manifest["code_sha256"] = file_sha256(code_file)
    manifest["score_source"] = "manual"
    manifest["manual_potential_id"] = MANUAL_POTENTIAL_ID
    manifest["parent_artifact_sha256"] = parent_hash
    path = folder / original.name
    write_json(path, manifest)
    return path


def archive_source(manifest: Path, root: Path, digest: str) -> Path:
    dest = root / "sources" / digest
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        staged = copytree(manifest.parent, Path(work) / "source")
        try:
            staged.rename(dest)
        except OSError:
            if not dest.is_dir():
                raise
    path = dest / manifest.name
    if file_sha256(path) != digest:
        raise ValueError(f"Archived manifest changed at {dest}")
    return path


def require_output(root, inputs):
    protected = list(inputs) + [PROJECT_DIR / "evidence", PROJECT_DIR / "data"]
    protected += list((PROJECT_DIR / "results").glob("stage_*"))
    ensure_isolated_output(root, protected)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / MARKER
    if not marker.is_file():
        if any(root.iterdir()):
            raise ValueError(f"Output contains unrelated files: {root}")
        marker.touch()


def check_completed(dest, fingerprint):
    if not dest.exists():
        return False
    receipt = read_json(dest / "completed.json")
    if receipt.get("fingerprint") != fingerprint:
        raise ValueError(f"Run inputs changed. Select a separate results directory: {dest}")
    for name in ("result.json", "learning_curve.json", "resolved_config.yaml"):
        if file_sha256(dest / name) != receipt["hashes"].get(name):
            raise ValueError(f"Completed result integrity failure: {dest / name}")
    return True


def run_arm(dest, config, row, fingerprint, manifest_path):
    from gift_controller import GIFTController

    if check_completed(dest, fingerprint):
        print("Reused", dest, flush=True)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete directory in one rename. A failed attempt leaves the arm retryable.
    with tempfile.TemporaryDirectory(prefix=".attempt-", dir=dest.parent) as work:
        stage = Path(work) / "output"
        exp = config["experiment"]
        controller = GIFTController(config, str(stage), seed=row["ppo_seed"])
        fixed = controller.fixed_artifact
        code, rules = fixed["code_sample"], fixed["reward_config"]
        trained = controller._train_ppo(code, rules, override_period=tuple(exp["train_period"]))
        tested = controller._evaluate(
            trained["agent"], code, rules, period=tuple(exp["test_period"]), label="Test",
            direct_scale=trained["env"].direct_scale)
        if controller.llm_call_attempts or row["artifact_sha256"] != fixed["manifest_sha256"]:
            raise ValueError("Replay did not retain its frozen source")
        curve = trained["learning_curve"]
        returns = tested.pop("test_returns")
        if not returns or not all(math.isfinite(value) for value in returns):
            raise ValueError("Final test returns are missing or non-finite")
        result = dict(row, fingerprint=fingerprint, test_metrics=tested, daily_returns=returns,
                      learning_curve_file="learning_curve.json",
                      normalized_validation_sharpe_auc=curve["normalized_validation_sharpe_auc"],
                      total_training_steps=curve["total_training_steps"],
                      reward_calibration=trained.get("reward_calibration"), llm_calls=0)
        saved = copy.deepcopy(config)
        # The ephemeral extraction path is not part of the replay identity.
        saved["experiment"]["fixed_artifact_path"] = str(manifest_path)
        (stage / "resolved_config.yaml").write_text(yaml.safe_dump(saved), encoding="utf-8")
        write_json(stage / "result.json", result)
        write_json(stage / "learning_curve.json", curve)
        hashes = {name: file_sha256(stage / name) for name in
                  ("result.json", "learning_curve.json", "resolved_config.yaml")}
        write_json(stage / "completed.json", {"fingerprint": fingerprint, "hashes": hashes})
        try:
            stage.rename(dest)
        except OSError:
            if not check_completed(dest, fingerprint):
                raise
    print("Completed", dest, flush=True)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default=DATASETS[0])
    parser.add_argument("--window", choices=WINDOWS, default="W1")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--source-root", type=Path, help="Stage-B results root")
    source.add_argument("--artifact-root", type=Path, help="Portable verified source artifacts")
    parser.add_argument("--selection", type=Path, default=(
        PACKAGED_SELECTION if PACKAGED_SELECTION.is_file() else LOCAL_SELECTION))
    parser.add_argument("--target-config", type=Path, help="Target panel YAML; its test_period defines the replay dates")
    parser.add_argument("--require-disjoint-tickers", action="store_true",
                        help="Require target tickers absent from both historical comparison panels")
    parser.add_argument("--require-unseen-period", action="store_true",
                        help="Require training to begin after the latest historical W6 test date")
    parser.add_argument("--function-seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--ppo-seeds", nargs="+", type=int, default=[11, 29, 47])
    parser.add_argument("--source-methods", choices=SOURCES, nargs="+", default=list(SOURCES))
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--score-source", choices=("generated", "manual"), default="generated",
                        help="Keep the selected features/rules and optionally substitute the fixed hand-written score")
    parser.add_argument("--turnover-basis", choices=("previous_target", "drifted"),
                        default="previous_target", help="Transaction-cost accounting convention")
    parser.add_argument("--transaction-cost", type=float, help="Proportional fee (e.g. 0.001 for 10 bp)")
    parser.add_argument("--split-adjusted", action="store_true",
                        help="Restate raw observation OHLC for splits effective by each signal date")
    parser.add_argument("--split-events", type=Path,
                        help="Split ledger for raw OHLC (defaults to the historical FINSABER panels)")
    parser.add_argument("--episodes", type=int, help="Override frozen episode budget for a shorter study")
    parser.add_argument("--every-episodes", type=int, default=5)
    parser.add_argument("--results-dir", type=Path, help="Destination for this observation condition")
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs and print the run matrix without training or writing results")
    args = parser.parse_args(argv)
    if args.split_events and not args.split_adjusted:
        parser.error("--split-events requires --split-adjusted")
    if args.results_dir is None:
        directory = "reward_mechanism_split_adjusted" if args.split_adjusted else "reward_mechanism"
        args.results_dir = PROJECT_DIR / "results" / directory
    for values in (args.function_seeds, args.ppo_seeds, args.source_methods, args.arms):
        if len(values) != len(set(values)):
            parser.error("Seeds, source methods and arms must be unique within each list")
    if any(seed < 0 or seed >= 2**32 for seed in args.function_seeds + args.ppo_seeds):
        parser.error("Seeds must be nonnegative 32-bit integers")
    if args.transaction_cost is not None and not 0 <= args.transaction_cost < 1:
        parser.error("Transaction cost must be in [0,1)")
    if args.every_episodes < 1 or (args.episodes is not None and args.episodes < 1):
        parser.error("Episode counts must be positive")
    if args.artifact_root is None and args.source_root is None:
        if PACKAGED_SOURCES.is_dir():
            args.artifact_root = PACKAGED_SOURCES
        else:
            args.source_root = PROJECT_DIR / "results/stage_b_final"
    return args


def main(argv=None):
    args = arguments(argv)
    base_path = base_config_path(args.dataset, args.window)
    source_conf = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    target_path = resolve_path(args.target_config) if args.target_config else base_path
    target = yaml.safe_load(target_path.read_text(encoding="utf-8"))
    holdout_provenance = {}
    if "holdout_peer_config" in target["experiment"]:
        holdout_provenance = verify_revision_holdout(target, target_path)
        args.require_disjoint_tickers = args.require_unseen_period = True
    selection_path = resolve_path(args.selection)
    selection = yaml.safe_load(selection_path.read_text(encoding="utf-8"))
    frozen, _ = prepare_frozen_configs(target, selection, "controlled_replication")
    config = frozen["pbir"]
    if args.split_adjusted:
        actions = resolve_path(args.split_events or "configs/actions/finsaber_historical_splits.json")
        action_bytes = actions.read_bytes()
        config["data"]["observation_splits"] = json.loads(action_bytes)
        config["data"]["split_ledger_sha256"] = hashlib.sha256(action_bytes).hexdigest()
    data_path = resolve_path(config["data"]["pickle_file"])
    with data_path.open("rb") as handle:
        periods = split_market_dates(pickle.load(handle).keys(), config["experiment"]["test_period"],
                                     source_conf["experiment"]["train_period"][1])
    verify_target(config["data"]["tickers"], periods["train_period"][0],
                  disjoint=args.require_disjoint_tickers, unseen=args.require_unseen_period)
    exp = config["experiment"]
    if args.split_adjusted:
        from split_adjustment import split_factors
        split_factors(config["data"]["observation_splits"], config["data"]["tickers"],
                      [periods["train_period"][0], periods["test_period"][1]])
    exp.update(periods, max_iterations=1, sample_count=1, disable_intrinsic_reward=False,
               disable_reward_rules=False, run_ppo_baselines=False, no_llm=True,
               protocol_role="reward_mechanism")
    exp["learning_curve"] = dict(validation_period=periods["val_period"],
                                 test_period=periods["test_period"], every_episodes=args.every_episodes)
    config["data"]["pickle_file"] = str(data_path)
    _validate_data(config)
    config["portfolio"]["turnover_basis"] = args.turnover_basis
    if args.transaction_cost is not None:
        config["portfolio"]["transaction_cost"] = args.transaction_cost
    if args.episodes is not None:
        config["ppo"]["max_episodes"] = args.episodes

    source_root = resolve_path(args.artifact_root or args.source_root)
    root = resolve_path(args.results_dir)
    if not args.dry_run:
        require_output(root, [source_root])
    selection_sha = historical_selection_hash(selection_path)
    runtime_files = ("gift_controller.py", "portfolio_env.py", "ppo_agent.py", "reward_rules.py",
                     "feature_library.py", "portfolio_features.py", "regime_detector.py", "metrics.py",
                     "code_sandbox.py", "ic_analyzer.py", "learning_curve.py",
                     "split_adjustment.py", "run_reward_mechanism.py")
    if args.score_source == "manual":
        runtime_files += ("manual_potential.py",)
    import torch
    use_cuda = torch.cuda.is_available() and os.getenv("GIFT_TORCH_DEVICE", "").strip().lower() != "cpu"
    common = dict(dataset=args.dataset, window=args.window, target=target_path.stem,
                  **holdout_provenance,
                  periods=periods, data_sha256=file_sha256(data_path), selection_sha256=selection_sha,
                  selection_input_sha256=file_sha256(selection_path),
                  runtime_sha256=canonical_yaml_sha({f: file_sha256(PROJECT_DIR / f) for f in runtime_files}),
                  device=torch.cuda.get_device_name() if use_cuda else "cpu",
                  disjoint_tickers_required=args.require_disjoint_tickers,
                  unseen_period_required=args.require_unseen_period, target_tickers=config["data"]["tickers"],
                  torch_version=str(torch.__version__), python_version=sys.version.split()[0],
                  ppo=config["ppo"], turnover_basis=args.turnover_basis,
                  transaction_cost=config["portfolio"]["transaction_cost"], base_config_sha256=file_sha256(target_path))
    print("Replay periods:", json.dumps(periods))
    if config["data"].get("observation_splits") is not None:
        common["observation_splits"] = config["data"]["observation_splits"]
        common["split_ledger_sha256"] = config["data"].get("split_ledger_sha256")
    count = 0
    with tempfile.TemporaryDirectory(prefix="mechanism-sources-") as tmp:
        for seed, method in itertools.product(args.function_seeds, args.source_methods):
            source_rel = Path(args.dataset) / args.window / f"seed_{seed}" / method
            if args.artifact_root:
                manifest = source_root / source_rel / "shared_artifact.json"
            else:
                manifest, _, _ = materialize_shared_code_artifact(
                    source_root, Path(tmp) / source_rel, args.dataset, args.window, seed, source_method=method)
            verified_source(manifest, args.dataset, args.window, seed, method, selection_sha)
            original_sha = file_sha256(manifest)
            if args.score_source == "manual":
                manifest = manual_score_artifact(manifest, Path(tmp) / "manual" / source_rel)
            digest = file_sha256(manifest)
            if (not args.artifact_root or args.score_source == "manual") and not args.dry_run:
                manifest = archive_source(manifest, root, digest)
            artifact = verified_source(manifest, args.dataset, args.window, seed, method, selection_sha)
            for training_seed, arm in itertools.product(args.ppo_seeds, args.arms):
                cfg = copy.deepcopy(config)
                cfg["pbir"].update(reward_mode=arm, enabled=(arm == "pbir"))
                row = dict(common, function_seed=seed, source_method=method, ppo_seed=training_seed,
                           arm=arm, score_source=args.score_source, source_artifact_sha256=original_sha,
                           artifact_sha256=digest, manual_potential_id=artifact.get("manual_potential_id"),
                           code_sha256=artifact["code_sha256"],
                           reward_rules_sha256=artifact["reward_config_sha256"])
                fingerprint = canonical_yaml_sha({"run": row, "configuration": cfg})
                cfg["experiment"].update(fixed_artifact_path=str(manifest), fixed_artifact_sha256=digest)
                dest = root / target_path.stem / source_rel / args.score_source / f"ppo_{training_seed}" / arm
                if args.dry_run:
                    print("Planned", dest, digest[:12])
                else:
                    run_arm(dest, cfg, row, fingerprint, manifest)
                count += 1
    print(f"{count} specified runs; dry_run={args.dry_run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
