"""Paired circular moving-block percentile intervals for the complete six-stock study."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import pickle

import numpy as np

from portfolio_env import WINDOW
from run_reward_mechanism import ARMS, SOURCES
from run_revision_experiments import PPO_SEEDS
from summarize_revision_holdout import PERIODS, REFERENCES, summarize
from supplemental_experiment_utils import PROJECT_DIR, file_sha256, read_json


SEED = 20261204
REPLICATES = 5000
GROUPS = [(f"holdout_{panel}", source) for panel in ("A", "B") for source in SOURCES]
CONTRASTS = [f"pbir_minus_{ref}" for ref in REFERENCES]


def common_calendar(calendars, expected_count, endpoints):
    first = calendars[0]
    if (len(first) != expected_count or first != sorted(set(first))
            or [first[0], first[-1]] != endpoints or any(days != first for days in calendars[1:])):
        raise ValueError("Both panels must have the same ordered, unique scored dates")
    return first


def load_paths(root, report):
    data_root = PROJECT_DIR / "data/revision"
    provenance = read_json(data_root / "holdout_provenance.json")
    calendars = []
    for panel in ("A", "B"):
        path = data_root / f"holdout_{panel}.pkl"
        if file_sha256(path) != provenance["sha256"][path.name]:
            raise ValueError(f"Market file differs from its frozen provenance: {path.name}")
        with path.open("rb") as f:
            sessions = sorted(pickle.load(f).keys())
        start, end = PERIODS["test_period"]
        calendars.append([day for day in sessions if start <= day <= end][WINDOW + 1:])
    dates = common_calendar(calendars, report["test_scored_days"], report["scored_calendar"])
    paths = np.empty((len(GROUPS), len(PPO_SEEDS), len(ARMS), len(dates)))
    for g, (target, source) in enumerate(GROUPS):
        for s, seed in enumerate(PPO_SEEDS):
            folder = root / target / target / "portfolio_5stocks/W1/seed_42" / source / "generated" / f"ppo_{seed}"
            for a, arm in enumerate(ARMS):
                daily = np.asarray(read_json(folder / arm / "result.json")["daily_returns"], dtype=float)
                if daily.shape != (len(dates),) or not np.isfinite(daily).all():
                    raise ValueError(f"Invalid daily net returns for {target}, {source}, {seed}, {arm}")
                paths[g, s, a] = daily
    return dates, paths


def paired_sharpe_deltas(paths):
    """Input axes are block, seed, arm, [bootstrap draw], date. Last output axis is contrast."""
    annual_vol = np.std(paths, axis=-1) * np.sqrt(252)
    annual_mean = np.mean(paths, axis=-1) * 252
    sharpe = np.divide(annual_mean, annual_vol, out=np.zeros_like(annual_mean), where=annual_vol != 0)
    pbir = sharpe[:, :, ARMS.index("pbir")]
    return np.stack([pbir - sharpe[:, :, ARMS.index(ref)] for ref in REFERENCES], axis=-1)


def check_points(paths, report):
    pairs = paired_sharpe_deltas(paths)
    blocks = {(b["target"], b["source_method"]): b for b in report["blocks"]}
    for g, group in enumerate(GROUPS):
        for c, contrast in enumerate(CONTRASTS):
            archived = {p["ppo_seed"]: p["delta_test_sharpe"] for p in blocks[group]["primary"][contrast]["pairs"]}
            if set(archived) != set(PPO_SEEDS) or not np.allclose(
                    pairs[g, :, c], [archived[seed] for seed in PPO_SEEDS], rtol=1e-10, atol=1e-10):
                raise ValueError(f"Seed-paired point estimate differs from the primary report: {group}, {contrast}")
    points = pairs.mean(axis=(0, 1))
    if not np.allclose(points, [report["overall_primary"][c]["equal_block_mean"] for c in CONTRASTS],
                       rtol=1e-10, atol=1e-10):
        raise ValueError("Equal-block point estimates differ from the primary report")
    return points


def block_intervals(paths, length, replicates=REPLICATES, seed=SEED, batch=32):
    days = paths.shape[-1]
    n_blocks = (days + length - 1) // length
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = np.empty((replicates, len(CONTRASTS)))
    for first in range(0, replicates, batch):
        count = min(batch, replicates - first)
        starts = rng.integers(days, size=(count, n_blocks))
        indices = ((starts[:, :, None] + np.arange(length)) % days).reshape(count, -1)[:, :days]
        # Apply the same date indices to every panel, function, seed and arm.
        draws[first:first + count] = paired_sharpe_deltas(paths[..., indices]).mean(axis=(0, 1))
    return np.quantile(draws, [.025, .975], axis=0, method="linear")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal_root", type=Path)
    parser.add_argument("verified_readout", type=Path, help="Complete report from summarize_revision_holdout.py")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = read_json(args.verified_readout)
    if report.get("verified_runs") != 48:
        raise ValueError("This supplementary analysis requires the complete verified 48-run readout")
    if report != summarize(args.formal_root, "Tesla T4"):
        raise ValueError("Readout differs from a fresh verification of the full holdout archive")
    dates, paths = load_paths(args.formal_root, report)
    points = check_points(paths, report)
    result = {"method": "Paired circular moving-block bootstrap, two-sided marginal percentile intervals",
              "conditions": "Fixed trained policies and U.S. market period; approximate within-period date uncertainty.",
              "primary_block_length": 10, "sensitivity_lengths": [5, 20],
              "replicates_per_length": REPLICATES, "rng_per_length": "PCG64", "seed": SEED,
              "verified_runs": 48, "groups": GROUPS, "ppo_seeds": list(PPO_SEEDS),
              "score_start": dates[0], "score_end": dates[-1], "unique_trading_dates": len(dates),
              "calendar_sha256": sha256("\n".join(dates).encode()).hexdigest(),
              "readout_sha256": file_sha256(args.verified_readout),
              "point_estimates": dict(zip(CONTRASTS, points.tolist())), "percentile_95_intervals": {}}
    for length in (10, 5, 20):
        limits = block_intervals(paths, length)
        result["percentile_95_intervals"][length] = {name: limits[:, c].tolist() for c, name in enumerate(CONTRASTS)}
    with args.output.open("x", encoding="utf-8") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Verified 48 runs, {len(dates)} common trading dates: {args.output}")


if __name__ == "__main__":
    main()
