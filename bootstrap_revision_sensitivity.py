"""Paired uncertainty for the historical split correction, conditional on the fitted policies."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np

from portfolio_env import WINDOW
from summarize_revision_sensitivity import (
    BASES, BLOCKS, REFERENCES, expected_folders, summarize, verified_rows,
)
from supplemental_experiment_utils import PROJECT_DIR, file_sha256, read_json


def aligned_windows(root):
    """Group all policies evaluated on the same dates, including both panels in W3 and W4."""
    folders = expected_folders(root)
    markets = {}
    calendars = {}
    windows = {}
    for block in BLOCKS:
        panel, window, _, _ = block
        if panel not in markets:
            price_file = PROJECT_DIR / "data" / (panel + ".pkl")
            with price_file.open("rb") as stream:
                markets[panel] = file_sha256(price_file), sorted(pickle.load(stream))
        digest, dates = markets[panel]
        paths = []
        for basis in BASES:
            arms = []
            for arm in ("pbir", *REFERENCES):
                row = read_json(folders[(basis, *block, arm)] / "result.json")
                start, end = row["periods"]["test_period"]
                days = [d for d in dates if start <= d <= end][WINDOW + 1:]
                if digest != row["data_sha256"] or days != calendars.setdefault(window, days):
                    raise ValueError(f"Input or scoring calendar differs for {block}")
                returns = np.asarray(row["daily_returns"], dtype=float)
                if returns.shape != (len(days),) or not np.isfinite(returns).all():
                    raise ValueError(f"Invalid daily path for {block}")
                arms.append(returns)
            paths.append(arms)
        windows.setdefault(window, []).append(paths)
    unique = set().union(*calendars.values())
    if len(unique) != sum(map(len, calendars.values())):
        raise ValueError("Scoring windows overlap")
    return calendars, {w: np.asarray(v) for w, v in windows.items()}


def paired_gaps(returns):
    # Dimensions: matched condition, price basis, arm, [draw], date.
    volatility = np.std(returns, axis=-1)
    sharpe = np.divide(np.mean(returns, axis=-1) * np.sqrt(252), volatility,
                       out=np.zeros_like(volatility), where=volatility > 0)
    gaps = sharpe[:, :, :1] - sharpe[:, :, 1:]
    raw, adjusted = gaps[:, 0], gaps[:, 1]
    return np.stack((raw, adjusted, adjusted - raw), axis=1)


def draws_by_date(windows, length, repetitions, seed):
    rng = np.random.default_rng(seed)
    draws = np.zeros((3, len(REFERENCES), repetitions))
    for paths in windows.values():
        days = paths.shape[-1]
        blocks = (days + length - 1) // length
        for start in range(0, repetitions, 24):
            size = min(24, repetitions - start)
            offsets = rng.integers(days, size=(size, blocks, 1))
            indices = ((offsets + np.arange(length)) % days).reshape(size, -1)[:, :days]
            draws[:, :, start:start + size] += paired_gaps(paths[..., indices]).sum(axis=0)
    return draws / sum(map(len, windows.values()))


def analyze(root, readout):
    official = read_json(root / "sensitivity_summary.json")
    verified = summarize(verified_rows(root, official), official["change_in_paired_sharpe"])
    verified["source_summary_sha256"] = file_sha256(root / "sensitivity_summary.json")
    # The in-memory report keys its paired rows by integer seed. JSON stores string keys.
    if json.loads(json.dumps(verified, allow_nan=False)) != read_json(readout):
        raise ValueError("Recomputed study differs from archived summary")
    calendars, windows = aligned_windows(root)
    per_pair = np.concatenate([paired_gaps(paths) for paths in windows.values()])
    point = per_pair.mean(axis=0)
    metrics = ("raw", "split", "change")
    names = ["pbir_minus_" + ref for ref in REFERENCES]
    expected = [[verified["overall"]["primary"][name][m] for name in names] for m in metrics]
    np.testing.assert_allclose(point, expected, rtol=0, atol=1e-10)
    result = dict(
        readout_sha256=file_sha256(readout), pairs=len(per_pair), calendars=calendars,
        method="Window-stratified circular date blocks, synchronized across both panels, "
               "price bases, sources, arms and seeds. Equal weight per matched condition.",
        scope="Exploratory date uncertainty conditional on fitted policies and the observed windows.",
        replicates=5000, seed=20261204, primary_length=10, metrics=metrics, references=names,
        point=point.tolist(), descriptive_sd=per_pair.std(axis=0, ddof=1).tolist(),
        intervals={})
    for length in (10, 5, 20):
        draws = draws_by_date(windows, length, result["replicates"], result["seed"])
        result["intervals"][length] = {
            "percentile95": np.quantile(draws, [.025, .975], axis=-1).transpose(1, 2, 0).tolist(),
            "bonferroni95_two_changes": np.quantile(draws[2], [.0125, .9875], axis=-1).T.tolist(),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Verified historical sensitivity archive")
    folder = parser.parse_args().folder
    result = analyze(folder / "sensitivity/formal", folder / "sensitivity_readout.json")
    dest = folder / "paired_date_intervals.json"
    payload = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    if dest.exists() and dest.read_bytes() != payload:
        raise ValueError("Existing interval report differs")
    if not dest.exists():
        dest.write_bytes(payload)
    print(dest, result["pairs"], "paired conditions", sum(map(len, result["calendars"].values())), "dates")
