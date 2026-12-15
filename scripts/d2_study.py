"""Portable study inputs shared by D2 source generation and out-of-sample scoring."""
import argparse
from hashlib import sha256
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "configs/revision/d2_study_v1.json"


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def prepared(window):
    plan = json.loads(PLAN.read_bytes())
    if window not in plan["windows"]:
        raise ValueError(f"Unknown study window {window}")
    folder = ROOT / plan["input_dir"]
    for name, expected in plan["hashes"].items():
        if sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen D2 input mismatch in {name}")
    provenance = json.loads((folder / "provenance.json").read_bytes())
    record = provenance["windows"][window]
    data = folder / "portfolio_historical_d2.pkl"
    tickers = plan["panels"]["D2"]
    if set(tickers) & set(plan["panels"]["D1"]) or tickers != provenance["tickers"]:
        raise ValueError("Unexpected portfolio membership")
    splits = record["segments"]
    source_period = record["source_train_period"]
    if not (source_period[0] < source_period[1] < splits["train_period"][0] <
            splits["train_period"][1] < splits["val_period"][0] < splits["val_period"][1] <
            splits["test_period"][0] < splits["test_period"][1]):
        raise ValueError("Overlapping study segments")
    market = pickle.loads(data.read_bytes())
    days = sorted(market)
    if len(days) != 1258 or any(set(market[d]["price"]) != set(tickers) for d in days):
        raise ValueError("Market input membership or calendar differs")
    selected = [d for d in days if splits["test_period"][0] <= d <= splits["test_period"][1]]
    scored = selected[plan["portfolio"]["window"] + 1:]
    if (len(scored) != record["scored_dates"] or
            [scored[0], scored[-1]] != record["scored_period"]):
        raise ValueError("Scored calendar differs from the preregistered accounting")
    cfg = dict(data={"pickle_file":str(data),"tickers":tickers,
                     "observation_splits":json.loads((folder / "splits.json").read_bytes())},
               experiment={**plan["generation"], **splits},
               ppo={**plan["ppo_fixed"],**plan["selected_ppo"]},
               portfolio=plan["portfolio"], llm=plan["llm"], pbir=plan["pbir"])
    return dict(study=plan["study"], cfg=cfg, data=str(data), splits=splits, source_period=source_period,
                model=plan["llm"]["model"], tickers=tickers, scored_dates=scored, window=window,
                fingerprint=digest(dict(plan=plan, window=window, record=record)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=[f"W{i}" for i in range(1,7)])
    args = parser.parse_args()
    dates = []
    for window in ([args.window] if args.window else json.loads(PLAN.read_bytes())["windows"]):
        info = prepared(window)
        scored = info["scored_dates"]
        if set(scored) & set(dates):
            raise ValueError("Study windows share scored returns")
        dates.extend(scored)
        print(window, info["study"], info["model"], *info["source_period"], scored[0],
              scored[-1], len(scored), info["fingerprint"])


if __name__ == "__main__":
    main()
