"""Compare old vs new D2 on exactly the same scored dates. No RL training."""
import argparse
import hashlib
import json
import math
import pickle
import statistics
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--new-d2", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    spec = json.loads((ROOT / "configs/revision/historical_disjoint_panel_v1.json").read_bytes())
    windows = yaml.safe_load((ROOT / "windows.yaml").read_bytes())["windows"]
    paths = dict(d1=ROOT / "data/portfolio_5stocks.pkl",
                 old_d2=ROOT / "data/portfolio_5stocks2.pkl", new_d2=a.new_d2)
    panels, sums = {}, {}
    for k, path in paths.items():
        raw = path.read_bytes()
        sums[k] = hashlib.sha256(raw).hexdigest()
        panels[k] = pickle.loads(raw)
    days = sorted(panels["d1"])
    if any([d for d in days if "2019-01-01" <= d <= "2023-12-31"] !=
           sorted(d for d in db if "2019-01-01" <= d <= "2023-12-31") for db in panels.values()):
        raise ValueError("Session calendars do not match")
    all_returns = {k: [] for k in paths}
    seen = []
    rows = []
    for w in windows:
        s, e = w["test_period"]
        cand = [d for d in days if s <= d <= e]
        test = cand[len(cand)//2:]
        scored, prev = test[21:], test[20:-1]
        if not scored or set(seen).intersection(scored):
            raise ValueError("Empty or duplicate scored dates")
        seen.extend(scored)
        returns = {}
        for k, db in panels.items():
            def close(d, t):
                prices = db[d]["price"]
                if set(prices) != set(spec[k]):
                    raise ValueError(f"Unexpected constituents {k} {d}")
                value = float(prices[t]["adjusted_close"])
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid price {k} {d} {t}")
                return value
            returns[k] = [statistics.mean(close(d,t)/close(pr,t)-1 for t in spec[k])
                          for pr,d in zip(prev, scored)]
            all_returns[k].extend(returns[k])
        rows.append(dict(window=w["name"], n=len(scored), first=scored[0], last=scored[-1],
                         old=statistics.correlation(returns["d1"], returns["old_d2"]),
                         new=statistics.correlation(returns["d1"], returns["new_d2"])))
    old = statistics.correlation(all_returns["d1"], all_returns["old_d2"])
    new = statistics.correlation(all_returns["d1"], all_returns["new_d2"])
    if len(seen) != 629 or abs(old-0.731) >= 0.0005:
        raise ValueError(f"Historical benchmark mismatch: {len(seen)}, {old}")
    result = dict(input_sha256=sums, method="Pearson correlation of daily equal-weight gross "
        "adjusted close-to-close simple returns on the original six disjoint scored windows",
        scored_dates=seen, windows=rows, old=old, new=new, n=len(seen),
        note="Descriptive exposure only. The stock selection is already frozen. No policy was trained.")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists() and json.loads(a.output.read_bytes()) != result:
        raise ValueError("Refusing to overwrite a different audit")
    if not a.output.exists():
        with a.output.open("x", encoding="utf-8") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    print(f"{len(seen)} matched days, old {old:.6f}, new {new:.6f}")


if __name__ == "__main__":
    main()
