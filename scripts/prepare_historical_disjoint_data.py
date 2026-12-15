"""Build a separate historical transfer panel from pinned membership and saved price files.

Use --panel TICKER FILE for each selected ticker, or --finsaber-csv for a full
release with date,symbol,open,high,low,close,adjusted_close,volume. No downloads,
forward filling, ticker substitutions, reindexing, or additional price adjustment.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import pickle
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIELDS = ("open", "high", "low", "close", "adjusted_close", "volume")
START, END = "2019-01-01", "2023-12-31"
ISSUERS = {
    "CSCO": "https://investor.cisco.com/stock-info/dividend-history/default.aspx",
    "NKE": "https://investors.nike.com/stock-info/stock-split-history",
    "UNH": "https://www.unitedhealthgroup.com/investors/archive.html",
    "XOM": "https://investor.exxonmobil.com/stock-info/stock-split-history",
    "CAT": "https://investors.caterpillar.com/stock-info/stock-split-history/default.aspx",
}
STEM = "portfolio_historical_d2"


def file_sha(p):
    digest = hashlib.sha256()
    with p.open("rb") as h:
        for chunk in iter(lambda: h.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PlainUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("Price inputs must be containers of ordinary scalar values")


def bar(data, day, ticker):
    try:
        out = {k: float(data[k]) for k in FIELDS}
    except (KeyError, ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{day} {ticker}: missing or invalid scalar") from exc
    if (not all(math.isfinite(v) and v > 0 for v in out.values()) or
            not out["volume"].is_integer() or
            not out["low"] <= min(out["open"], out["close"]) <=
            max(out["open"], out["close"]) <= out["high"]):
        raise ValueError(f"{day} {ticker}: invalid OHLC, adjusted close or volume")
    return out


def read_source(path, tickers, start=START, end=END):
    symbols = set(tickers)
    out = {s: {} for s in symbols}
    def add(day, sym, data):
        if date.fromisoformat(day).isoformat() != day or day in out[sym]:
            raise ValueError(f"Noncanonical or duplicate date: {sym} {day}")
        out[sym][day] = bar(data, day, sym)
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as h:
            rows = csv.DictReader(h)
            if not set(("date", "symbol", *FIELDS)) <= set(rows.fieldnames or ()):
                raise ValueError(f"Missing price fields in {path.name}")
            for row in rows:
                day, sym = row["date"], row["symbol"]
                if sym in symbols and start <= day <= end:
                    add(day, sym, row)
    else:
        with path.open("rb") as h:
            obj = PlainUnpickler(h).load()
        for day, entry in obj.items():
            if start <= day <= end:
                for sym in symbols:
                    if sym in entry["price"]:
                        add(day, sym, entry["price"][sym])
    return out


def check_grid(series, expected, symbol):
    observed = set(series)
    if not observed or observed != expected:
        raise ValueError(f"Calendar mismatch {symbol}: missing {sorted(expected-observed)[:4]}, "
                         f"extra {sorted(observed-expected)[:4]}")


def compare(expected, other, symbol):
    check_grid(other, set(expected), symbol)
    for day, a in expected.items():
        for field in FIELDS:
            if a[field] != other[day][field]:
                raise ValueError(f"Price mismatch {symbol} {day} {field}")
    return {"symbol": symbol, "days": len(other), "fields": list(FIELDS),
            "comparisons": len(other)*len(FIELDS), "max_abs_difference": 0}


def build(manifest, d1_path, old_path, inputs, checks, config_root):
    from run_reward_mechanism import split_market_dates
    from portfolio_env import WINDOW
    import yaml

    m = json.loads(manifest.read_text(encoding="utf-8"))
    chosen = m["new_d2"]
    if (m["id"] != "historical_D2_disjoint_v1" or len(set(chosen)) != len(chosen)
            or set(chosen) != set(ISSUERS) or set(chosen) & set(m["d1"])
            or set(chosen) != set(inputs)):
        raise ValueError("Input tickers must match the frozen, disjoint membership and ledger")
    first = read_source(d1_path, m["d1"])
    old = read_source(old_path, m["old_d2"])
    grid = set(first[m["d1"][0]])
    for sym, data in [*first.items(), *old.items()]:
        check_grid(data, grid, sym)
    days = sorted(grid)
    source_files = {}
    def metadata(path):
        path = Path(path)
        return {"file": path.name, "bytes": path.stat().st_size, "sha256": file_sha(path)}
    values = {}
    for p in dict.fromkeys(inputs.values()):
        names = [s for s in chosen if inputs[s] == p]
        values.update(read_source(p, names))
        source_files.update({s: metadata(p) for s in names})
    for s in chosen:
        check_grid(values[s], grid, s)
    overlap = [compare(values[s], old[s], s) for s in chosen if s in old]
    duplicate_checks = []
    for s, p in checks:
        ref = values.get(s, old.get(s, first.get(s)))
        if ref is None:
            raise ValueError(f"No reference for {s}")
        if p.resolve() in {inputs.get(s, old_path).resolve()}:
            raise ValueError(f"Cross check for {s} must use a separate file")
        duplicate_checks.append({**compare(ref, read_source(p, [s])[s], s), **metadata(p)})
    windows = {}
    for n in range(1, 7):
        p = config_root / f"config2_W{n}.yaml"
        cfg = yaml.safe_load(p.read_text(encoding="utf-8"))["experiment"]
        if cfg["train_period"][0] < START or cfg["test_period"][1] > END:
            raise ValueError("Experiment window outside data date range")
        periods = split_market_dates(days, cfg["test_period"], cfg["train_period"][1])
        def covered(bounds):
            return [day for day in days if bounds[0] <= day <= bounds[1]]
        test = covered(periods["test_period"])[WINDOW+1:]
        windows[f"W{n}"] = {"config": metadata(p), "source_train_period": cfg["train_period"],
                             "source_train_days": len(covered(cfg["train_period"])),
                             "replay_period": cfg["test_period"], "segments": periods,
                             "segment_dates": {k: len(covered(v)) for k, v in periods.items()},
                             "scored_period": [test[0], test[-1]], "scored_dates": len(test)}
    panel = {d: {"price": {s: values[s][d] for s in chosen}} for d in days}
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["date", "symbol", *FIELDS])
    for d in days:
        for s in chosen:
            writer.writerow([d, s, *(values[s][d][k] for k in FIELDS)])
    def dump(obj):
        return (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    ledger = {"start": START, "end": END, "tickers": chosen, "events": [],
              "volume_basis": "as_supplied", "issuer_history_checked": ISSUERS}
    payload = {STEM+".csv": stream.getvalue().encode(), STEM+".pkl": pickle.dumps(panel, protocol=4),
               "splits.json": dump(ledger)}
    prov = {"id": m["id"], "membership": metadata(manifest), "tickers": chosen,
            "first_price_date": days[0], "last_price_date": days[-1], "dates": len(days),
            "symbol_dates": len(days)*len(chosen), "fields": list(FIELDS),
            "baseline_calendar": metadata(d1_path), "old_d2_reference": metadata(old_path),
            "sources": source_files, "old_d2_field_checks": overlap, "duplicate_field_checks": duplicate_checks,
            "method": "Exact old-panel trading-date grid, exact six-field equality on retained names. "
                      "Raw OHLC and volume as supplied; adjusted_close as supplied for portfolio returns. "
                      "No filling, interpolation, scaling or asset substitution. Calendar is relative to the "
                      "two archived reference panels, not independently exchange-certified.",
            "data_family": "Archived GIFT panel extracts documented as FINSABER S&P 500 historical prices. "
                           "Input hashes identify the exact extracts used. No claim of a byte-level comparison "
                           "with the full upstream release unless supplied as input.",
            "repository": "https://huggingface.co/datasets/finsaber-team/FINSABER-reproduce",
            "windows": windows, "out_sha256": {k: hashlib.sha256(v).hexdigest() for k,v in payload.items()}}
    payload["provenance.json"] = dump(prov)
    return payload, prov


def publish(folder, payload):
    from scripts.prepare_revision_holdout import publish as freeze
    for k, v in payload.items():
        p = folder/k
        if p.exists() and p.read_bytes() != v:
            raise ValueError(f"Would overwrite {p}; use a fresh output folder")
    for k, v in payload.items():
        freeze(folder/k, v)


def verify_release(folder, manifest, d1_path, old_path, config_root):
    """Offline check when the private historical source subsets are unavailable."""
    from run_reward_mechanism import split_market_dates
    from portfolio_env import WINDOW
    import yaml
    m, p = (json.loads(path.read_bytes()) for path in (manifest, folder/"provenance.json"))
    names = m["new_d2"]
    if (p["id"] != m["id"] or p["tickers"] != names or len(names) != len(set(names)) or
            set(names) != set(ISSUERS) or set(names) & set(m["d1"])):
        raise ValueError("Release membership does not match the frozen selection")
    required = {STEM+".pkl", STEM+".csv", "splits.json"}
    if required != set(p["out_sha256"]):
        raise ValueError("Wrong release inventory")
    for key, path in [("membership", manifest), ("baseline_calendar", d1_path),
                      ("old_d2_reference", old_path)]:
        if file_sha(path) != p[key]["sha256"]:
            raise ValueError(f"Reference hash mismatch: {key}")
    for name, sha in p["out_sha256"].items():
        if file_sha(folder/name) != sha:
            raise ValueError(f"Artifact hash mismatch: {name}")
    base = read_source(d1_path, m["d1"])
    dates = set(base[m["d1"][0]])
    old = read_source(old_path, m["old_d2"])
    for s in base:
        check_grid(base[s], dates, s)
    for s in old:
        check_grid(old[s], dates, s)
    with (folder/(STEM+".pkl")).open("rb") as h:
        raw = PlainUnpickler(h).load()
    if set(raw) != dates or any(list(row["price"]) != names for row in raw.values()):
        raise ValueError("Unexpected pickle dates, assets or order")
    raw_values = {s: {d: bar(row["price"][s], d, s) for d,row in raw.items()} for s in names}
    csv_values = read_source(folder/(STEM+".csv"), names)
    for s in names:
        compare(raw_values[s], csv_values[s], s)
        if s in old:
            compare(raw_values[s], old[s], s)
    with (folder/(STEM+".csv")).open(encoding="utf-8") as h:
        if sum(1 for _ in csv.DictReader(h)) != len(dates)*len(names):
            raise ValueError("Unexpected extra CSV rows")
    ledger = json.loads((folder/"splits.json").read_bytes())
    if (ledger["start"], ledger["end"], ledger["tickers"], ledger["events"],
        ledger["volume_basis"], ledger["issuer_history_checked"]) != (
            START, END, names, [], "as_supplied", ISSUERS):
        raise ValueError("Split ledger outside documented scope")
    all_scored = []
    for i in range(1, 7):
        cfg_file = config_root/f"config2_W{i}.yaml"
        cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))["experiment"]
        w = p["windows"][f"W{i}"]
        periods = split_market_dates(dates, cfg["test_period"], cfg["train_period"][1])
        scored = sorted(d for d in dates if periods["test_period"][0] <= d <= periods["test_period"][1])[WINDOW+1:]
        if (file_sha(cfg_file) != w["config"]["sha256"] or periods != w["segments"] or
                w["scored_dates"] != len(scored) or w["scored_period"] != [scored[0], scored[-1]]):
            raise ValueError(f"Window mismatch W{i}")
        all_scored.extend(scored)
    if len(set(all_scored)) != len(all_scored):
        raise ValueError("Scored dates overlap")
    if (p["dates"], p["symbol_dates"]) != (len(dates), len(dates)*len(names)):
        raise ValueError("Incorrect receipt row counts")
    return {"dates": len(dates), "symbol_dates": p["symbol_dates"],
            "separate_scored_dates": len(set(all_scored)), "csv_pickle_fields_compared": p["symbol_dates"]*len(FIELDS)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=ROOT/"configs/revision/historical_disjoint_panel_v1.json")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--panel", action="append", nargs=2, metavar=("TICKER","FILE"))
    group.add_argument("--finsaber-csv", type=Path)
    group.add_argument("--verify-only", action="store_true", help="Revalidate package against local legacy data and configs")
    ap.add_argument("--check-source", action="append", nargs=2, default=[], metavar=("TICKER","FILE"))
    ap.add_argument("--d1", type=Path, default=ROOT/"data/portfolio_5stocks.pkl")
    ap.add_argument("--old-d2", type=Path, default=ROOT/"data/portfolio_5stocks2.pkl")
    ap.add_argument("--config-root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=ROOT/"data/revision/historical_disjoint_v1")
    args = ap.parse_args()
    if args.verify_only:
        print(json.dumps(verify_release(args.out, args.manifest, args.d1, args.old_d2, args.config_root)))
        return
    if args.panel:
        inputs = {s: Path(p) for s, p in args.panel}
        if len(inputs) != len(args.panel):
            raise ValueError("Duplicate --panel ticker")
    else:
        inputs = {s: args.finsaber_csv for s in json.loads(args.manifest.read_bytes())["new_d2"]}
    payload, prov = build(args.manifest, args.d1, args.old_d2, inputs,
                          [(s, Path(p)) for s,p in args.check_source], args.config_root)
    publish(args.out, payload)
    print(prov["id"], prov["dates"], prov["symbol_dates"], prov["out_sha256"][STEM+".pkl"])


if __name__ == "__main__":
    main()
