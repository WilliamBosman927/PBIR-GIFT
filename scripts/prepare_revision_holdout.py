"""Build the frozen holdout panels. First use --download, then reproduce offline.

The raw Yahoo chart response for each stock is cached once. Its query extends
through retrieval so that later splits already reflected in the vendor's
historical OHLC can be reversed. Prices outside the holdout are discarded.
"""
import argparse
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import pickle
import tempfile

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = ROOT / "configs/revision/holdout_universe.yaml"
DEST = ROOT / "data/revision"
DAILY_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}"
HOLIDAYS = set("""
2024-07-04 2024-09-02 2024-11-28 2024-12-25
2025-01-01 2025-01-09 2025-01-20 2025-02-17 2025-04-18
2025-05-26 2025-06-19 2025-07-04 2025-09-01 2025-11-27 2025-12-25
""".split())
CALENDAR_SOURCES = [
    "https://www.nyse.com/publicdocs/ICE_NYSE_2024_Yearly_Trading_Calendar.pdf",
    "https://www.nyse.com/publicdocs/ICE_NYSE_2025_Yearly_Trading_Calendar.pdf",
    "https://www.nyse.com/publicdocs/nyse/regulation/nyse/NYSE_Rules.pdf",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def publish(path, data):
    """Keep an existing frozen snapshot unchanged; replace no different content."""
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"Conflicting frozen file {path}; use a separate revision")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    tmp_path = Path(tmp.name)
    try:
        # Atomic, fail-if-present publication (also safe for concurrent builders).
        path.hardlink_to(tmp_path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"Conflicting frozen file {path}")
    finally:
        tmp_path.unlink()


def validate_plan(plan):
    eligible = set(plan["roster"]) - set(plan["excluded"])
    selected = sorted(eligible, key=lambda ticker: digest(ticker.encode("ascii")))[:12]
    if len(selected) != 12 or plan["panels"] != {"A": selected[::2], "B": selected[1::2]}:
        raise ValueError("Panel membership disagrees with the frozen selection rule")
    if plan["window"] != ["2024-07-01", "2025-12-31"]:
        raise ValueError("Holiday calendar covers the frozen revision period only")


def chart(ticker, start, download):
    raw = DEST / "raw" / f"{ticker}.json"
    meta = raw.with_suffix(".request.json")
    if not raw.exists():
        if not download:
            raise FileNotFoundError(f"{raw} is missing. Run with --download first.")
        now = datetime.now(timezone.utc)
        params = dict(period1=int(datetime.fromisoformat(start).replace(tzinfo=timezone.utc).timestamp()),
                      period2=int(now.timestamp()), interval="1d", events="div,splits",
                      includeAdjustedClose="true")
        response = requests.get(DAILY_URL.format(ticker), params=params,
                                headers={"User-Agent": "Mozilla/5.0"}, timeout=40)
        response.raise_for_status()
        if not response.json()["chart"].get("result"):
            raise ValueError(f"No price history returned for {ticker}")
        publish(meta, json_bytes({"url": response.url, "retrieved_at": now.isoformat(),
                                  "sha256": digest(response.content)}))
        publish(raw, response.content)
    raw_bytes = raw.read_bytes()
    snapshot = json.loads(meta.read_bytes())
    if digest(raw_bytes) != snapshot["sha256"]:
        raise ValueError(f"Raw data hash differs from request receipt: {ticker}")
    result = json.loads(raw_bytes)["chart"]["result"][0]
    if result["meta"]["symbol"] != ticker or result["meta"]["currency"] != "USD":
        raise ValueError(f"Unexpected symbol or currency for {ticker}")
    return result, snapshot


def iso_session(timestamp):
    # Regular US daily bars and action timestamps fall on the same UTC/local date.
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).date().isoformat()


def prices(ticker, chart_data, days):
    market_events = chart_data.get("events", {})
    splits = []
    for event in market_events.get("splits", {}).values():
        ratio = event["numerator"] / event["denominator"]
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError(f"Invalid split for {ticker}")
        splits.append((iso_session(event["date"]), ratio))
    splits.sort()
    quote = chart_data["indicators"]["quote"][0]
    adj = chart_data["indicators"]["adjclose"][0]["adjclose"]
    rows = {}
    scale = None
    for i, stamp in enumerate(chart_data["timestamp"]):
        day = iso_session(stamp)
        if not days[0] <= day <= days[-1]:
            continue
        factor = math.prod(ratio for ex_date, ratio in splits if day < ex_date)
        row = {field: float(quote[field][i]) * factor for field in ("open", "high", "low", "close")}
        row["volume"] = float(quote["volume"][i]) / factor
        adjusted = float(adj[i])
        if not math.isfinite(adjusted) or adjusted <= 0:
            raise ValueError(f"Missing/invalid adjusted close: {ticker} {day}")
        if scale is None:
            scale = row["close"] / adjusted
        row["adjusted_close"] = adjusted * scale
        if (not all(math.isfinite(x) and x > 0 for x in row.values()) or
                not (row["low"] <= min(row["open"], row["close"])
                     <= max(row["open"], row["close"]) <= row["high"]) or day in rows):
            raise ValueError(f"Invalid OHLCV or duplicate date: {ticker} {day}")
        rows[day] = row
    if list(rows) != days:
        raise ValueError(f"Exchange calendar mismatch for {ticker}: {sorted(set(days)^set(rows))}")
    return rows, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch any missing raw snapshots")
    args = parser.parse_args()
    plan = yaml.safe_load(UNIVERSE.read_bytes())
    validate_plan(plan)
    start, end = map(date.fromisoformat, plan["window"])
    days = [(start + timedelta(days=i)) for i in range((end - start).days + 1)]
    days = [d.isoformat() for d in days if d.weekday() < 5 and d.isoformat() not in HOLIDAYS]
    outputs, snaps, events = {}, {}, []
    for label, tickers in plan["panels"].items():
        panel = {day: {"price": {}} for day in days}
        for ticker in tickers:
            data, snap = chart(ticker, days[0], args.download)
            rows, splits = prices(ticker, data, days)
            for day, row in rows.items():
                panel[day]["price"][ticker] = row
            events.extend(dict(ticker=ticker, date=d, ratio=r, source=snap["url"])
                          for d, r in splits if days[0] <= d <= days[-1])
            snaps[ticker] = {**snap, "all_splits_from_start_through_retrieval": splits}
        outputs[f"holdout_{label}.pkl"] = pickle.dumps(panel, protocol=4)
    ledger = dict(start=days[0], end=days[-1], tickers=sorted(snaps), volume_basis="raw_shares",
                  events=events)
    outputs["holdout_splits.json"] = json_bytes(ledger)
    outputs["holdout_provenance.json"] = json_bytes(dict(
        universe_sha256=digest(UNIVERSE.read_bytes()), calendar_sources=CALENDAR_SOURCES,
        sessions_per_panel=len(days), tickers_per_panel=6, raw_snapshots=snaps,
        adjusted_close="Yahoo split/dividend adjusted close, rebased once per stock to first observed as-traded close; daily total-return ratios preserved.",
        ohlcv="Yahoo split-adjusted OHLC multiplied, volume divided, by product of reported strictly later split ratios through retrieval. Retrospective vendor snapshot.",
        vendor_help="https://help.yahoo.com/kb/adjusted-close-sln28256.html",
        sha256={name:digest(data) for name,data in outputs.items()}))
    for name, data in outputs.items():
        publish(DEST / name, data)
    print(f"Verified {len(snaps)} equities, {len(days)} sessions, {len(events)} in-window splits.")


if __name__ == "__main__":
    main()
