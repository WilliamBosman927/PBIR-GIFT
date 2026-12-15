"""Put a trailing raw OHLC window on the share basis effective at observation time."""

from bisect import bisect_left
from datetime import date
from math import isfinite

import numpy as np


def split_factors(ledger, tickers, dates):
    """Return cumulative new-shares/old-shares ratios aligned to the supplied dates."""
    start, end = (date.fromisoformat(ledger[k]).isoformat() for k in ("start", "end"))
    covered = set(ledger["tickers"])
    if start > end or dates and (dates[0] < start or dates[-1] > end):
        raise ValueError("Observation dates exceed the split ledger's coverage")
    if not set(tickers) <= covered:
        raise ValueError("Target tickers missing from split ledger coverage")
    if ledger["volume_basis"] not in ("as_supplied", "raw_shares"):
        raise ValueError("Set volume_basis to as_supplied or raw_shares")

    # A common multiplier from events before a segment would cancel in the
    # lookback/as-of ratio. Only effective dates within this segment are needed.
    factors = {}
    seen = set()
    for event in ledger["events"]:
        symbol = event["ticker"]
        day = date.fromisoformat(event["date"]).isoformat()
        ratio = float(event["ratio"])
        if (symbol not in covered or not start <= day <= end or
                not event.get("source") or not isfinite(ratio) or ratio <= 0 or
                (symbol, day) in seen):
            raise ValueError(f"Invalid or duplicate split event: {symbol} {day}")
        seen.add((symbol, day))
        if dates and symbol in tickers and dates[0] < day <= dates[-1]:
            if symbol not in factors:
                factors[symbol] = np.ones(len(dates))
            factors[symbol][bisect_left(dates, day)] *= ratio
    return {symbol: np.cumprod(values) for symbol, values in factors.items()}
