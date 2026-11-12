"""Synthetic intraday session data for tests and end-to-end checks. Never a substitute for market data."""
from __future__ import annotations

import numpy as np
import pandas as pd


def synthetic_session_bars(days: int = 60, seed: int = 0, *, start: str = "2026-01-05",
                           drift_after_or: float = 0.0, or_minutes: int = 30, sigma: float = 4.0) -> pd.DataFrame:
    """5-minute bars, 08:00-16:00 New York time on weekdays (90 minutes of pre-market, then RTH).

    ``drift_after_or`` plants an opening-range-breakout edge: after the first
    close outside the opening range, price drifts that many points per bar in
    the breakout's direction until the close. Zero gives a pure random walk.
    """
    rng = np.random.default_rng(seed)
    rows = []
    price = 20_000.0
    for day in pd.bdate_range(start, periods=days):
        stamps = pd.date_range(f"{day.date()} 08:00", f"{day.date()} 16:00", freq="5min", inclusive="left",
                               tz="America/New_York")
        price += rng.normal(0, 30.0)                       # overnight gap
        or_high, or_low, direction = -np.inf, np.inf, 0
        for stamp in stamps:
            minute = (stamp.hour - 9) * 60 + stamp.minute - 30
            open_ = price
            price += rng.normal(0, sigma) + direction * drift_after_or
            high, low = max(open_, price) + abs(rng.normal(0, 1.5)), min(open_, price) - abs(rng.normal(0, 1.5))
            if 0 <= minute < or_minutes:
                or_high, or_low = max(or_high, high), min(or_low, low)
            elif minute >= or_minutes and direction == 0:
                direction = 1 if price > or_high else -1 if price < or_low else 0
            rows.append((stamp.tz_convert("UTC"), open_, high, low, price, float(rng.integers(200, 2_000))))
    return pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
