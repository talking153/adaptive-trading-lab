from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_trading_lab.factory.holdout import HoldoutLock, HoldoutRegistry, research_view
from adaptive_trading_lab.factory.intraday import SessionFrame, prepare
from adaptive_trading_lab.factory.sessions import DEFAULT_CALENDAR_FILE, load_calendar
from adaptive_trading_lab.factory.store import FactoryStore

ROOT = Path(__file__).resolve().parents[1]
CALENDAR = load_calendar(ROOT / DEFAULT_CALENDAR_FILE)
MARKET = "SYNTHMNQ"


def session_bars(days: int = 60, seed: int = 0, *, start: str = "2026-01-05", drift_after_or: float = 0.0,
                 or_minutes: int = 30, sigma: float = 4.0) -> pd.DataFrame:
    """5-minute bars, 08:00-16:00 New York time on weekdays (90 minutes of pre-market, then RTH).

    ``drift_after_or`` plants an opening-range-breakout edge: after the first
    close outside the opening range, price drifts that many points per bar in
    the breakout's direction until the close.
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


def session_frame(store: FactoryStore, frame: pd.DataFrame | None = None, **kwargs) -> SessionFrame:
    bars = session_bars(**kwargs) if frame is None else frame
    after = (bars["timestamp"].iloc[-1] + pd.Timedelta(days=1)).isoformat()
    lock = HoldoutLock(market=MARKET, start_utc=after, end_utc=None, pristine_from_utc=after, locked_at=after,
                       note="synthetic test data; nothing real is locked")
    return prepare(research_view(bars, MARKET, "5m", HoldoutRegistry((lock,)), store), CALENDAR)
