"""Daily market states that do not depend on a strategy's own entry signal.

The legacy bar-level classifier (``regime.classify_regimes``) labels a bar from
the same short-horizon trend and volatility that most entry rules use, so a
breakout strategy almost never "trades in a range" and an EMA cross is, by
construction, always in one. Regime coverage then measured the strategy's
design, not the market.

Here every bar of a day carries one label, fixed before that day starts from
completed previous days only: the direction of the prior ``trend_days`` return,
and whether the prior ``volatility_days`` realized volatility is above its own
trailing median. When during the day a strategy enters cannot change the label.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MARKET_STATES = ("up_high_vol", "up_low_vol", "down_high_vol", "down_low_vol")
UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class MarketStateConfig:
    trend_days: int = 20
    volatility_days: int = 10
    median_days: int = 250
    min_median_days: int = 40
    day_offset: str = "0h"      # shift of the day boundary from UTC midnight (a session day later on)

    def __post_init__(self) -> None:
        if min(self.trend_days, self.median_days, self.min_median_days) < 1 or self.volatility_days < 2:
            raise ValueError("Market-state windows must be positive (volatility needs at least 2 days)")
        if self.min_median_days > self.median_days:
            raise ValueError("min_median_days cannot exceed median_days")
        pd.Timedelta(self.day_offset)


def daily_market_states(frame: pd.DataFrame, config: MarketStateConfig | None = None) -> pd.Series:
    """One label per bar: the state of the bar's day, known before that day began."""
    settings = config or MarketStateConfig()
    if "session_date" in frame.columns:
        # Futures: the trading session (18:00 ET boundary) is the day, so an evening
        # Globex bar belongs to the next session, not to the UTC calendar day.
        day = pd.to_datetime(frame["session_date"]).dt.tz_localize(None).dt.normalize()
    else:
        day = (frame["timestamp"] - pd.Timedelta(settings.day_offset)).dt.floor("D")
    close = frame["close"].astype(float).groupby(day).last()
    returns = np.log(close).diff()
    # shift(1): a day's label may use closes up to and including the previous day only.
    trend = returns.rolling(settings.trend_days, min_periods=settings.trend_days).sum().shift(1)
    volatility = returns.rolling(settings.volatility_days, min_periods=settings.volatility_days).std().shift(1)
    median = volatility.rolling(settings.median_days, min_periods=settings.min_median_days).median().shift(1)
    ready = trend.notna() & volatility.notna() & median.notna()
    labels = pd.Series(UNKNOWN, index=close.index, dtype="object")
    high = volatility > median
    labels[ready & (trend >= 0) & high] = "up_high_vol"
    labels[ready & (trend >= 0) & ~high] = "up_low_vol"
    labels[ready & (trend < 0) & high] = "down_high_vol"
    labels[ready & (trend < 0) & ~high] = "down_low_vol"
    result = day.map(labels)
    result.name = "market_state"
    return result
