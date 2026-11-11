from __future__ import annotations

from pathlib import Path

import pandas as pd

from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.factory.holdout import (HoldoutLock, HoldoutRegistry, ResearchFrame,
                                                  research_view, save_registry)
from adaptive_trading_lab.factory.store import FactoryStore

MARKET = "TESTUSDT"
LOCK_START = "2022-06-01T00:00:00+00:00"
PRISTINE = "2022-07-01T00:00:00+00:00"


def make_lock(market: str = MARKET, start: str = LOCK_START, pristine: str = PRISTINE) -> HoldoutLock:
    return HoldoutLock(market=market, start_utc=start, end_utc=None, pristine_from_utc=pristine,
                       locked_at="2022-01-01T00:00:00+00:00", note="test lock")


def make_registry(*markets: str) -> HoldoutRegistry:
    return HoldoutRegistry(tuple(make_lock(market) for market in (markets or (MARKET,))))


def write_locks(path: Path, *markets: str) -> HoldoutRegistry:
    registry = make_registry(*markets)
    save_registry(path, registry)
    return registry


def market_data(bars: int = 6_000, seed: int = 5) -> pd.DataFrame:
    """Hourly synthetic data from 2022-01-01; 6,000 bars end in September 2022."""
    return synthetic_regime_data(bars, seed=seed)


def research_frame(store: FactoryStore, bars: int = 6_000, seed: int = 5) -> ResearchFrame:
    return research_view(market_data(bars, seed), MARKET, "1h", make_registry(), store)


def ema_cross(fast: int = 8, slow: int = 32, holding: int = 12, name: str | None = None) -> StrategySpec:
    fast_ema, slow_ema = IndicatorSpec("ema", fast), IndicatorSpec("ema", slow)
    return StrategySpec(name=name or f"ema_{fast}_{slow}", family="test",
                        long_entry_all=(Rule(fast_ema, "cross_above", slow_ema),),
                        short_entry_all=(Rule(fast_ema, "cross_below", slow_ema),),
                        stop_atr=2.0, target_atr=3.0, max_holding_bars=holding,
                        max_holding_minutes=holding * 60)


def momentum(period: int = 6, threshold: float = 0.5, holding: int = 8) -> StrategySpec:
    roc = IndicatorSpec("roc", period)
    return StrategySpec(name=f"mom_{period}_{threshold:g}", family="test",
                        long_entry_all=(Rule(roc, "gt", threshold),),
                        short_entry_all=(Rule(roc, "lt", -threshold),),
                        stop_atr=1.5, target_atr=2.0, max_holding_bars=holding,
                        max_holding_minutes=holding * 60)
