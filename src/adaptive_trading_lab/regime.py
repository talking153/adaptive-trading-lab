from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import Iterable

import numpy as np
import pandas as pd

from .backtest import BacktestConfig
from .data import validate_ohlcv
from .dsl import StrategySpec
from .search import SearchResult, screen_candidates


REGIMES = ("trend_up", "trend_down", "range_high_vol", "range_low_vol")


@dataclass(frozen=True, slots=True)
class RegimeConfig:
    fast_ema: int = 24
    slow_ema: int = 96
    atr_period: int = 24
    volatility_window: int = 240
    min_volatility_observations: int = 60
    trend_threshold: float = 0.002

    def __post_init__(self) -> None:
        if min(
            self.fast_ema,
            self.slow_ema,
            self.atr_period,
            self.volatility_window,
            self.min_volatility_observations,
        ) < 1:
            raise ValueError("Regime periods must be positive")
        if self.fast_ema >= self.slow_ema:
            raise ValueError("fast_ema must be smaller than slow_ema")
        if self.min_volatility_observations > self.volatility_window:
            raise ValueError("minimum observations cannot exceed volatility window")
        if self.trend_threshold < 0:
            raise ValueError("trend_threshold cannot be negative")


@dataclass(frozen=True, slots=True)
class RegimeScreenResult:
    regime: str
    result: SearchResult

    def to_record(self) -> dict[str, object]:
        return {"regime": self.regime, **self.result.to_record()}


def classify_regimes(
    frame: pd.DataFrame,
    config: RegimeConfig | None = None,
) -> pd.Series:
    """Classify each close using current and past information only."""

    data = validate_ohlcv(frame)
    settings = config or RegimeConfig()
    close = data["close"].astype(float)
    fast = close.ewm(
        span=settings.fast_ema,
        adjust=False,
        min_periods=settings.fast_ema,
    ).mean()
    slow = close.ewm(
        span=settings.slow_ema,
        adjust=False,
        min_periods=settings.slow_ema,
    ).mean()
    trend_strength = (fast - slow) / close

    previous_close = close.shift(1)
    true_range = pd.concat(
        [
            data["high"] - data["low"],
            (data["high"] - previous_close).abs(),
            (data["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    normalized_atr = (
        true_range.ewm(
            alpha=1 / settings.atr_period,
            adjust=False,
            min_periods=settings.atr_period,
        ).mean()
        / close
    )
    trailing_volatility_median = (
        normalized_atr.rolling(
            settings.volatility_window,
            min_periods=settings.min_volatility_observations,
        )
        .median()
        .shift(1)
    )

    ready = trend_strength.notna() & trailing_volatility_median.notna()
    regimes = pd.Series("unknown", index=data.index, dtype="object")
    regimes.loc[ready & (trend_strength >= settings.trend_threshold)] = "trend_up"
    regimes.loc[ready & (trend_strength <= -settings.trend_threshold)] = "trend_down"
    range_mask = ready & (trend_strength.abs() < settings.trend_threshold)
    regimes.loc[range_mask & (normalized_atr > trailing_volatility_median)] = (
        "range_high_vol"
    )
    regimes.loc[range_mask & (normalized_atr <= trailing_volatility_median)] = (
        "range_low_vol"
    )
    regimes.name = "regime"
    return regimes


def screen_by_regime(
    frame: pd.DataFrame,
    candidates: Iterable[StrategySpec],
    *,
    config: BacktestConfig | None = None,
    regime_config: RegimeConfig | None = None,
    max_candidates: int | None = None,
) -> list[RegimeScreenResult]:
    candidate_list = list(
        islice(candidates, max_candidates)
        if max_candidates is not None
        else candidates
    )
    regimes = classify_regimes(frame, regime_config)
    combined: list[RegimeScreenResult] = []
    for regime in REGIMES:
        results = screen_candidates(
            frame,
            candidate_list,
            config=config,
            entry_mask=regimes.eq(regime),
        )
        combined.extend(RegimeScreenResult(regime, result) for result in results)
    return combined


def regime_distribution(regimes: pd.Series) -> dict[str, float]:
    known = regimes[regimes != "unknown"]
    if known.empty:
        return {regime: 0.0 for regime in REGIMES}
    return {
        regime: float((known == regime).mean())
        for regime in REGIMES
    }
