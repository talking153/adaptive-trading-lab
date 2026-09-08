from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .dsl import IndicatorSpec, StrategySpec
from .indicators import IndicatorCache, evaluate_all


@dataclass(frozen=True, slots=True)
class CompiledStrategy:
    long_entry: pd.Series
    short_entry: pd.Series
    atr: pd.Series


def compile_strategy(
    spec: StrategySpec,
    frame: pd.DataFrame,
    cache: IndicatorCache | None = None,
) -> CompiledStrategy:
    indicator_cache = cache or IndicatorCache(frame)
    return CompiledStrategy(
        long_entry=evaluate_all(spec.long_entry_all, indicator_cache),
        short_entry=evaluate_all(spec.short_entry_all, indicator_cache),
        atr=indicator_cache.get(IndicatorSpec("atr", period=spec.atr_period)),
    )

