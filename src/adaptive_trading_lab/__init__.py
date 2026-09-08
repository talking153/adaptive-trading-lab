"""Adaptive Trading Lab research engine."""

from .backtest import BacktestConfig, BacktestResult, run_backtest
from .dsl import IndicatorSpec, Rule, StrategySpec

__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "IndicatorSpec",
    "Rule",
    "StrategySpec",
    "run_backtest",
]

