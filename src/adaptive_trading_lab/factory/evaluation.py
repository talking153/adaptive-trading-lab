"""Evaluate one strategy on one window of a guarded frame, flat at both boundaries."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..backtest import BacktestConfig, prepare_market
from ..compiler import CompiledStrategy, compile_strategy
from ..dsl import StrategySpec
from .holdout import HoldoutFrame, ResearchFrame
from .trials import TrialSession


@dataclass(frozen=True, slots=True)
class WindowResult:
    """Trades of one window. Indices refer to rows of the guarded frame."""

    returns: np.ndarray
    entry_index: np.ndarray
    exit_index: np.ndarray
    entry_ns: np.ndarray
    exit_ns: np.ndarray

    @property
    def trades(self) -> int:
        return int(len(self.returns))


def evaluate_window(data: ResearchFrame | HoldoutFrame, strategy: StrategySpec, start: int, end: int,
                    costs: BacktestConfig, session: TrialSession, *, warmup_bars: int = 1_000) -> WindowResult:
    """Backtest ``strategy`` on rows ``[start, end)``.

    Up to ``warmup_bars`` earlier rows only warm the indicators up. No trade can
    start before ``start``, and entries stop early enough for the holding limit
    to flatten the position inside the window, so windows never overlap.
    """
    if not isinstance(data, (ResearchFrame, HoldoutFrame)):
        raise TypeError("evaluate_window only accepts a ResearchFrame or a HoldoutFrame")
    if session.dataset_id != data.dataset_id:
        raise ValueError("The trial session counts a different dataset than the one being evaluated")
    if not 0 <= start < end <= len(data.frame) or warmup_bars < 0:
        raise ValueError("Invalid evaluation window")
    context_start = max(0, start - warmup_bars)
    context = data.frame.iloc[context_start:end].reset_index(drop=True)
    local_start = start - context_start
    compiled = compile_strategy(strategy, context)
    entries = []
    for values in (compiled.long_entry, compiled.short_entry):
        values = values.copy()
        # The signal on the bar just before the window may execute at its first open.
        values.iloc[:max(0, local_start - 1)] = False
        values.iloc[max(0, len(context) - strategy.max_holding_bars):] = False
        entries.append(values)
    masked = CompiledStrategy(entries[0], entries[1], compiled.atr)
    market = prepare_market(context, validate=False)
    trades = session.run(market, strategy, masked, costs)
    if len(trades.returns) and (trades.entry_index.min() < local_start
                                or trades.exit_index.max() >= len(context)):
        raise RuntimeError("A trade crossed the evaluation window boundary")
    return WindowResult(returns=trades.returns,
                        entry_index=trades.entry_index + context_start,
                        exit_index=trades.exit_index + context_start,
                        entry_ns=market.timestamp_ns[trades.entry_index],
                        exit_ns=market.timestamp_ns[trades.exit_index])
