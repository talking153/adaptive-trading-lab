"""Run the legacy engine (backtest.run_backtest) and engine v2 on the same synthetic bars and signals."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from adaptive_trading_lab.backtest import BacktestConfig, run_backtest
from adaptive_trading_lab.compiler import CompiledStrategy
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.factory.engine2 import (EXIT_END_OF_DATA, EXIT_STOP, EXIT_TARGET, EXIT_TIME, EngineInputs,
                                                  ExitSpec, simulate)

OLD_REASON_CODE = {"stop": EXIT_STOP, "target": EXIT_TARGET, "time": EXIT_TIME, "end_of_data": EXIT_END_OF_DATA}


def scenario(bars: int, seed: int, *, long_rate: float, short_rate: float, gap_sigma: float = 0.0,
             price: float = 20_000.0) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Hourly bars with optional opening gaps, random entry signals and a smooth positive ATR."""
    rng = np.random.default_rng(seed)
    close = price + np.cumsum(rng.normal(0, 12.0, bars))
    open_ = np.r_[close[0], close[:-1]] + rng.normal(0, gap_sigma, bars) if gap_sigma else np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(6.0, 3.0, bars))
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    frame = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=bars, freq="h", tz="UTC"),
                          "open": open_, "high": high, "low": low, "close": close, "volume": 1_000.0})
    atr = 10.0 + 5.0 * np.abs(np.sin(np.arange(bars) / 17.0))
    atr[:5] = np.nan                                               # a warm-up, like a real indicator
    return frame, rng.random(bars) < long_rate, rng.random(bars) < short_rate, atr


@dataclass(frozen=True, slots=True)
class Trades:
    entry: list[int]
    exit: list[int]
    code: list[int]
    returns: np.ndarray


def run_old(frame: pd.DataFrame, long: np.ndarray, short: np.ndarray, atr: np.ndarray, *, stop: float,
            target: float, holding: int, costs: BacktestConfig) -> tuple[Trades, list[str]]:
    spec = StrategySpec(name="parity", family="parity", long_entry_all=(Rule(IndicatorSpec("price"), "gt", 0.0),),
                        stop_atr=stop, target_atr=target, max_holding_bars=holding, max_holding_minutes=1_440)
    compiled = CompiledStrategy(pd.Series(long), pd.Series(short), pd.Series(atr))
    result = run_backtest(frame, spec, compiled, costs)
    reasons = [trade.exit_reason for trade in result.trades]
    return Trades([t.entry_index for t in result.trades], [t.exit_index for t in result.trades],
                  [OLD_REASON_CODE.get(reason, -1) for reason in reasons],
                  np.array([t.net_return for t in result.trades])), reasons


def run_new(frame: pd.DataFrame, long: np.ndarray, short: np.ndarray, atr: np.ndarray, *, stop: float,
            target: float, holding: int, costs: BacktestConfig) -> Trades:
    n = len(frame)
    inputs = EngineInputs(frame["open"].to_numpy(), frame["high"].to_numpy(), frame["low"].to_numpy(),
                          frame["close"].to_numpy(), long, short, atr, np.ones(n, bool), np.zeros(n, bool),
                          np.full(n, np.nan), np.full(n, np.nan))
    result = simulate(inputs, ExitSpec(stop_atr=stop, target_atr=target, time_stop_bars=holding,
                                       exit_at_session_end=False), costs)
    return Trades(result.entry_index.tolist(), result.exit_index.tolist(), result.exit_code.tolist(), result.returns)
