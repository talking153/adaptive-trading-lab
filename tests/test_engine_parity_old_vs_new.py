"""Legacy engine (backtest.run_backtest) vs engine v2 (factory.engine2) on identical synthetic scenarios.

Where both engines support the same features (next-bar-open entry, ATR stop and
target, bar-count time exit, end of data, percentage and per-contract costs,
tick rounding, gap-through-stop fills) the two ledgers must match exactly.

Known, deliberate differences, each pinned by a test below:

1. The legacy engine closes a position at the next open when the OPPOSITE
   entry signal appears. Engine v2 has no opposite-signal exit.
2. The legacy engine also closes a position by clock time
   (``max_holding_minutes``, at a bar's open). Engine v2 counts bars only.
3. Funding (crypto perpetuals) exists only in the legacy engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig, run_backtest
from adaptive_trading_lab.compiler import CompiledStrategy
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from engine_parity_helpers import run_new, run_old, scenario

COSTS = {"free": BacktestConfig(fee_bps=0.0, slippage_bps=0.0),
         "percent": BacktestConfig(fee_bps=5.0, slippage_bps=2.0),
         "contract": BacktestConfig(starting_equity=50_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=2.0,
                                    contracts=2, commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)}
EXITS = ((2.0, 3.0, 12), (1.0, 5.0, 23), (3.0, 1.0, 4))   # (stop ATR, target ATR, holding bars)


@pytest.mark.parametrize("cost_mode", sorted(COSTS))
@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("gap_sigma", [0.0, 15.0], ids=["no_gaps", "gaps"])
def test_ledgers_match_exactly_where_both_engines_support_the_features(cost_mode: str, side: str,
                                                                       gap_sigma: float) -> None:
    trades = exits_seen = 0
    for seed in range(8):
        frame, long, short, atr = scenario(1_500, seed, long_rate=0.05 if side == "long" else 0.0,
                                           short_rate=0.05 if side == "short" else 0.0, gap_sigma=gap_sigma)
        for stop, target, holding in EXITS:
            old, reasons = run_old(frame, long, short, atr, stop=stop, target=target, holding=holding,
                                   costs=COSTS[cost_mode])
            new = run_new(frame, long, short, atr, stop=stop, target=target, holding=holding, costs=COSTS[cost_mode])
            assert old.entry == new.entry and old.exit == new.exit and old.code == new.code
            np.testing.assert_allclose(new.returns, old.returns, rtol=0, atol=1e-12)
            trades += len(old.entry)
            exits_seen |= sum(1 << code for code in set(new.code))
    assert trades > 1_000
    assert exits_seen & 0b1110 == 0b1110          # stop, target and time exits were all exercised


def test_with_both_signal_sides_the_only_difference_is_the_legacy_opposite_signal_exit() -> None:
    diverged = 0
    for seed in range(10):
        frame, long, short, atr = scenario(1_500, seed, long_rate=0.05, short_rate=0.05, gap_sigma=15.0)
        for stop, target, holding in EXITS:
            old, reasons = run_old(frame, long, short, atr, stop=stop, target=target, holding=holding,
                                   costs=COSTS["percent"])
            new = run_new(frame, long, short, atr, stop=stop, target=target, holding=holding, costs=COSTS["percent"])
            first = next((i for i in range(min(len(old.entry), len(new.entry)))
                          if (old.entry[i], old.exit[i], old.code[i]) != (new.entry[i], new.exit[i], new.code[i])
                          or abs(old.returns[i] - new.returns[i]) > 1e-12), None)
            if first is None:
                continue
            diverged += 1
            # Identical trade for trade until the legacy engine exits on an opposite signal ...
            assert reasons[first] == "opposite_signal"
            np.testing.assert_allclose(new.returns[:first], old.returns[:first], rtol=0, atol=1e-12)
            # ... on a trade both engines opened on the same bar; v2 holds it at least as long.
            assert old.entry[first] == new.entry[first] and old.exit[first] <= new.exit[first]
    assert diverged > 20


def test_only_the_legacy_engine_expires_a_position_by_clock_time() -> None:
    """A 30-hour data gap (e.g. a weekend) inside a trade: legacy exits at the next open, v2 counts bars."""
    stamps = list(pd.date_range("2024-01-01", periods=10, freq="h", tz="UTC"))
    stamps += list(pd.date_range(stamps[-1] + pd.Timedelta(hours=30), periods=10, freq="h"))
    flat = [100.0] * 20
    frame = pd.DataFrame({"timestamp": stamps, "open": flat, "high": [101.0] * 20, "low": [99.0] * 20,
                          "close": flat, "volume": 1.0})
    long, short, atr = np.r_[True, np.zeros(19, bool)], np.zeros(20, bool), np.full(20, 10.0)
    spec = StrategySpec(name="clock", family="t", long_entry_all=(Rule(IndicatorSpec("price"), "gt", 0.0),),
                        stop_atr=2.0, target_atr=3.0, max_holding_bars=15, max_holding_minutes=1_440)
    legacy = run_backtest(frame, spec, CompiledStrategy(pd.Series(long), pd.Series(short), pd.Series(atr)),
                          COSTS["free"])
    assert [(t.exit_index, t.exit_reason) for t in legacy.trades] == [(10, "time_at_open")]
    new = run_new(frame, long, short, atr, stop=2.0, target=3.0, holding=15, costs=COSTS["free"])
    assert new.exit == [15] and new.code == [3]                     # v2: the 15th bar's close
