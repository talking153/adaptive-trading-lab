from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig, prepare_market, round_to_tick, run_backtest
from adaptive_trading_lab.compiler import CompiledStrategy
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.fast import fast_backtest_returns

TICK = 0.25
FUTURES = BacktestConfig(starting_equity=10_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=2.0,
                         contracts=1, commission_per_side=0.0, tick_size=TICK, slippage_ticks=0.0)


def _frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=len(rows), freq="h", tz="UTC"),
        "open": [r[0] for r in rows], "high": [r[1] for r in rows],
        "low": [r[2] for r in rows], "close": [r[3] for r in rows], "volume": [1_000.0] * len(rows),
    })


def _strategy(side: str) -> StrategySpec:
    rule = (Rule(IndicatorSpec("price"), "gt", 0.0),)
    return StrategySpec(name="t", family="t", stop_atr=1.0, target_atr=1.0, max_holding_bars=10,
                        **{f"{side}_entry_all": rule})


def _compiled(side: str, atr: float) -> CompiledStrategy:
    entry, flat = pd.Series([True, False, False]), pd.Series([False, False, False])
    return CompiledStrategy(long_entry=entry if side == "long" else flat,
                            short_entry=entry if side == "short" else flat,
                            atr=pd.Series([atr] * 3))


def _on_grid(price: float) -> bool:
    return abs(price / TICK - round(price / TICK)) < 1e-9


def test_round_to_tick() -> None:
    assert round_to_tick(94.9, TICK) == 95.0
    assert round_to_tick(105.1, TICK) == 105.0
    assert round_to_tick(105.13, TICK) == 105.25


def test_contract_mode_target_is_rounded_to_the_tick_grid() -> None:
    """Raw target 105.1 is not a valid MNQ price; the order rests at 105.00.

    The bar's high of 105.05 reaches 105.00 but not 105.10, so before the fix
    this trade did not exit at the target at all.
    """
    frame = _frame([(100, 101, 99, 100), (100, 105.05, 99, 104), (104, 104.5, 103.5, 104)])
    result = run_backtest(frame, _strategy("long"), _compiled("long", 5.1), FUTURES)
    trade = result.trades[0]
    assert trade.exit_reason == "target" and trade.exit_index == 1
    assert trade.exit_price == 105.0 and _on_grid(trade.exit_price)
    assert trade.net_return == pytest.approx(5.0 * 2.0 / 10_000.0)


def test_contract_mode_stop_is_rounded_to_the_tick_grid() -> None:
    """Raw short stop 105.1 becomes 105.00, which the 105.05 high does trigger."""
    frame = _frame([(100, 101, 99, 100), (100, 105.05, 99.5, 104), (104, 104.5, 103.5, 104)])
    result = run_backtest(frame, _strategy("short"), _compiled("short", 5.1), FUTURES)
    trade = result.trades[0]
    assert trade.exit_reason == "stop" and trade.exit_price == 105.0
    assert trade.net_return == pytest.approx(-5.0 * 2.0 / 10_000.0)


@pytest.mark.parametrize("side", ["long", "short"])
def test_fast_kernel_matches_reference_with_tick_rounding(side: str) -> None:
    frame = _frame([(100, 101, 99, 100), (100, 105.05, 94.95, 104), (104, 104.5, 103.5, 104)])
    strategy, compiled = _strategy(side), _compiled(side, 5.1)
    reference = run_backtest(frame, strategy, compiled, FUTURES)
    fast = fast_backtest_returns(prepare_market(frame), strategy, compiled, FUTURES)
    np.testing.assert_allclose(fast, [t.net_return for t in reference.trades], rtol=0, atol=1e-15)


def test_percentage_mode_prices_are_not_rounded() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 105.2, 99, 104), (104, 104.5, 103.5, 104)])
    config = BacktestConfig(fee_bps=0.0, slippage_bps=0.0)
    trade = run_backtest(frame, _strategy("long"), _compiled("long", 5.1), config).trades[0]
    assert trade.exit_price == pytest.approx(105.1)
