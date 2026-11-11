from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import pytest

from adaptive_trading_lab.backtest import (PROFIT_FACTOR_CAP, BacktestConfig, capped_profit_factor,
                                           prepare_market, run_backtest, stressed_costs)
from adaptive_trading_lab.compiler import CompiledStrategy
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.fast import fast_backtest_metrics


def _frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=len(rows), freq="h", tz="UTC"),
        "open": [row[0] for row in rows], "high": [row[1] for row in rows],
        "low": [row[2] for row in rows], "close": [row[3] for row in rows],
        "volume": [1_000.0] * len(rows),
    })


def _strategy() -> StrategySpec:
    return StrategySpec(name="t", family="t", long_entry_all=(Rule(IndicatorSpec("price"), "gt", 0.0),),
                        stop_atr=1.0, target_atr=1.0, max_holding_bars=10)


def _single_long(atr: float = 5.0) -> CompiledStrategy:
    return CompiledStrategy(long_entry=pd.Series([True, False, False]),
                            short_entry=pd.Series([False, False, False]),
                            atr=pd.Series([atr, atr, atr]))


WINNER = [(100, 101, 99, 100), (100, 106, 99, 105), (105, 106, 104, 105)]
FUTURES = BacktestConfig(starting_equity=10_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=2.0,
                         contracts=1, commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)


def test_profit_factor_is_capped_not_zero_without_losing_trades() -> None:
    frame, config = _frame(WINNER), BacktestConfig(fee_bps=0, slippage_bps=0)
    reference = run_backtest(frame, _strategy(), _single_long(), config)
    fast = fast_backtest_metrics(prepare_market(frame), _strategy(), _single_long(), config)
    assert reference.metrics["trades"] == 1 and reference.metrics["total_return"] > 0
    assert reference.metrics["profit_factor"] == PROFIT_FACTOR_CAP == 99.0
    assert fast["profit_factor"] == PROFIT_FACTOR_CAP


def test_profit_factor_cap_rules() -> None:
    assert capped_profit_factor(0.0, 0.0) == 0.0          # no trades, or only flat trades
    assert capped_profit_factor(0.0, 1.0) == 0.0
    assert capped_profit_factor(3.0, 2.0) == pytest.approx(1.5)
    assert capped_profit_factor(1_000.0, 1.0) == PROFIT_FACTOR_CAP


def test_capped_profit_factor_alone_never_satisfies_a_trade_count_gate() -> None:
    """One lucky trade has the capped PF; the sample gate is what must reject it."""
    frame, config = _frame(WINNER), BacktestConfig(fee_bps=0, slippage_bps=0)
    metrics = fast_backtest_metrics(prepare_market(frame), _strategy(), _single_long(), config)
    minimum_trades = 20
    sane = metrics["trades"] >= minimum_trades
    assert metrics["profit_factor"] >= 1.05 and not sane


def test_stressed_costs_scales_every_cost_component() -> None:
    doubled = stressed_costs(FUTURES, 2.0)
    assert doubled.commission_per_side == pytest.approx(1.24)
    assert doubled.slippage_ticks == pytest.approx(2.0)
    crypto = stressed_costs(BacktestConfig(), 2.0)
    assert (crypto.fee_bps, crypto.slippage_bps) == (10.0, 4.0)
    unchanged = {k: v for k, v in asdict(doubled).items()
                 if k not in {"commission_per_side", "slippage_ticks"}}
    assert unchanged == {k: v for k, v in asdict(FUTURES).items()
                         if k not in {"commission_per_side", "slippage_ticks"}}
    with pytest.raises(ValueError):
        stressed_costs(FUTURES, 0.5)


def test_cost_stress_reduces_contract_mode_pnl_by_the_exact_extra_cost() -> None:
    frame = _frame(WINNER)
    base = run_backtest(frame, _strategy(), _single_long(), FUTURES)
    stress = run_backtest(frame, _strategy(), _single_long(), stressed_costs(FUTURES, 2.0))
    assert base.trades[0].exit_reason == stress.trades[0].exit_reason == "target"
    # The target is placed relative to the filled entry, so entry slippage moves the
    # target instead of the profit. Extra cost on a target exit is therefore
    # 2 sides x $0.62 commission + 1 extra exit tick ($0.50) = $1.74.
    extra = (base.metrics["total_return"] - stress.metrics["total_return"]) * FUTURES.starting_equity
    assert extra == pytest.approx(1.74)
