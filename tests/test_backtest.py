import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig, prepare_market, run_backtest
from adaptive_trading_lab.compiler import CompiledStrategy
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec
from adaptive_trading_lab.fast import fast_backtest_metrics


def _frame(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=len(rows), freq="h", tz="UTC"),
            "open": [row[0] for row in rows],
            "high": [row[1] for row in rows],
            "low": [row[2] for row in rows],
            "close": [row[3] for row in rows],
            "volume": [1_000.0] * len(rows),
        }
    )


def _strategy() -> StrategySpec:
    return StrategySpec(
        name="test",
        family="test",
        long_entry_all=(Rule(IndicatorSpec("price"), "gt", 0.0),),
        stop_atr=1.0,
        target_atr=1.0,
        max_holding_bars=10,
    )


def test_signal_executes_on_next_bar_open() -> None:
    frame = _frame([(100, 101, 99, 100), (110, 111, 109, 110), (110, 120, 109, 119)])
    compiled = CompiledStrategy(
        long_entry=pd.Series([True, False, False]),
        short_entry=pd.Series([False, False, False]),
        atr=pd.Series([5.0, 5.0, 5.0]),
    )
    result = run_backtest(frame, _strategy(), compiled, BacktestConfig(fee_bps=0, slippage_bps=0))
    assert result.trades[0].entry_index == 1
    assert result.trades[0].entry_price == 110.0


def test_stop_wins_when_stop_and_target_touch_same_bar() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 106, 94, 100), (100, 101, 99, 100)])
    compiled = CompiledStrategy(
        long_entry=pd.Series([True, False, False]),
        short_entry=pd.Series([False, False, False]),
        atr=pd.Series([5.0, 5.0, 5.0]),
    )
    result = run_backtest(frame, _strategy(), compiled, BacktestConfig(fee_bps=0, slippage_bps=0))
    assert result.trades[0].exit_reason == "stop"
    assert result.trades[0].net_return == pytest.approx(-0.05)


def test_costs_reduce_returns() -> None:
    frame = _frame([(100, 101, 99, 100), (100, 101, 99, 100), (100, 111, 99, 110)])
    compiled = CompiledStrategy(
        long_entry=pd.Series([True, False, False]),
        short_entry=pd.Series([False, False, False]),
        atr=pd.Series([20.0, 20.0, 20.0]),
    )
    free = run_backtest(frame, _strategy(), compiled, BacktestConfig(fee_bps=0, slippage_bps=0))
    costly = run_backtest(frame, _strategy(), compiled, BacktestConfig(fee_bps=10, slippage_bps=10))
    assert costly.metrics["total_return"] < free.metrics["total_return"]


def test_fast_kernel_matches_reference_metrics() -> None:
    frame = _frame(
        [
            (100, 101, 99, 100),
            (100, 104, 98, 103),
            (103, 108, 102, 107),
            (107, 108, 101, 102),
            (102, 103, 95, 96),
        ]
    )
    compiled = CompiledStrategy(
        long_entry=pd.Series([True, False, False, False, False]),
        short_entry=pd.Series([False, False, True, False, False]),
        atr=pd.Series([3.0, 3.0, 3.0, 3.0, 3.0]),
    )
    config = BacktestConfig(fee_bps=5, slippage_bps=2)
    reference = run_backtest(frame, _strategy(), compiled, config)
    fast = fast_backtest_metrics(prepare_market(frame), _strategy(), compiled, config)
    for key, value in reference.metrics.items():
        assert fast[key] == pytest.approx(value)


def test_intraday_limit_closes_trade_after_24_hours_even_with_large_bar_limit() -> None:
    frame = _frame([(100, 101, 99, 100)] * 26 + [(100, 121, 99, 120)])
    compiled = CompiledStrategy(
        long_entry=pd.Series([True] + [False] * 26),
        short_entry=pd.Series([False] * 27),
        atr=pd.Series([5.0] * 27),
    )
    strategy = StrategySpec(
        name="intraday",
        family="test",
        long_entry_all=(Rule(IndicatorSpec("price"), "gt", 0.0),),
        stop_atr=10.0,
        target_atr=10.0,
        max_holding_bars=100,
        max_holding_minutes=1_440,
    )

    result = run_backtest(frame, strategy, compiled, BacktestConfig(fee_bps=0))

    assert result.trades[0].exit_reason == "time"
    assert result.trades[0].exit_index - result.trades[0].entry_index == 24
    fast = fast_backtest_metrics(
        prepare_market(frame), strategy, compiled, BacktestConfig(fee_bps=0)
    )
    assert fast["total_return"] == pytest.approx(result.metrics["total_return"])


def test_mnq_futures_cost_model_uses_dollars_per_point() -> None:
    from adaptive_trading_lab.instruments import MNQ

    frame = _frame([(20_000, 20_001, 19_999, 20_000), (20_000, 20_001, 19_999, 20_000), (20_000, 20_011, 19_999, 20_010)])
    compiled = CompiledStrategy(
        long_entry=pd.Series([True, False, False]),
        short_entry=pd.Series([False, False, False]),
        atr=pd.Series([20.0, 20.0, 20.0]),
    )
    config = MNQ.futures_backtest_config(
        starting_equity=10_000,
        commission_per_side=1.0,
        slippage_ticks=0.0,
    )

    reference = run_backtest(frame, _strategy(), compiled, config)
    fast = fast_backtest_metrics(prepare_market(frame), _strategy(), compiled, config)

    assert reference.trades[0].net_return == pytest.approx((10 * 2 - 2) / 10_000)
    assert fast["total_return"] == pytest.approx(reference.metrics["total_return"])
