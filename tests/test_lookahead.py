import pandas as pd

from adaptive_trading_lab.compiler import compile_strategy
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.dsl import IndicatorSpec, Rule, StrategySpec


def test_future_price_changes_do_not_change_past_signals() -> None:
    original = synthetic_regime_data(600, seed=11)
    modified = original.copy()
    cutoff = 450
    modified.loc[cutoff + 1 :, ["open", "high", "low", "close"]] *= 4.0

    fast = IndicatorSpec("ema", 10)
    slow = IndicatorSpec("ema", 40)
    strategy = StrategySpec(
        name="lookahead_test",
        family="test",
        long_entry_all=(Rule(fast, "cross_above", slow),),
        short_entry_all=(Rule(fast, "cross_below", slow),),
    )
    first = compile_strategy(strategy, original)
    second = compile_strategy(strategy, modified)

    pd.testing.assert_series_equal(
        first.long_entry.iloc[: cutoff + 1],
        second.long_entry.iloc[: cutoff + 1],
    )
    pd.testing.assert_series_equal(
        first.short_entry.iloc[: cutoff + 1],
        second.short_entry.iloc[: cutoff + 1],
    )

