"""Look-ahead guards for every indicator, the regime classifier and the engines.

Method: rewrite all prices and volumes after a cutoff bar. Anything computed
for bars at or before the cutoff must be bit-identical.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig, prepare_market, run_backtest
from adaptive_trading_lab.compiler import compile_strategy
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.dsl import SUPPORTED_INDICATORS, IndicatorSpec
from adaptive_trading_lab.factory.evaluation import evaluate_window
from adaptive_trading_lab.factory.holdout import research_view
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from adaptive_trading_lab.fast import fast_backtest_trades
from adaptive_trading_lab.indicators import IndicatorCache
from adaptive_trading_lab.regime import classify_regimes
from adaptive_trading_lab.search import generate_candidates
from factory_helpers import MARKET, ema_cross, make_registry, momentum

CUTOFF = 900


def _pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    original = synthetic_regime_data(1_400, seed=21)
    changed = original.copy()
    rng = np.random.default_rng(99)
    factor = rng.uniform(0.3, 3.0, size=len(changed) - CUTOFF - 1)
    for column in ("open", "high", "low", "close"):
        changed.loc[CUTOFF + 1:, column] = changed.loc[CUTOFF + 1:, column].to_numpy() * factor
    changed.loc[CUTOFF + 1:, "volume"] *= 7.0
    return original, changed


@pytest.mark.parametrize("kind", sorted(SUPPORTED_INDICATORS))
def test_indicator_values_do_not_depend_on_future_bars(kind: str) -> None:
    original, changed = _pair()
    spec = IndicatorSpec(kind) if kind == "price" else IndicatorSpec(kind, 20, multiplier=1.5)
    first = IndicatorCache(original).get(spec).iloc[: CUTOFF + 1]
    second = IndicatorCache(changed).get(spec).iloc[: CUTOFF + 1]
    pd.testing.assert_series_equal(first, second)
    assert first.notna().sum() > 100, "the indicator must actually produce values before the cutoff"


def test_every_supported_indicator_is_covered_by_the_parametrized_test() -> None:
    # A new indicator kind is covered automatically; this fails only if the set becomes empty.
    assert len(SUPPORTED_INDICATORS) >= 21


def test_regime_labels_do_not_depend_on_future_bars() -> None:
    original, changed = _pair()
    pd.testing.assert_series_equal(classify_regimes(original).iloc[: CUTOFF + 1],
                                   classify_regimes(changed).iloc[: CUTOFF + 1])


def test_catalog_signals_from_every_family_are_causal() -> None:
    original, changed = _pair()
    seen: set[str] = set()
    for strategy in generate_candidates():
        if strategy.family in seen:
            continue
        seen.add(strategy.family)
        first, second = compile_strategy(strategy, original), compile_strategy(strategy, changed)
        for name in ("long_entry", "short_entry", "atr"):
            pd.testing.assert_series_equal(getattr(first, name).iloc[: CUTOFF + 1],
                                           getattr(second, name).iloc[: CUTOFF + 1])
        if len(seen) == 7:
            break
    assert len(seen) == 7


def test_trades_closed_before_the_cutoff_are_identical_in_both_engines() -> None:
    original, changed = _pair()
    costs = BacktestConfig()
    for strategy in (ema_cross(), momentum()):
        closed = []
        for frame in (original, changed):
            compiled = compile_strategy(strategy, frame)
            ledger = [t for t in run_backtest(frame, strategy, compiled, costs).trades if t.exit_index <= CUTOFF]
            returns, _, exits = fast_backtest_trades(prepare_market(frame), strategy, compiled, costs)
            np.testing.assert_allclose(returns[exits <= CUTOFF], [t.net_return for t in ledger], rtol=1e-12)
            closed.append([(t.entry_index, t.exit_index, t.net_return, t.exit_reason) for t in ledger])
        assert closed[0] == closed[1] and len(closed[0]) > 5


def test_window_evaluation_ignores_everything_after_its_end(tmp_path: Path) -> None:
    original, changed = _pair()
    results = []
    for index, frame in enumerate((original, changed)):
        with FactoryStore(tmp_path / f"{index}.sqlite3") as store:
            view = research_view(frame, MARKET, "1h", make_registry(), store)
            session = TrialCounter(store).session(view.dataset_id, "lookahead_test")
            results.append(evaluate_window(view, ema_cross(), 300, CUTOFF + 1, BacktestConfig(), session,
                                           warmup_bars=300))
    assert results[0].trades > 3
    np.testing.assert_array_equal(results[0].returns, results[1].returns)
    np.testing.assert_array_equal(results[0].exit_index, results[1].exit_index)
