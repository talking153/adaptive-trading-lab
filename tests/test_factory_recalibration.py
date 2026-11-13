"""Owner-approved changes after the phase 2 calibration: null-variance DSR, effective-N gate, daily states."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.factory.gates import evaluate_gates
from adaptive_trading_lab.factory.market_state import (MARKET_STATES, MarketStateConfig,
                                                       daily_market_states)
from adaptive_trading_lab.factory.stats import deflated_sharpe_ratio
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from adaptive_trading_lab.factory.walkforward import WalkForwardConfig, walk_forward
from factory_helpers import MARKET, ema_cross, momentum, research_frame

DATASET = f"{MARKET}:1h"


@pytest.fixture()
def store(tmp_path: Path):
    with FactoryStore(tmp_path / "factory.sqlite3") as value:
        yield value


# ------------------------------------------------------------------ A: null-variance DSR is the default
def test_default_dsr_ignores_the_cohort_spread() -> None:
    rng = np.random.default_rng(0)
    returns = rng.normal(0.003, 0.01, size=600)
    wide = [-0.5, 0.5, 0.2, -0.3]                        # a cohort with real winners and costly losers
    default = deflated_sharpe_ratio(returns, trial_count=200, trial_sharpes=wide)
    explicit = deflated_sharpe_ratio(returns, trial_count=200)
    legacy = deflated_sharpe_ratio(returns, trial_count=200, trial_sharpes=wide, null_variance_only=False)
    assert default.probability == explicit.probability > 0.95
    assert default.sharpe_variance == pytest.approx(1.0 / (default.effective_samples - 1.0))
    assert legacy.sharpe_variance > default.sharpe_variance and legacy.probability < 0.05


# ------------------------------------------------------------------ B: the effective count decides
def test_cohort_registration_reduces_only_the_trials_it_covers(store: FactoryStore) -> None:
    counter = TrialCounter(store)
    counter.record(DATASET, 1_000, "legacy_unclustered")
    counter.record(DATASET, 300, "search")
    assert counter.effective_count(DATASET) == counter.count(DATASET) == 1_300
    counter.register_cohort(DATASET, "cohort-1", covered_raw=300, effective=12)
    assert counter.count(DATASET) == 1_300                # the raw counter never changes
    assert counter.effective_count(DATASET) == 1_000 + 12 and counter.covered(DATASET) == 300
    counter.record(DATASET, 50, "search")
    counter.register_cohort(DATASET, "cohort-2", covered_raw=50, effective=50)
    assert counter.effective_count(DATASET) == 1_000 + 12 + 50
    assert counter.effective_count("OTHER:1h") == 0


def test_cohort_registration_cannot_be_abused(store: FactoryStore) -> None:
    counter = TrialCounter(store)
    counter.record(DATASET, 100, "search")
    with pytest.raises(ValueError, match="effective <= covered_raw"):
        counter.register_cohort(DATASET, "c", covered_raw=10, effective=11)
    with pytest.raises(ValueError):
        counter.register_cohort(DATASET, "c", covered_raw=10, effective=0)
    with pytest.raises(ValueError, match="more raw trials"):
        counter.register_cohort(DATASET, "c", covered_raw=101, effective=1)   # legacy cannot be shrunk away
    counter.register_cohort(DATASET, "c", covered_raw=60, effective=5)
    with pytest.raises(sqlite3.IntegrityError):
        counter.register_cohort(DATASET, "c", covered_raw=10, effective=5)    # same cohort twice
    with pytest.raises(ValueError, match="more raw trials"):
        counter.register_cohort(DATASET, "d", covered_raw=41, effective=1)    # only 40 remain uncovered
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        store.connection.execute("DELETE FROM trial_cohorts")
    assert counter.effective_count(DATASET) == 45


def test_gate_is_decided_by_the_effective_count_and_reports_the_raw_one() -> None:
    rng = np.random.default_rng(1)
    trades = 600
    returns = 0.002 + rng.normal(0, 0.01, size=trades)
    day = np.arange(trades)
    regimes = [MARKET_STATES[i % 4] for i in range(trades)]
    result = evaluate_gates(returns, day, regimes, returns.copy(), extra_cost_per_trade=0.0002,
                            trial_count=20, raw_trial_count=10**9)
    assert result.dsr.trial_count == 20 and result.dsr_raw.trial_count == 10**9
    assert result.checks["dsr"] and result.dsr.probability >= 0.95 > result.dsr_raw.probability
    assert result.passed
    same = evaluate_gates(returns, day, regimes, returns.copy(), extra_cost_per_trade=0.0002, trial_count=20)
    assert same.dsr_raw is same.dsr


# ------------------------------------------------------------------ C: daily market states
def _hourly(days: int, seed: int = 3) -> pd.DataFrame:
    return synthetic_regime_data(days * 24, seed=seed)


def test_every_bar_of_a_day_shares_one_state_and_all_four_states_occur() -> None:
    frame = _hourly(400)
    states = daily_market_states(frame)
    day = frame["timestamp"].dt.floor("D")
    assert (states.groupby(day).nunique() == 1).all()
    known = states[states != "unknown"]
    assert set(known) == set(MARKET_STATES)
    assert (known.value_counts(normalize=True) > 0.05).all()
    # Warm-up: trend (20) + volatility (10) + median (40) days, each shifted by one day.
    assert (states.iloc[: 24 * 40] == "unknown").all() and len(known) > 24 * 300


def test_market_state_of_a_day_ignores_that_day_and_everything_after() -> None:
    frame = _hourly(300)
    cutoff = 24 * 200                                    # first bar of day 200
    changed = frame.copy()
    factor = np.random.default_rng(5).uniform(0.5, 2.0, size=len(frame) - cutoff)
    for column in ("open", "high", "low", "close"):
        changed.loc[cutoff:, column] = changed.loc[cutoff:, column].to_numpy() * factor
    first, second = daily_market_states(frame), daily_market_states(changed)
    # Day 200 itself is rewritten, yet its label is unchanged: it depends on days 0..199 only.
    pd.testing.assert_series_equal(first.iloc[: cutoff + 24], second.iloc[: cutoff + 24])


def test_market_state_definition() -> None:
    frame = _hourly(200)
    states = daily_market_states(frame, MarketStateConfig(trend_days=5, volatility_days=3, median_days=20,
                                                          min_median_days=5))
    close = frame["close"].groupby(frame["timestamp"].dt.floor("D")).last()
    returns = np.log(close).diff()
    day = 120
    trend = returns.iloc[day - 5:day].sum()
    volatility = returns.rolling(3).std()
    high = volatility.iloc[day - 1] > volatility.iloc[day - 21:day - 1].median()
    expected = ("up" if trend >= 0 else "down") + ("_high_vol" if high else "_low_vol")
    assert states.iloc[day * 24] == expected
    with pytest.raises(ValueError):
        MarketStateConfig(volatility_days=1)
    with pytest.raises(ValueError):
        MarketStateConfig(median_days=10, min_median_days=20)


def test_day_offset_moves_the_day_boundary() -> None:
    frame = _hourly(200)
    shifted = daily_market_states(frame, MarketStateConfig(day_offset="6h"))
    boundary = (frame["timestamp"] - pd.Timedelta("6h")).dt.floor("D")
    assert (shifted.groupby(boundary).nunique() == 1).all()
    assert (shifted.groupby(frame["timestamp"].dt.floor("D")).nunique() > 1).any()


def test_walk_forward_uses_daily_states_by_default_and_can_use_the_legacy_model(store: FactoryStore) -> None:
    data = research_frame(store)
    base = dict(train_bars=1_200, test_bars=480, warmup_bars=300, min_train_trades=5, min_trades_per_regime=5)
    candidates = (ema_cross(8, 32), momentum(6, 0.5))
    daily = walk_forward(data, candidates, BacktestConfig(), TrialCounter(store), WalkForwardConfig(**base))
    legacy = walk_forward(data, candidates, BacktestConfig(), TrialCounter(store),
                          WalkForwardConfig(**base, regime_model="bar_signal"))
    assert WalkForwardConfig(**base).regime_model == "daily_state"
    assert set(daily.oos_regimes) <= {*MARKET_STATES, "unknown"}
    assert set(daily.regime_gate.regimes) == set(MARKET_STATES)
    assert not set(legacy.oos_regimes) & set(MARKET_STATES)
    np.testing.assert_array_equal(daily.oos_returns, legacy.oos_returns)   # only the labels differ
    with pytest.raises(ValueError, match="regime_model"):
        WalkForwardConfig(**base, regime_model="other")


def test_market_state_follows_the_trading_session_when_the_frame_has_one() -> None:
    """A 19:00 ET Globex bar belongs to the NEXT session; with session dates it takes that session's state."""
    from intraday_helpers import CALENDAR
    frame = _hourly(200)
    with_sessions = pd.concat([frame, CALENDAR.annotate(frame["timestamp"]).reset_index(drop=True)], axis=1)
    by_session, by_utc = daily_market_states(with_sessions), daily_market_states(frame)
    assert (by_session.groupby(with_sessions["session_date"]).nunique() == 1).all()
    local = frame["timestamp"].dt.tz_convert("America/New_York")
    evening, morning = local.dt.hour == 19, local.dt.hour == 10
    # Evening bar on calendar day d (session d+1) vs the 10:00 bar of calendar day d+1 (also session d+1).
    next_day = (local.dt.normalize() + pd.Timedelta(days=1)).dt.date
    morning_state = pd.Series(by_session[morning].to_numpy(), index=local[morning].dt.date.to_numpy())
    pairs = [(state, morning_state.get(day)) for state, day in zip(by_session[evening], next_day[evening])
             if day in morning_state.index and state != "unknown"]
    assert len(pairs) > 100 and all(state == following for state, following in pairs)
    # Keyed by UTC day instead, the evening bar would share calendar day d's state.
    assert (by_utc != by_session).any()
