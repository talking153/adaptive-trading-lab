from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.factory.bars import resample_bars
from adaptive_trading_lab.factory.engine2 import ExitSpec
from adaptive_trading_lab.factory.holdout import HoldoutError
from adaptive_trading_lab.factory.intraday import IntradaySpec, prepare
from adaptive_trading_lab.factory.robustness import (STAGES, RobustnessConfig, noisy_frame, robustness_funnel,
                                                     trade_monte_carlo)
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from intraday_helpers import CALENDAR, session_bars, session_frame

MNQ = BacktestConfig(starting_equity=50_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=2.0, contracts=1,
                     commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)
MES = BacktestConfig(starting_equity=50_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=5.0, contracts=1,
                     commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)
ORB = IntradaySpec("orb30", "opening_range_breakout", (("or_minutes", 30.0),), ExitSpec(stop_atr=3.0, breakeven_r=1.0))
FAST = RobustnessConfig(mc_runs=300, noise_runs=6, max_drawdown=0.2)


def test_trade_monte_carlo_separates_an_edge_from_a_lucky_sequence() -> None:
    rng = np.random.default_rng(0)
    edge = rng.normal(0.002, 0.004, size=300)
    result = trade_monte_carlo(edge, FAST)
    assert result.passed and result.outcomes == 300 and result.return_at_confidence > 0
    assert not trade_monte_carlo(rng.normal(0.0, 0.004, size=300), FAST).passed
    lucky = np.r_[np.full(5, 0.05), rng.normal(-0.0002, 0.004, size=295)]      # five fills make the result
    assert not trade_monte_carlo(lucky, RobustnessConfig(mc_runs=300, skip_probability=0.3)).passed
    wild = rng.normal(0.004, 0.04, size=300)                                 # profitable, but far too volatile
    result = trade_monte_carlo(wild, FAST)
    assert not result.passed and result.drawdown_at_confidence > FAST.max_drawdown
    assert trade_monte_carlo(edge[:10], FAST).detail == "fewer than 30 trades"
    with pytest.raises(ValueError):
        RobustnessConfig(confidence=1.0)


def test_noise_keeps_bars_valid_and_derived_frames_cannot_leave_the_research_data(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        sf = session_frame(store, days=20)
        noisy = noisy_frame(sf, 5.0, np.random.default_rng(1), CALENDAR)
        frame = noisy.frame
        assert len(frame) == len(sf.frame) and not np.allclose(frame["close"], sf.frame["close"])
        assert (frame["high"] >= frame[["open", "close"]].max(axis=1)).all()
        assert (frame["low"] <= frame[["open", "close"]].min(axis=1)).all()
        assert (abs(frame["close"] / sf.frame["close"] - 1) < 0.005).all()
        later = sf.data.frame.copy()
        later["timestamp"] += pd.Timedelta(days=30)                          # would reach past the research data
        with pytest.raises(HoldoutError, match="stay inside"):
            sf.data.derive(later)


def test_planted_edge_passes_every_stage_including_sibling_and_timeframe(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        bars = session_bars(days=120, drift_after_or=2.5)
        sf = session_frame(store, bars)
        fifteen = prepare(sf.data.derive(resample_bars(bars, "15min").drop(columns="bars"), timeframe="15m"), CALENDAR)
        cross = {"sibling:MES": (sf, MES), "timeframe:15m": (fifteen, MNQ)}
        counter = TrialCounter(store)
        report = robustness_funnel(sf, ORB, MNQ, counter, CALENDAR, start=0, end=len(sf.frame), cross=cross,
                                   config=FAST)
        assert report["passed"] and report["failed_at"] is None and report["stages_run"] == 4
        assert list(report["stages"]) == list(STAGES)
        assert report["stages"]["parameter_perturbation"]["outcomes"] == 4
        assert report["stages"]["price_noise"]["outcomes"] == 6
        assert "sibling:MES" in report["stages"]["cross_checks"]["detail"]
        # 1 base + 4 neighbours + 6 noise runs on this dataset; the cross checks are counted on theirs.
        assert report["trials"] == 11
        assert counter.count(sf.dataset_id) == 12 and counter.count(fifteen.dataset_id) == 1


def test_funnel_stops_at_the_first_failure_and_spends_no_more_trials(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        sf = session_frame(store, days=120, seed=5)                          # no edge planted
        counter = TrialCounter(store)
        report = robustness_funnel(sf, ORB, MNQ, counter, CALENDAR, start=0, end=len(sf.frame), config=FAST)
        assert not report["passed"] and report["failed_at"] == "trade_monte_carlo"
        assert report["stages_run"] == 1 and report["trials"] == counter.count(sf.dataset_id) == 1


def test_missing_cross_checks_fail_the_last_stage_instead_of_passing_silently(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        sf = session_frame(store, days=120, drift_after_or=2.5)
        report = robustness_funnel(sf, ORB, MNQ, TrialCounter(store), CALENDAR, start=0, end=len(sf.frame),
                                   config=FAST)
        assert not report["passed"] and report["failed_at"] == "cross_checks" and report["stages_run"] == 4
        assert "no sibling" in report["stages"]["cross_checks"]["detail"]
