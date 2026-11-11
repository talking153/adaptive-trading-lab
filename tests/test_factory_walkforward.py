from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.factory.holdout import research_view
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from adaptive_trading_lab.factory.walkforward import (WalkForwardConfig, build_folds, regime_gate,
                                                      walk_forward)
from adaptive_trading_lab.regime import REGIMES
from factory_helpers import MARKET, ema_cross, make_registry, market_data, momentum, research_frame

COSTS = BacktestConfig()
CONFIG = WalkForwardConfig(train_bars=1_200, test_bars=480, purge_bars=24, warmup_bars=300,
                           min_train_trades=5, min_trades_per_regime=5)
CANDIDATES = (ema_cross(8, 32), ema_cross(5, 20), momentum(6, 0.5), momentum(12, 1.0))


@pytest.fixture()
def store(tmp_path: Path):
    with FactoryStore(tmp_path / "factory.sqlite3") as value:
        yield value


def test_folds_have_disjoint_contiguous_tests_and_a_purge_gap() -> None:
    folds = build_folds(3_624, CONFIG)
    assert len(folds) == 5
    for fold in folds:
        assert fold.test_start - fold.train_end == CONFIG.purge_bars
        assert fold.train_end - fold.train_start == CONFIG.train_bars
    for earlier, later in zip(folds, folds[1:]):
        assert later.test_start == earlier.test_end          # no gap, no overlap
    assert folds[-1].test_end <= 3_624 and build_folds(1_000, CONFIG) == ()


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        WalkForwardConfig(train_bars=0, test_bars=10)
    with pytest.raises(ValueError, match="only 4 regimes"):
        WalkForwardConfig(train_bars=10, test_bars=10, min_regimes=5)
    with pytest.raises(ValueError):
        WalkForwardConfig(train_bars=10, test_bars=10, min_positive_regime_fraction=0.0)


def _trades(spec: dict[str, tuple[int, float]]) -> tuple[np.ndarray, list[str]]:
    returns, labels = [], []
    for regime, (count, value) in spec.items():
        returns += [value] * count
        labels += [regime] * count
    return np.asarray(returns), labels


def test_regime_gate_requires_four_covered_regimes() -> None:
    config = WalkForwardConfig(train_bars=10, test_bars=10, min_trades_per_regime=20)
    full = {regime: (25, 0.01) for regime in REGIMES}
    gate = regime_gate(*_trades(full), config)
    assert gate.covered == 4 and gate.positive == 4 and gate.coverage_pass and gate.consistency_pass
    thin = {**full, "range_low_vol": (19, 0.01)}             # one regime below the sample minimum
    gate = regime_gate(*_trades(thin), config)
    assert gate.covered == 3 and not gate.coverage_pass and not gate.consistency_pass
    # Trades in an unclassified regime are never evidence of coverage.
    gate = regime_gate(*_trades({**{r: (25, 0.01) for r in REGIMES[:3]}, "unknown": (500, 0.01)}), config)
    assert gate.covered == 3 and not gate.coverage_pass


def test_regime_gate_consistency_threshold() -> None:
    config = WalkForwardConfig(train_bars=10, test_bars=10, min_trades_per_regime=20)
    one_bad = {**{regime: (25, 0.01) for regime in REGIMES}, "trend_down": (25, -0.01)}
    gate = regime_gate(*_trades(one_bad), config)
    assert gate.positive == 3 and gate.consistency_pass      # 3 of 4 = 0.75
    two_bad = {**one_bad, "range_high_vol": (25, -0.002)}
    gate = regime_gate(*_trades(two_bad), config)
    assert gate.positive == 2 and gate.coverage_pass and not gate.consistency_pass
    strict = WalkForwardConfig(train_bars=10, test_bars=10, min_positive_regime_fraction=1.0)
    assert not regime_gate(*_trades(one_bad), strict).consistency_pass
    with pytest.raises(ValueError):
        regime_gate(np.array([0.1, 0.2]), ["trend_up"], config)


def test_walk_forward_counts_every_backtest_and_reports_a_funnel(store: FactoryStore) -> None:
    data, counter = research_frame(store), TrialCounter(store)
    report = walk_forward(data, CANDIDATES, COSTS, counter, CONFIG)
    folds = len(build_folds(len(data.frame), CONFIG))
    selected = sum(fold.selected is not None for fold in report.folds)
    assert folds == len(report.folds) >= 4
    assert report.trials_recorded == folds * len(CANDIDATES) + selected == counter.count(data.dataset_id)
    assert counter.breakdown(data.dataset_id) == {"walk_forward_test": selected,
                                                   "walk_forward_train": folds * len(CANDIDATES)}
    assert report.funnel["candidates"] == 4 and report.funnel["oos_trades"] == len(report.oos_returns)
    assert len(report.oos_regimes) == len(report.oos_returns) == len(report.oos_exit_ns)
    assert set(report.checks) == {"enough_folds", "oos_expectancy_positive", "regime_coverage",
                                  "regime_consistency"}
    assert report.passed == all(report.checks.values())
    days = report.folds[-1].fold.test_end - report.folds[0].fold.test_start
    assert abs(len(report.daily_returns) - days / 24) <= 1
    np.testing.assert_allclose(np.prod(1 + report.daily_returns), np.prod(1 + report.oos_returns))


def test_out_of_sample_trades_never_touch_training_or_purge_bars(store: FactoryStore) -> None:
    data = research_frame(store)
    report = walk_forward(data, CANDIDATES, COSTS, TrialCounter(store), CONFIG)
    stamps = data.frame["timestamp"].astype("int64").to_numpy()
    first_test = stamps[report.folds[0].fold.test_start]
    assert len(report.oos_exit_ns) > 0 and report.oos_exit_ns.min() >= first_test
    assert (np.diff(report.oos_exit_ns) >= 0).all()          # folds are chronological and flat between


def test_walk_forward_is_causal_future_data_cannot_change_earlier_folds(store: FactoryStore, tmp_path: Path) -> None:
    original = market_data()
    folds = build_folds(len(research_frame(store).frame), CONFIG)
    cutoff = folds[1].test_end                                # everything after fold 2 is rewritten
    changed = original.copy()
    changed.loc[cutoff:, ["open", "high", "low", "close"]] *= 3.0
    reports = []
    for index, frame in enumerate((original, changed)):
        with FactoryStore(tmp_path / f"causal-{index}.sqlite3") as other:
            view = research_view(frame, MARKET, "1h", make_registry(), other)
            reports.append(walk_forward(view, CANDIDATES, COSTS, TrialCounter(other), CONFIG))
    for first, second in zip(reports[0].folds[:2], reports[1].folds[:2]):
        assert first == second
    early = [report.oos_returns[report.oos_exit_ns < int(original["timestamp"].iloc[cutoff].value)]
             for report in reports]
    np.testing.assert_array_equal(early[0], early[1])


def test_fold_without_an_eligible_training_candidate_stays_flat(store: FactoryStore) -> None:
    data = research_frame(store)
    strict = WalkForwardConfig(train_bars=1_200, test_bars=480, warmup_bars=300, min_train_trades=10_000)
    report = walk_forward(data, CANDIDATES, COSTS, TrialCounter(store), strict)
    assert all(fold.selected is None and fold.test_trades == 0 for fold in report.folds)
    assert len(report.oos_returns) == 0 and not report.passed
    assert report.funnel["folds_with_selection"] == 0
    assert (report.daily_returns == 0).all()


def test_walk_forward_refuses_unguarded_or_insufficient_data(store: FactoryStore) -> None:
    data, counter = research_frame(store), TrialCounter(store)
    with pytest.raises(TypeError, match="ResearchFrame"):
        walk_forward(data.frame, CANDIDATES, COSTS, counter, CONFIG)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="candidate"):
        walk_forward(data, (), COSTS, counter, CONFIG)
    with pytest.raises(ValueError, match="Not enough"):
        walk_forward(data, CANDIDATES, COSTS, counter, WalkForwardConfig(train_bars=10**6, test_bars=10))
    assert counter.count(data.dataset_id) == 0


def test_research_frame_used_by_walk_forward_contains_no_locked_bar(store: FactoryStore) -> None:
    data = research_frame(store)
    assert data.frame["timestamp"].max() < pd.Timestamp("2022-06-01T00:00:00Z")
