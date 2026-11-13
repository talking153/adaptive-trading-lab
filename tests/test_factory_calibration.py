from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.factory.calibration import (SELECTION_VARIANTS, SYNTHETIC_MARKET, SelectionScenario,
                                                      StreamScenario, catalog_effective_trials,
                                                      known_strategies, known_strategy_checks,
                                                      pipeline_candidates, planted_breakout_frame,
                                                      planted_breakout_pipeline, power_table, regime_path,
                                                      selection_experiment, synthetic_stream)
from adaptive_trading_lab.factory.gates import GATE_ORDER, GateConfig, evaluate_gates
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from adaptive_trading_lab.factory.walkforward import WalkForwardConfig
from adaptive_trading_lab.regime import REGIMES
from factory_helpers import research_frame


# ------------------------------------------------------------------ gates
def _perfect(trades: int = 400, days: int = 400):
    rng = np.random.default_rng(0)
    returns = 0.004 + rng.normal(0, 0.004, size=trades)
    day = np.arange(trades) % days
    regimes = [REGIMES[i % 4] for i in range(trades)]
    return returns, day, regimes, np.bincount(day, weights=returns, minlength=days)


def _failed(**change) -> set[str]:
    returns, day, regimes, daily = _perfect()
    arguments = {"trade_returns": returns, "trade_period": day, "regimes": regimes, "period_returns": daily,
                 "extra_cost_per_trade": 0.0005, "trial_count": 100, **change}
    result = evaluate_gates(arguments.pop("trade_returns"), arguments.pop("trade_period"),
                            arguments.pop("regimes"), arguments.pop("period_returns"), **arguments)
    return {name for name, ok in result.checks.items() if not ok}


def test_a_clean_strong_strategy_passes_every_gate() -> None:
    result = evaluate_gates(*_perfect(), extra_cost_per_trade=0.0005, trial_count=100)
    assert result.passed and result.first_failure is None and set(result.checks) == set(GATE_ORDER)


def test_each_gate_can_fail_on_its_own() -> None:
    returns, day, regimes, daily = _perfect()
    assert _failed() == set()
    assert _failed(extra_cost_per_trade=0.01) == {"cost_stress"}
    assert _failed(config=GateConfig(minimum_trades=1_000)) == {"sample_size"}
    assert _failed(regimes=[REGIMES[i % 3] for i in range(400)]) == {"regime_coverage", "regime_consistency"}
    weak = daily * 0.02 + np.random.default_rng(1).normal(0, 0.01, 400)
    assert "dsr" in _failed(trial_count=10**12, period_returns=weak)
    spiky = returns.copy()
    spiky[:5] = 2.0
    assert "profit_not_concentrated" in _failed(trade_returns=spiky)
    late = np.where(day < 250, -np.abs(returns), returns * 4)
    assert "period_stability" in _failed(trade_returns=late)
    with pytest.raises(ValueError):
        evaluate_gates(returns, day[:-1], regimes, daily, extra_cost_per_trade=0.0, trial_count=1)
    with pytest.raises(ValueError):
        evaluate_gates(returns, day, regimes, daily, extra_cost_per_trade=-1.0, trial_count=1)


# ------------------------------------------------------------------ synthetic strategies
def test_synthetic_stream_has_the_requested_edge_and_shape() -> None:
    rng = np.random.default_rng(3)
    scenario = StreamScenario(days=670, trades=20_000, edge=0.1)
    returns, day, regimes, daily = synthetic_stream(scenario, rng)
    assert returns.mean() / returns.std() == pytest.approx(0.1, abs=0.02)
    assert len(daily) == 670 and daily.sum() == pytest.approx(returns.sum())
    assert set(regimes) == set(REGIMES) and (np.diff(day) >= 0).all()
    assert StreamScenario(days=365, trades=100, edge=0.2).annual_sharpe == pytest.approx(2.0)


def test_regime_specific_edge_lives_in_two_regimes_only() -> None:
    rng = np.random.default_rng(4)
    returns, _, regimes, _ = synthetic_stream(StreamScenario(670, 40_000, 0.1, regime_specific=True), rng)
    labels = np.asarray(regimes)
    means = {name: returns[labels == name].mean() / 0.01 for name in REGIMES}
    assert means[REGIMES[0]] == pytest.approx(0.2, abs=0.04) and means[REGIMES[1]] == pytest.approx(0.2, abs=0.04)
    assert abs(means[REGIMES[2]]) < 0.04 and abs(means[REGIMES[3]]) < 0.04


def test_regime_path_is_persistent_and_visits_every_regime() -> None:
    path = regime_path(5_000, np.random.default_rng(5))
    assert set(path) == {0, 1, 2, 3} and 0.02 < (np.diff(path) != 0).mean() < 0.09


def test_power_table_separates_real_edges_from_controls() -> None:
    scenarios = [StreamScenario(670, 400, 0.0), StreamScenario(670, 400, 0.3)]
    rows = power_table(scenarios, [1, 1_000], repetitions=60, seed=1)
    table = {(row["edge_per_trade"], row["trial_count"]): row for row in rows}
    assert table[(0.0, 1)]["pass_rate"] <= 0.1 and table[(0.0, 1_000)]["pass_rate"] == 0.0
    assert table[(0.3, 1)]["pass_rate"] > 0.8
    assert table[(0.3, 1_000)]["pass_rate"] <= table[(0.3, 1)]["pass_rate"]
    assert table[(0.3, 1)]["true_annual_sharpe"] == pytest.approx(0.3 * np.sqrt(400 * 365 / 670), abs=0.01)
    assert set(table[(0.0, 1)]["gate_pass_rate"]) == set(GATE_ORDER)
    assert table[(0.3, 1)]["pass_rate_without_regime_gates"] >= table[(0.3, 1)]["pass_rate"]
    assert power_table(scenarios, [1, 1_000], repetitions=60, seed=1) == rows   # reproducible from its seed


def test_selection_without_deflation_is_fooled_and_raw_n_is_not() -> None:
    result = selection_experiment(SelectionScenario(100, 100, 0.0, days=400), repetitions=40, seed=2)
    assert result["measures"] == "family_wise_false_positive_rate"
    assert set(result["pass_rate"]) == set(SELECTION_VARIANTS)
    assert result["pass_rate"]["no_deflation"] > 0.5
    assert result["pass_rate"]["raw_n"] <= 0.15 and result["pass_rate"]["raw_n_null_variance"] <= 0.15
    assert result["mean_effective_n"]["threshold"] == 100.0


def test_selection_with_a_planted_edge_measures_power() -> None:
    result = selection_experiment(SelectionScenario(100, 10, 0.9, days=400, planted_sharpe_annual=4.0),
                                  repetitions=30, seed=3)
    rates = result["pass_rate"]
    assert result["measures"] == "power" and result["mean_effective_n"]["threshold"] == 10.0
    assert rates["effective_n_threshold"] >= rates["raw_n"]
    assert rates["raw_n_null_variance"] >= rates["raw_n"]
    assert rates["effective_n_threshold_null_variance"] > 0.5


# ------------------------------------------------------------------ end to end
def test_planted_breakout_frame_is_identical_noise_with_and_without_the_edge() -> None:
    flat = planted_breakout_frame(2_000, 7, drift_per_bar=0.0)
    planted = planted_breakout_frame(2_000, 7, drift_per_bar=0.002)
    assert len(flat) == len(planted) == 2_000
    np.testing.assert_allclose(flat["close"].iloc[:24], planted["close"].iloc[:24])   # no breakout yet
    assert not np.allclose(flat["close"].iloc[-1], planted["close"].iloc[-1])
    again = planted_breakout_frame(2_000, 7, drift_per_bar=0.002)
    np.testing.assert_array_equal(planted["close"], again["close"])


def test_pipeline_candidates_mix_the_planted_family_with_decoys() -> None:
    candidates = pipeline_candidates()
    families = {spec.family for spec in candidates}
    assert families == {"planted_breakout", "ema_rsi_trend", "bollinger_mean_reversion", "momentum_trend",
                        "vwap_reversion"}
    assert sum(spec.family == "planted_breakout" for spec in candidates) == 12
    assert len({spec.name for spec in candidates}) == len(candidates) == 44
    assert all(spec.max_holding_bars <= 23 for spec in candidates)
    assert pipeline_candidates() == candidates


def test_pipeline_finds_a_strong_planted_edge_and_reports_a_funnel(tmp_path: Path) -> None:
    config = WalkForwardConfig(train_bars=2_000, test_bars=1_000, warmup_bars=300)
    strong = planted_breakout_pipeline(drift_per_bar=0.004, seed=11, directory=tmp_path, bars=7_100, config=config)
    assert strong["dataset"] == f"{SYNTHETIC_MARKET}:1h"
    # Trend-following decoys also profit from a breakout drift, so they may win a fold.
    assert strong["planted_family_selection_share"] >= 0.6 and strong["oos_total_return"] > 0
    assert strong["pbo"] < 0.1 and strong["oos_daily_sharpe"] > 0.3
    # The effective count decides; the raw count and the old cohort-variance DSR are reported beside it.
    assert strong["dsr_effective"] > 0.95 and strong["checks"]["dsr"]
    assert strong["dsr_effective"] >= strong["dsr_raw"] >= strong["dsr_raw_cohort_variance"]
    assert strong["dsr_raw_cohort_variance"] < 0.95        # the pre-calibration default missed this edge
    funnel = strong["funnel"]
    assert funnel["candidates"] == 44 and funnel["folds"] == 5 == funnel["folds_with_selection"]
    # 5 folds x 44 training runs + 5 test runs + 44 cohort-matrix runs, all covered by one cohort.
    assert strong["raw_trials"] == 5 * 44 + 5 + 44
    assert strong["effective_trials"] == strong["cohort_clusters"] and 1 <= strong["cohort_clusters"] <= 44
    control = planted_breakout_pipeline(drift_per_bar=0.0, seed=11, directory=tmp_path, bars=7_100, config=config)
    assert not control["passed"] and control["oos_total_return"] < strong["oos_total_return"]
    assert control["dsr_effective"] < 0.5 and not control["checks"]["dsr"]


# ------------------------------------------------------------------ real-data helpers, on synthetic data
def test_known_strategies_are_fixed_and_run_in_every_fold(tmp_path: Path) -> None:
    assert [spec.name for spec in known_strategies()] == [
        "planted_breakout_24_2_3_23", "known_ema_20_100_trend", "known_bollinger_20_2_reversion"]
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        data = research_frame(store)
        config = WalkForwardConfig(train_bars=1_200, test_bars=480, warmup_bars=300, min_train_trades=0,
                                   require_positive_training=False)
        rows = known_strategy_checks(data, store, BacktestConfig(), config)
        assert len(rows) == 3 and all(row["folds"] >= 4 and row["oos_trades"] > 0 for row in rows)
        assert all(row["raw_trials"] > 0 and set(row["checks"]) == set(GATE_ORDER) for row in rows)
        assert TrialCounter(store).count(data.dataset_id) == rows[-1]["raw_trials"]


def test_catalog_effective_trials_counts_its_own_backtests(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        data = research_frame(store)
        result = catalog_effective_trials(data, store, BacktestConfig(), sample=40, seed=1)
        assert TrialCounter(store).breakdown(data.dataset_id) == {"catalog_effective_trials": 40}
        counts = [result["threshold"][level]["effective_trials"] for level in ("0.3", "0.5", "0.7")]
        assert counts == sorted(counts) and 1 <= counts[0] and counts[-1] <= 40
        assert 0.0 <= result["pbo"] <= 1.0 and sum(result["families"].values()) == 40


def test_calibration_protocol_runs_end_to_end_without_market_data(tmp_path: Path) -> None:
    """Smoke test of the fixed phase-2 protocol at tiny sizes (it had no test of its own)."""
    from adaptive_trading_lab.factory.calibration_run import DRIFTS, run_calibration
    with FactoryStore(tmp_path / "c.sqlite3") as store:
        result = run_calibration(store, None, {}, repetitions=4, seed=1, pipeline_seeds=1)
    assert len(result["planted_breakout_pipeline"]) == len(DRIFTS)
    assert result["real_exhausted_data"]["known_strategies"] == []          # no real data was touched
    assert {"power_table", "selection", "trial_budget", "summary"} <= set(result)
    assert all(0.0 <= row["pass_rate"] <= 1.0 for row in result["power_table"])
