import numpy as np

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.search import generate_candidates
from adaptive_trading_lab.validation import (
    WalkForwardConfig,
    build_windows,
    deflated_sharpe_probability,
    walk_forward_validate,
)


def test_windows_never_enter_locked_holdout() -> None:
    config = WalkForwardConfig(
        discovery_bars=200,
        validation_bars=80,
        test_bars=80,
        step_bars=80,
        holdout_bars=100,
        max_candidates=10,
        finalists_per_fold=3,
    )
    windows = build_windows(700, config)
    assert windows
    assert max(window.test_end for window in windows) <= 600


def test_holdout_changes_do_not_affect_walk_forward_results() -> None:
    frame = synthetic_regime_data(700, seed=19)
    changed = frame.copy()
    changed.loc[600:, ["open", "high", "low", "close"]] *= 3.0
    config = WalkForwardConfig(
        discovery_bars=200,
        validation_bars=80,
        test_bars=80,
        step_bars=80,
        holdout_bars=100,
        max_candidates=12,
        finalists_per_fold=3,
        min_discovery_trades=0,
    )
    candidate_factory = lambda: generate_candidates()
    original = walk_forward_validate(
        frame,
        search_config=BacktestConfig(fee_bps=5, slippage_bps=2),
        walk_config=config,
        candidate_factory=candidate_factory,
    )
    modified = walk_forward_validate(
        changed,
        search_config=BacktestConfig(fee_bps=5, slippage_bps=2),
        walk_config=config,
        candidate_factory=candidate_factory,
    )
    assert original.summary == modified.summary
    assert [fold.selected_strategy.name for fold in original.folds] == [
        fold.selected_strategy.name for fold in modified.folds
    ]


def test_deflated_sharpe_probability_rewards_consistent_positive_returns() -> None:
    strong = np.full(40, 0.01)
    strong[::5] = 0.005
    weak = np.array([0.02, -0.02] * 20)
    assert deflated_sharpe_probability(
        strong, trial_count=10, sharpe_variance=0.01
    ) > deflated_sharpe_probability(weak, trial_count=10, sharpe_variance=0.01)
