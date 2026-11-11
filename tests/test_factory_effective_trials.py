from __future__ import annotations

import numpy as np
import pytest

from adaptive_trading_lab.factory.budget import budget_table, dsr_hurdle, max_trials
from adaptive_trading_lab.factory.calibration import SelectionScenario, selection_cohort
from adaptive_trading_lab.factory.effective_trials import (MAX_STRATEGIES, cluster_returns,
                                                           correlation_distance, dsr_side_by_side)
from adaptive_trading_lab.factory.stats import deflated_sharpe_ratio


def _cohort(strategies: int, groups: int, correlation: float, seed: int = 0, days: int = 700):
    return selection_cohort(SelectionScenario(strategies, groups, correlation, days=days),
                            np.random.default_rng(seed))


def test_correlation_distance_bounds() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(size=500)
    distance = correlation_distance(np.column_stack([base, base * 2.0, -base, rng.normal(size=500)]))
    assert distance[0, 1] == pytest.approx(0.0, abs=1e-7)       # perfectly correlated
    assert distance[0, 2] == pytest.approx(1.0)                 # perfectly anti-correlated
    assert distance[0, 3] == pytest.approx(np.sqrt(0.5), abs=0.05)
    assert (np.diag(distance) == 0).all() and np.allclose(distance, distance.T)


@pytest.mark.parametrize("method", ["threshold", "silhouette"])
def test_tight_clusters_are_recovered_exactly(method: str) -> None:
    matrix, group = _cohort(120, 12, 0.9)
    result = cluster_returns(matrix, method=method)
    assert result.clusters == 12 and result.strategies == 120 and result.inactive == 0
    for cluster in range(result.clusters):                       # every cluster is exactly one true group
        assert len(set(group[result.labels == cluster])) == 1
    assert len(result.cluster_sharpes) == 12


def test_independent_streams_are_not_merged_by_the_threshold_method() -> None:
    matrix, _ = _cohort(150, 150, 0.0)
    assert cluster_returns(matrix, method="threshold").clusters == 150


def test_threshold_method_is_conservative_for_weakly_related_variants() -> None:
    """Variants correlated below the cut stay separate trials: the count errs high, never low."""
    matrix, _ = _cohort(120, 12, 0.3)
    assert cluster_returns(matrix, method="threshold", min_correlation=0.5).clusters == 120
    assert cluster_returns(matrix, method="threshold", min_correlation=0.15).clusters == 12


def test_effective_count_never_exceeds_the_raw_count_and_grows_with_the_cut() -> None:
    matrix, _ = _cohort(120, 12, 0.6, seed=3)
    counts = [cluster_returns(matrix, min_correlation=level).clusters for level in (0.2, 0.5, 0.8, 0.95)]
    assert counts == sorted(counts) and counts[0] >= 12 and counts[-1] <= 120


def test_never_traded_strategies_form_a_single_cluster() -> None:
    matrix, _ = _cohort(40, 4, 0.9)
    padded = np.column_stack([matrix, np.zeros((len(matrix), 25))])
    result = cluster_returns(padded)
    assert result.inactive == 25 and result.clusters == 5
    assert len(set(result.labels[40:])) == 1 and result.cluster_sharpes[result.labels[40]] == 0.0
    assert cluster_returns(np.zeros((50, 6))).clusters == 1


def test_input_validation() -> None:
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        cluster_returns(rng.normal(size=(2, 5)))
    with pytest.raises(ValueError):
        cluster_returns(rng.normal(size=(50, 5)), method="kmeans")
    with pytest.raises(ValueError, match="understate"):
        cluster_returns(np.zeros((3, MAX_STRATEGIES + 1)))
    with pytest.raises(ValueError):
        dsr_side_by_side(rng.normal(size=100), raw_trials=10, cohort=rng.normal(size=(100, 5)), trial_scale=0.5)


def test_side_by_side_reports_both_and_never_replaces_the_raw_count() -> None:
    matrix, _ = _cohort(200, 10, 0.9, seed=5)
    best = matrix[:, (matrix.mean(axis=0) / matrix.std(axis=0, ddof=1)).argmax()]
    comparison = dsr_side_by_side(best, raw_trials=163_060, cohort=matrix)
    assert comparison.raw_trials == 163_060 and comparison.raw.trial_count == 163_060
    assert comparison.effective_trials == 10 == comparison.effective.trial_count
    assert comparison.effective.probability > comparison.raw.probability
    assert "informational only" in comparison.note
    scaled = dsr_side_by_side(best, raw_trials=163_060, cohort=matrix, trial_scale=50.0)
    assert scaled.effective_trials == 500 and scaled.effective.probability < comparison.effective.probability


# ------------------------------------------------------------------ trial budget
def test_hurdle_matches_the_dsr_statistic() -> None:
    hurdle = dsr_hurdle(1_000, 756)
    rng = np.random.default_rng(2)
    noise = rng.normal(0.0, 0.01, size=756)
    noise = (noise - noise.mean()) / noise.std(ddof=1)             # exactly zero mean, unit deviation
    at_hurdle = 0.01 * (noise + hurdle.required_sharpe_annual / np.sqrt(252))
    probability = deflated_sharpe_ratio(at_hurdle, trial_count=1_000).probability
    assert probability == pytest.approx(0.95, abs=0.02)            # only the moment correction differs
    assert hurdle.luck_sharpe_annual < hurdle.required_sharpe_annual


def test_budget_shrinks_fast_with_short_history() -> None:
    assert max_trials(1.0, 378) == 0                               # 1.5 years cannot support Sharpe 1.0 at all
    short, long = max_trials(2.0, 378), max_trials(2.0, 1_134)
    assert 1 <= short < 20 < long
    assert max_trials(3.0, 1_134) > max_trials(2.5, 1_134) > long
    exact = max_trials(2.5, 1_134)
    assert dsr_hurdle(exact, 1_134).required_sharpe_annual <= 2.5 < dsr_hurdle(exact + 1, 1_134).required_sharpe_annual
    assert max_trials(50.0, 500, ceiling=10**6) == 10**6


def test_budget_table_shape() -> None:
    rows = budget_table((1.5, 4.5), (2.0, 2.5))
    assert len(rows) == 4 and rows[0]["trading_days"] == 378
    assert rows[3]["max_independent_trials"] > rows[1]["max_independent_trials"]
    with pytest.raises(ValueError):
        dsr_hurdle(0, 500)
