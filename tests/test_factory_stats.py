from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.factory.ledger import period_returns
from adaptive_trading_lab.factory.stats import (deflated_sharpe_ratio, effective_sample_size,
                                                expected_max_sharpe, probability_of_backtest_overfitting,
                                                sharpe_ratio)

DAY = int(pd.Timedelta("1D").value)
START = int(pd.Timestamp("2025-01-01T00:00:00Z").value)


# ---------------------------------------------------------------- ledger
def test_period_returns_compound_within_a_day_and_keep_empty_days() -> None:
    exits = np.array([START + 3_600 * 10**9, START + 7_200 * 10**9, START + 2 * DAY + 5])
    daily = period_returns(np.array([0.10, -0.05, 0.02]), exits, start_ns=START, end_ns=START + 4 * DAY)
    np.testing.assert_allclose(daily, [1.10 * 0.95 - 1.0, 0.0, 0.02, 0.0])


def test_period_returns_sum_in_contract_mode() -> None:
    exits = np.array([START + 1, START + 2, START + DAY])
    daily = period_returns(np.array([0.10, -0.05, 0.02]), exits, start_ns=START, end_ns=START + 2 * DAY,
                           compounding=False)
    np.testing.assert_allclose(daily, [0.05, 0.02])


def test_period_returns_reject_out_of_range_or_ruinous_trades() -> None:
    with pytest.raises(ValueError, match="outside"):
        period_returns(np.array([0.1]), np.array([START + 5 * DAY]), start_ns=START, end_ns=START + DAY)
    with pytest.raises(ValueError, match="-100%"):
        period_returns(np.array([-1.0]), np.array([START]), start_ns=START, end_ns=START + DAY)
    assert period_returns(np.empty(0), np.empty(0, dtype=np.int64), start_ns=START,
                          end_ns=START + 3 * DAY).tolist() == [0.0, 0.0, 0.0]


# ---------------------------------------------------------------- DSR
def test_expected_max_sharpe_matches_simulated_maximum_of_normals() -> None:
    rng = np.random.default_rng(0)
    simulated = rng.standard_normal((4_000, 1_000)).max(axis=1).mean()
    assert expected_max_sharpe(1_000, 1.0) == pytest.approx(simulated, abs=0.05)
    assert expected_max_sharpe(1, 1.0) == 0.0
    assert expected_max_sharpe(100, 0.25) == pytest.approx(0.5 * expected_max_sharpe(100, 1.0))


def test_dsr_falls_monotonically_as_the_global_trial_count_grows() -> None:
    rng = np.random.default_rng(1)
    returns = rng.normal(0.0012, 0.01, size=750)
    values = [deflated_sharpe_ratio(returns, trial_count=n).probability for n in (1, 10, 1_000, 100_000, 10**7)]
    assert all(value is not None for value in values)
    assert all(a > b for a, b in zip(values, values[1:]))
    assert values[0] > 0.95 and values[-1] < 0.5


def test_single_trial_dsr_equals_the_probabilistic_sharpe_ratio() -> None:
    from statistics import NormalDist
    rng = np.random.default_rng(2)
    returns = rng.normal(0.001, 0.01, size=500)
    result = deflated_sharpe_ratio(returns, trial_count=1)
    assert result.expected_max_sharpe == 0.0 and result.samples == 500
    sr = returns.mean() / returns.std(ddof=1)
    assert result.observed_sharpe == pytest.approx(sr)
    denominator = 1 - result.skewness * sr + (result.kurtosis - 1) / 4 * sr ** 2
    expected = NormalDist().cdf(sr * np.sqrt(result.effective_samples - 1) / np.sqrt(denominator))
    assert result.probability == pytest.approx(expected)
    assert result.skewness == pytest.approx(0.0, abs=0.3) and result.kurtosis == pytest.approx(3.0, abs=0.6)


def test_best_of_many_noise_strategies_is_not_significant() -> None:
    """The planted-nothing control: selecting the luckiest of 500 noise series must fail."""
    rng = np.random.default_rng(3)
    false_positives = 0
    for _ in range(40):
        cohort = rng.normal(0.0, 0.01, size=(500, 500))            # 500 days x 500 zero-edge strategies
        sharpes = cohort.mean(axis=0) / cohort.std(axis=0, ddof=1)
        best = cohort[:, sharpes.argmax()]
        naive = deflated_sharpe_ratio(best, trial_count=1).probability
        deflated = deflated_sharpe_ratio(best, trial_count=500, trial_sharpes=sharpes).probability
        assert naive > 0.95                                         # undeflated, luck looks like skill
        false_positives += deflated >= 0.95
    assert false_positives <= 3


def test_a_real_edge_survives_deflation() -> None:
    rng = np.random.default_rng(4)
    real = rng.normal(0.003, 0.01, size=750)                        # daily Sharpe 0.30
    assert deflated_sharpe_ratio(real, trial_count=100_000).probability > 0.95


def test_the_hurdle_at_the_legacy_trial_count_is_documented() -> None:
    """With ~150k counted trials and 2 years of days, luck alone explains a daily Sharpe of ~0.16.

    This pins the number the phase 1 report quotes, so a later change to the
    statistic cannot move the bar without a test noticing.
    """
    hurdle = expected_max_sharpe(150_000, 1.0 / (730 - 1))
    assert hurdle == pytest.approx(0.165, abs=0.005)
    assert hurdle * np.sqrt(365) == pytest.approx(3.15, abs=0.1)     # annualized, 365-day crypto year


def test_dsr_reports_insufficient_evidence_instead_of_a_number() -> None:
    rng = np.random.default_rng(5)
    assert deflated_sharpe_ratio(rng.normal(0, 1, 30), trial_count=10).reason == "insufficient_or_invalid_samples"
    assert deflated_sharpe_ratio(np.zeros(200), trial_count=10).reason == "zero_variance"
    assert deflated_sharpe_ratio(np.r_[rng.normal(0, 1, 99), np.nan], trial_count=10).probability is None
    with pytest.raises(ValueError):
        deflated_sharpe_ratio(rng.normal(0, 1, 200), trial_count=0)


def test_positive_serial_correlation_reduces_the_effective_sample() -> None:
    rng = np.random.default_rng(6)
    noise = rng.normal(0, 1, 2_000)
    smooth = np.convolve(noise, np.ones(5) / 5, mode="valid")
    assert effective_sample_size(noise) == pytest.approx(len(noise), rel=0.15)
    assert effective_sample_size(smooth) < 0.4 * len(smooth)
    assert effective_sample_size(-np.diff(noise)) <= len(noise) - 1   # negative correlation never inflates


def test_sharpe_ratio_edge_cases() -> None:
    assert sharpe_ratio(np.array([0.01])) == 0.0 and sharpe_ratio(np.zeros(10)) == 0.0
    assert sharpe_ratio(np.array([0.01, 0.03])) == pytest.approx(0.02 / np.std([0.01, 0.03], ddof=1))


# ---------------------------------------------------------------- PBO
def test_pbo_is_about_one_half_for_pure_noise() -> None:
    rng = np.random.default_rng(7)
    values = [probability_of_backtest_overfitting(rng.normal(0, 0.01, size=(800, 60)), blocks=10).pbo
              for _ in range(8)]
    assert 0.35 < float(np.mean(values)) < 0.65


def test_pbo_is_near_zero_when_one_strategy_has_a_real_edge() -> None:
    rng = np.random.default_rng(8)
    matrix = rng.normal(0, 0.01, size=(800, 60))
    matrix[:, 17] += 0.004
    result = probability_of_backtest_overfitting(matrix, blocks=10)
    assert result.pbo < 0.02 and result.probability_selected_oos_loss < 0.02
    assert result.combinations == 252 and result.block_length == 80 and result.strategies == 60


def test_pbo_is_high_when_in_sample_winners_reverse_out_of_sample() -> None:
    """Strategies that only work in one half of history: the textbook overfit."""
    rng = np.random.default_rng(9)
    matrix = rng.normal(0, 0.01, size=(800, 40))
    for column in range(40):
        block = column % 8
        matrix[block * 100:(block + 1) * 100, column] += 0.01      # one lucky block each
        matrix[:, column] -= 0.01 / 8                               # zero edge overall
    assert probability_of_backtest_overfitting(matrix, blocks=8).pbo > 0.6


def test_pbo_matches_a_brute_force_reference() -> None:
    from itertools import combinations
    rng = np.random.default_rng(10)
    matrix = rng.normal(0.0002, 0.01, size=(121, 7))               # trailing row is trimmed
    result = probability_of_backtest_overfitting(matrix, blocks=6, chunk=4)
    data = matrix[:120].reshape(6, 20, 7)
    logits = []
    for split in combinations(range(6), 3):
        rest = [b for b in range(6) if b not in split]
        ins, oos = data[list(split)].reshape(-1, 7), data[rest].reshape(-1, 7)
        in_sr = ins.mean(axis=0) / ins.std(axis=0, ddof=1)
        out_sr = oos.mean(axis=0) / oos.std(axis=0, ddof=1)
        rank = (out_sr < out_sr[in_sr.argmax()]).sum() + 1
        omega = rank / 8.0
        logits.append(np.log(omega / (1 - omega)))
    np.testing.assert_allclose(result.logits, logits, rtol=1e-9, atol=1e-9)
    assert result.pbo == pytest.approx(np.mean(np.asarray(logits) <= 0))


def test_pbo_input_validation_and_degenerate_columns() -> None:
    rng = np.random.default_rng(11)
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(rng.normal(size=(100, 1)))
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(rng.normal(size=(100, 5)), blocks=5)
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(rng.normal(size=(20, 5)), blocks=16)
    # Strategies that never trade are indistinguishable: selection is meaningless, PBO must say so.
    assert probability_of_backtest_overfitting(np.zeros((160, 5)), blocks=8).pbo == 1.0
