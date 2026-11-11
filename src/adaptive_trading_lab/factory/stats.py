"""Multiple-testing statistics: Deflated Sharpe Ratio and Probability of Backtest Overfitting.

References
----------
Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio".
Bailey, Borwein, Lopez de Prado & Zhu (2017), "The Probability of Backtest
Overfitting" (combinatorially symmetric cross-validation, CSCV).

Both are approximations with assumptions (see each docstring). They reduce the
chance of promoting a lucky backtest; they do not certify future profit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from statistics import NormalDist
from typing import Sequence

import numpy as np

EULER_GAMMA = 0.5772156649015329
_NORMAL = NormalDist()


def sharpe_ratio(returns: np.ndarray) -> float:
    """Per-period (not annualized) Sharpe ratio; 0 when undefined."""
    values = np.asarray(returns, dtype=float)
    if len(values) < 2:
        return 0.0
    deviation = float(values.std(ddof=1))
    return float(values.mean() / deviation) if deviation > 0 else 0.0


def expected_max_sharpe(trial_count: int, sharpe_variance: float) -> float:
    """Expected maximum Sharpe among ``trial_count`` unskilled trials (false-strategy theorem)."""
    if trial_count < 1 or sharpe_variance < 0:
        raise ValueError("trial_count must be >= 1 and sharpe_variance >= 0")
    if trial_count == 1 or sharpe_variance == 0:
        return 0.0
    n = float(trial_count)
    return math.sqrt(sharpe_variance) * ((1.0 - EULER_GAMMA) * _NORMAL.inv_cdf(1.0 - 1.0 / n)
                                         + EULER_GAMMA * _NORMAL.inv_cdf(1.0 - 1.0 / (n * math.e)))


def effective_sample_size(returns: np.ndarray, max_lag: int = 10) -> float:
    """Sample size shrunk for positive serial correlation (never inflated).

    Only autocorrelations above the 95% white-noise band (1.96/sqrt(T)) count.
    Summing every positive sample autocorrelation instead would shrink even
    perfectly independent data by 15-30%, because sampling noise is positive
    half the time; that bias costs power without protecting against anything.
    """
    values = np.asarray(returns, dtype=float)
    centered = values - values.mean()
    variance = float(np.mean(centered ** 2))
    if variance <= 0:
        return float(len(values))
    band = 1.96 / math.sqrt(len(values))
    inflation = 1.0
    for lag in range(1, min(max_lag + 1, len(values))):
        rho = float(np.mean(centered[:-lag] * centered[lag:]) / variance)
        if rho > band:
            inflation += 2.0 * rho * (1.0 - lag / len(values))
    return len(values) / inflation


@dataclass(frozen=True, slots=True)
class DSRResult:
    probability: float | None
    reason: str | None
    observed_sharpe: float | None
    expected_max_sharpe: float | None
    sharpe_variance: float | None
    trial_count: int
    samples: int
    effective_samples: float | None
    skewness: float | None
    kurtosis: float | None


def deflated_sharpe_ratio(returns: np.ndarray, *, trial_count: int,
                          trial_sharpes: Sequence[float] | None = None,
                          min_samples: int = 60, null_variance_only: bool = True) -> DSRResult:
    """Probability that the true Sharpe exceeds the best Sharpe luck alone would produce.

    ``returns`` are equally spaced period returns (see ``ledger.period_returns``).
    ``trial_count`` is the number of trials on the dataset (raw or effective;
    the caller says which). Serial correlation reduces the sample size.

    By default (``null_variance_only=True``, owner-approved after the phase 2
    calibration) the spread of Sharpe ratios that luck produces is the null
    sampling variance 1/(T-1). The spread observed across a cohort is only an
    estimate of luck when every trial is unskilled and equally costly; real
    edges and different cost drags widen it and raise the hurdle above the edge
    itself. Calibration: family-wise false positives stayed <= 0.7% while power
    rose from 2-32% to 13-67%.

    ``null_variance_only=False`` restores the previous behaviour: the variance of
    ``trial_sharpes`` (usually the current cohort), floored at the null variance.
    """
    values = np.asarray(returns, dtype=float)

    def insufficient(reason: str) -> DSRResult:
        return DSRResult(None, reason, None, None, None, trial_count, int(len(values)), None, None, None)

    if trial_count < 1:
        raise ValueError("trial_count must be at least 1")
    if len(values) < min_samples or not np.isfinite(values).all():
        return insufficient("insufficient_or_invalid_samples")
    deviation = float(values.std(ddof=1))
    if deviation <= 0:
        return insufficient("zero_variance")
    effective = effective_sample_size(values)
    if effective < min_samples:
        return insufficient("insufficient_effective_samples")
    observed = float(values.mean() / deviation)
    cohort = np.asarray([] if trial_sharpes is None else list(trial_sharpes), dtype=float)
    cohort = cohort[np.isfinite(cohort)]
    cohort_variance = float(cohort.var(ddof=1)) if len(cohort) > 1 and not null_variance_only else 0.0
    variance = max(cohort_variance, 1.0 / (effective - 1.0))
    benchmark = expected_max_sharpe(trial_count, variance)
    centered = values - values.mean()
    m2 = float(np.mean(centered ** 2))
    skew = float(np.mean(centered ** 3) / m2 ** 1.5)
    kurt = float(np.mean(centered ** 4) / m2 ** 2)
    denominator = 1.0 - skew * observed + (kurt - 1.0) / 4.0 * observed ** 2
    if denominator <= 0 or not math.isfinite(denominator):
        return insufficient("degenerate_moments")
    statistic = (observed - benchmark) * math.sqrt(effective - 1.0) / math.sqrt(denominator)
    return DSRResult(float(_NORMAL.cdf(statistic)), None, observed, benchmark, variance, trial_count,
                     int(len(values)), float(effective), skew, kurt)


@dataclass(frozen=True, slots=True)
class PBOResult:
    pbo: float
    combinations: int
    blocks: int
    block_length: int
    strategies: int
    logits: np.ndarray
    oos_sharpe_of_selected: np.ndarray
    probability_selected_oos_loss: float


def _sharpes(total: np.ndarray, squares: np.ndarray, count: np.ndarray) -> np.ndarray:
    mean = total / count
    variance = np.maximum(squares - count * mean ** 2, 0.0) / (count - 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = mean / np.sqrt(variance)
    return np.where(variance > 0, ratio, 0.0)


def probability_of_backtest_overfitting(matrix: np.ndarray, *, blocks: int = 16,
                                        chunk: int = 256) -> PBOResult:
    """PBO by CSCV on a (periods x strategies) matrix of period returns.

    The rows are cut into ``blocks`` contiguous blocks. For every way of using
    half the blocks in-sample, the in-sample Sharpe winner is ranked
    out-of-sample on the other half. PBO is the share of splits in which that
    winner lands at or below the out-of-sample median (logit <= 0). Around 0.5
    means selection is no better than chance; near 0 means in-sample rank
    carries over.
    """
    data = np.asarray(matrix, dtype=float)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError("PBO needs a 2-D matrix with at least two strategies")
    if blocks < 2 or blocks % 2 or not np.isfinite(data).all():
        raise ValueError("blocks must be an even number >= 2 and the matrix finite")
    length = data.shape[0] // blocks
    if length < 2:
        raise ValueError("Too few periods: every block needs at least two rows")
    data = data[: length * blocks].reshape(blocks, length, data.shape[1])
    block_sum, block_squares = data.sum(axis=1), (data ** 2).sum(axis=1)
    all_sum, all_squares = block_sum.sum(axis=0), block_squares.sum(axis=0)
    half, strategies = blocks // 2, data.shape[2]
    count = np.float64(half * length)
    splits = np.asarray(list(combinations(range(blocks), half)), dtype=np.int64)
    logits = np.empty(len(splits), dtype=float)
    selected_oos = np.empty(len(splits), dtype=float)
    for offset in range(0, len(splits), chunk):
        part = splits[offset:offset + chunk]
        membership = np.zeros((len(part), blocks), dtype=float)
        np.put_along_axis(membership, part, 1.0, axis=1)
        in_sum, in_squares = membership @ block_sum, membership @ block_squares
        in_sharpe = _sharpes(in_sum, in_squares, count)
        out_sharpe = _sharpes(all_sum - in_sum, all_squares - in_squares, count)
        best = in_sharpe.argmax(axis=1)
        chosen = out_sharpe[np.arange(len(part)), best]
        below = (out_sharpe < chosen[:, None]).sum(axis=1)
        equal = (out_sharpe == chosen[:, None]).sum(axis=1)  # includes the winner itself
        omega = (below + (equal + 1) / 2.0) / (strategies + 1.0)
        logits[offset:offset + len(part)] = np.log(omega / (1.0 - omega))
        selected_oos[offset:offset + len(part)] = chosen
    return PBOResult(pbo=float(np.mean(logits <= 0.0)), combinations=len(splits), blocks=blocks,
                     block_length=length, strategies=strategies, logits=logits,
                     oos_sharpe_of_selected=selected_oos,
                     probability_selected_oos_loss=float(np.mean(selected_oos < 0.0)))
