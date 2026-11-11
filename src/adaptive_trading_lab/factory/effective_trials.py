"""Effective number of independent trials, by clustering candidates' return streams.

Thousands of parameter variants of one idea are not thousands of independent
looks at the data. Following Lopez de Prado's approach to the multiple-testing
problem, correlated return streams are grouped into clusters and the number of
clusters is used as the effective trial count.

The raw trial counter is never replaced by this number. ``dsr_side_by_side``
reports both. Effective N must not be used to pass a strategy until calibration
has measured its false-positive rate (see ``calibration``).

Two ways of choosing the number of clusters are provided so calibration can
compare them:

* ``threshold``: average-linkage clusters whose members correlate, on average,
  above ``min_correlation``. Unrelated streams stay separate by construction.
* ``silhouette``: the cut of the same hierarchy with the best silhouette
  quality (mean / standard deviation), as in the ONC algorithm.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .stats import DSRResult, deflated_sharpe_ratio

MAX_STRATEGIES = 2_500


@dataclass(frozen=True, slots=True)
class ClusterResult:
    labels: np.ndarray            # cluster index per strategy; inactive strategies share one cluster
    clusters: int                 # the effective number of trials
    strategies: int
    inactive: int                 # strategies with a constant return stream (never traded)
    method: str
    quality: float | None         # silhouette quality of the chosen cut, when computed
    cluster_sharpes: np.ndarray   # per-period Sharpe of each cluster's equal-weight return stream


def correlation_distance(matrix: np.ndarray) -> np.ndarray:
    """Distance sqrt((1 - rho) / 2) in [0, 1] between the columns of a (periods x strategies) matrix."""
    correlation = np.corrcoef(np.asarray(matrix, dtype=float), rowvar=False)
    correlation = np.clip(np.nan_to_num(correlation, nan=0.0), -1.0, 1.0)
    distance = np.sqrt(0.5 * (1.0 - correlation))
    np.fill_diagonal(distance, 0.0)
    return distance


def _average_linkage(distance: np.ndarray) -> list[tuple[int, int, float]]:
    """Merge sequence (kept, absorbed, height) of average-linkage agglomerative clustering."""
    count = len(distance)
    work = distance.astype(float).copy()
    np.fill_diagonal(work, np.inf)
    sizes = np.ones(count)
    merges: list[tuple[int, int, float]] = []
    for _ in range(count - 1):
        flat = int(np.argmin(work))
        first, second = divmod(flat, count)
        if first > second:
            first, second = second, first
        height = float(work[first, second])
        merged = (work[first] * sizes[first] + work[second] * sizes[second]) / (sizes[first] + sizes[second])
        work[first], work[:, first] = merged, merged
        work[first, first] = np.inf
        work[second], work[:, second] = np.inf, np.inf
        sizes[first] += sizes[second]
        merges.append((first, second, height))
    return merges


def _labels(count: int, merges: list[tuple[int, int, float]], steps: int) -> np.ndarray:
    parent = np.arange(count)
    for kept, absorbed, _ in merges[:steps]:
        parent[parent == absorbed] = kept
    return np.unique(parent, return_inverse=True)[1]


def _silhouette_quality(distance: np.ndarray, labels: np.ndarray) -> float:
    clusters = int(labels.max()) + 1
    if clusters < 2 or clusters >= len(labels):
        return -math.inf
    membership = np.zeros((len(labels), clusters))
    membership[np.arange(len(labels)), labels] = 1.0
    sizes = membership.sum(axis=0)
    sums = distance @ membership
    own = sums[np.arange(len(labels)), labels]
    own_size = sizes[labels]
    with np.errstate(divide="ignore", invalid="ignore"):
        inside = np.where(own_size > 1, own / (own_size - 1.0), 0.0)
        mean_to = sums / sizes
    mean_to[np.arange(len(labels)), labels] = np.inf
    outside = mean_to.min(axis=1)
    scale = np.maximum(inside, outside)
    silhouette = np.where((own_size > 1) & (scale > 0), (outside - inside) / scale, 0.0)
    deviation = float(silhouette.std())
    return float(silhouette.mean() / deviation) if deviation > 0 else -math.inf


def cluster_returns(matrix: np.ndarray, *, method: str = "threshold",
                    min_correlation: float = 0.5) -> ClusterResult:
    """Cluster the columns of a (periods x strategies) return matrix."""
    data = np.asarray(matrix, dtype=float)
    if data.ndim != 2 or data.shape[0] < 3 or data.shape[1] < 1 or not np.isfinite(data).all():
        raise ValueError("A finite (periods x strategies) matrix with at least 3 periods is required")
    if data.shape[1] > MAX_STRATEGIES:
        raise ValueError(f"Clustering is limited to {MAX_STRATEGIES} strategies; "
                         "a subsample would understate the effective trial count")
    if method not in {"threshold", "silhouette"} or not -1.0 < min_correlation < 1.0:
        raise ValueError("method must be 'threshold' or 'silhouette' and min_correlation in (-1, 1)")
    active = data.std(axis=0) > 0
    labels = np.full(data.shape[1], -1, dtype=np.int64)
    count = int(active.sum())
    quality: float | None = None
    if count == 1:
        labels[active] = 0
    elif count > 1:
        distance = correlation_distance(data[:, active])
        merges = _average_linkage(distance)
        if method == "threshold":
            cutoff = math.sqrt(0.5 * (1.0 - min_correlation))
            # Average-linkage heights are non-decreasing, so the merges below the cut are a prefix.
            steps = sum(height <= cutoff for _, _, height in merges)
            labels[active] = _labels(count, merges, steps)
        else:
            sizes = sorted({max(2, min(count - 1, round(count ** (i / 40)))) for i in range(1, 41)})
            best: tuple[float, int] = (-math.inf, count)
            for clusters in sizes:
                score = _silhouette_quality(distance, _labels(count, merges, count - clusters))
                if score > best[0]:
                    best = (score, clusters)
            # No cut has any structure: every stream is its own trial.
            labels[active] = (_labels(count, merges, count - best[1]) if math.isfinite(best[0])
                              else np.arange(count))
            quality = best[0] if math.isfinite(best[0]) else None
    if (~active).any():
        labels[~active] = labels.max() + 1   # all never-traded strategies are one (empty) trial
    clusters = int(labels.max()) + 1
    sharpes = np.zeros(clusters)
    for index in range(clusters):
        stream = data[:, labels == index].mean(axis=1)
        deviation = stream.std(ddof=1)
        sharpes[index] = stream.mean() / deviation if deviation > 0 else 0.0
    return ClusterResult(labels, clusters, data.shape[1], int((~active).sum()), method, quality, sharpes)


@dataclass(frozen=True, slots=True)
class DSRComparison:
    raw: DSRResult
    effective: DSRResult
    raw_trials: int
    effective_trials: int
    cohort_strategies: int
    method: str
    note: str = ("effective-N DSR is informational only; it does not pass a strategy "
                 "until calibration has measured its false-positive rate")


def dsr_side_by_side(returns: np.ndarray, *, raw_trials: int, cohort: np.ndarray,
                     method: str = "threshold", min_correlation: float = 0.5,
                     trial_scale: float = 1.0) -> DSRComparison:
    """DSR of one stream with the raw global trial count and with the effective count.

    ``cohort`` is the (periods x strategies) matrix the stream was selected from.
    ``trial_scale`` (>= 1) multiplies the cohort's cluster count when the cohort
    is only part of everything ever tried on the dataset.
    """
    if trial_scale < 1.0:
        raise ValueError("trial_scale can only increase the effective trial count")
    data = np.asarray(cohort, dtype=float)
    spreads = data.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpes = np.where(spreads > 0, data.mean(axis=0) / spreads, 0.0)
    clustered = cluster_returns(data, method=method, min_correlation=min_correlation)
    effective_trials = max(1, math.ceil(clustered.clusters * trial_scale))
    return DSRComparison(
        raw=deflated_sharpe_ratio(returns, trial_count=raw_trials, trial_sharpes=sharpes),
        effective=deflated_sharpe_ratio(returns, trial_count=effective_trials,
                                        trial_sharpes=clustered.cluster_sharpes),
        raw_trials=raw_trials, effective_trials=effective_trials,
        cohort_strategies=data.shape[1], method=method)
