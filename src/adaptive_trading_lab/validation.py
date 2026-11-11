from __future__ import annotations

import warnings
from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, prepare_market
from .backtest import stressed_costs as stress_costs
from .compiler import CompiledStrategy, compile_strategy
from .data import validate_ohlcv
from .dsl import StrategySpec
from .fast import fast_backtest_metrics, fast_backtest_returns
from .search import SearchResult, generate_candidates, screen_candidates


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    discovery_bars: int = 2_160
    validation_bars: int = 360
    test_bars: int = 360
    step_bars: int = 360
    holdout_bars: int = 720
    max_candidates: int = 10_000
    finalists_per_fold: int = 25
    min_discovery_trades: int = 15
    stress_cost_multiplier: float = 2.0

    def __post_init__(self) -> None:
        positive = (
            self.discovery_bars,
            self.validation_bars,
            self.test_bars,
            self.step_bars,
            self.holdout_bars,
            self.max_candidates,
            self.finalists_per_fold,
        )
        if any(value < 1 for value in positive):
            raise ValueError("Walk-forward sizes must be positive")
        if self.min_discovery_trades < 0:
            raise ValueError("min_discovery_trades cannot be negative")
        if self.stress_cost_multiplier < 1.0:
            raise ValueError("stress_cost_multiplier must be at least 1")


@dataclass(frozen=True, slots=True)
class WalkForwardWindow:
    number: int
    discovery_start: int
    discovery_end: int
    validation_start: int
    validation_end: int
    test_start: int
    test_end: int


@dataclass(frozen=True, slots=True)
class FoldResult:
    window: WalkForwardWindow
    selected_strategy: StrategySpec
    discovery_metrics: dict[str, float]
    validation_metrics: dict[str, float]
    stressed_validation_metrics: dict[str, float]
    test_metrics: dict[str, float]
    deflated_sharpe_probability: float
    validation_score: float

    def to_record(self) -> dict[str, object]:
        return {
            "fold": self.window.number,
            "strategy": self.selected_strategy.name,
            "family": self.selected_strategy.family,
            "discovery_start": self.window.discovery_start,
            "discovery_end": self.window.discovery_end,
            "validation_start": self.window.validation_start,
            "validation_end": self.window.validation_end,
            "test_start": self.window.test_start,
            "test_end": self.window.test_end,
            "validation_score": self.validation_score,
            "validation_dsr_probability": self.deflated_sharpe_probability,
            **{f"discovery_{key}": value for key, value in self.discovery_metrics.items()},
            **{f"validation_{key}": value for key, value in self.validation_metrics.items()},
            **{f"stress_{key}": value for key, value in self.stressed_validation_metrics.items()},
            **{f"test_{key}": value for key, value in self.test_metrics.items()},
        }


@dataclass(frozen=True, slots=True)
class WalkForwardReport:
    folds: tuple[FoldResult, ...]
    holdout_start: int
    holdout_end: int
    trials_per_fold: int
    summary: dict[str, float]

    def records(self) -> list[dict[str, object]]:
        return [fold.to_record() for fold in self.folds]


CandidateFactory = Callable[[], Iterable[StrategySpec]]


def build_windows(total_bars: int, config: WalkForwardConfig) -> tuple[WalkForwardWindow, ...]:
    holdout_start = total_bars - config.holdout_bars
    required = config.discovery_bars + config.validation_bars + config.test_bars
    if holdout_start < required:
        raise ValueError(
            f"Need at least {required + config.holdout_bars} bars, received {total_bars}"
        )
    windows: list[WalkForwardWindow] = []
    start = 0
    number = 1
    while start + required <= holdout_start:
        discovery_end = start + config.discovery_bars
        validation_end = discovery_end + config.validation_bars
        test_end = validation_end + config.test_bars
        windows.append(
            WalkForwardWindow(
                number=number,
                discovery_start=start,
                discovery_end=discovery_end,
                validation_start=discovery_end,
                validation_end=validation_end,
                test_start=validation_end,
                test_end=test_end,
            )
        )
        number += 1
        start += config.step_bars
    return tuple(windows)


def walk_forward_validate(
    frame: pd.DataFrame,
    *,
    search_config: BacktestConfig | None = None,
    walk_config: WalkForwardConfig | None = None,
    candidate_factory: CandidateFactory = generate_candidates,
) -> WalkForwardReport:
    data = validate_ohlcv(frame)
    costs = search_config or BacktestConfig()
    settings = walk_config or WalkForwardConfig()
    windows = build_windows(len(data), settings)
    fold_results: list[FoldResult] = []

    for window in windows:
        discovery = data.iloc[window.discovery_start : window.discovery_end].reset_index(drop=True)
        screened = screen_candidates(
            discovery,
            candidate_factory(),
            config=costs,
            max_candidates=settings.max_candidates,
        )
        eligible = [
            result
            for result in screened
            if result.metrics["trades"] >= settings.min_discovery_trades
        ]
        finalists = (eligible or screened)[: settings.finalists_per_fold]
        if not finalists:
            raise ValueError("Candidate factory produced no strategies")

        stressed_costs = stress_costs(costs, settings.stress_cost_multiplier)
        validation_rows: list[
            tuple[float, SearchResult, dict[str, float], dict[str, float], np.ndarray]
        ] = []
        for finalist in finalists:
            validation_metrics, validation_returns = _evaluate_segment(
                data,
                finalist.strategy,
                window.discovery_start,
                window.validation_start,
                window.validation_end,
                costs,
            )
            stressed_metrics, _ = _evaluate_segment(
                data,
                finalist.strategy,
                window.discovery_start,
                window.validation_start,
                window.validation_end,
                stressed_costs,
            )
            score = _robust_selection_score(validation_metrics, stressed_metrics)
            validation_rows.append(
                (score, finalist, validation_metrics, stressed_metrics, validation_returns)
            )

        validation_rows.sort(key=lambda row: row[0], reverse=True)
        validation_sharpes = np.asarray(
            [
                row[2]["trade_sharpe"] / np.sqrt(max(1.0, row[2]["trades"]))
                for row in validation_rows
            ],
            dtype=float,
        )
        score, selected, validation_metrics, stressed_metrics, validation_returns = validation_rows[0]
        dsr_probability = deflated_sharpe_probability(
            validation_returns,
            trial_count=len(validation_rows),
            sharpe_variance=float(validation_sharpes.var(ddof=1))
            if len(validation_sharpes) > 1
            else 0.0,
        )
        test_metrics, _ = _evaluate_segment(
            data,
            selected.strategy,
            window.discovery_start,
            window.test_start,
            window.test_end,
            costs,
        )
        fold_results.append(
            FoldResult(
                window=window,
                selected_strategy=selected.strategy,
                discovery_metrics=selected.metrics,
                validation_metrics=validation_metrics,
                stressed_validation_metrics=stressed_metrics,
                test_metrics=test_metrics,
                deflated_sharpe_probability=dsr_probability,
                validation_score=score,
            )
        )

    holdout_start = len(data) - settings.holdout_bars
    return WalkForwardReport(
        folds=tuple(fold_results),
        holdout_start=holdout_start,
        holdout_end=len(data),
        trials_per_fold=settings.max_candidates,
        summary=_aggregate_tests(fold_results),
    )


def _evaluate_segment(
    data: pd.DataFrame,
    strategy: StrategySpec,
    warmup_start: int,
    segment_start: int,
    segment_end: int,
    costs: BacktestConfig,
) -> tuple[dict[str, float], np.ndarray]:
    context = data.iloc[warmup_start:segment_end].reset_index(drop=True)
    compiled = compile_strategy(strategy, context)
    local_segment_start = segment_start - warmup_start
    signal_start = max(0, local_segment_start - 1)
    long_entry = compiled.long_entry.copy()
    short_entry = compiled.short_entry.copy()
    long_entry.iloc[:signal_start] = False
    short_entry.iloc[:signal_start] = False
    masked = CompiledStrategy(long_entry=long_entry, short_entry=short_entry, atr=compiled.atr)
    market = prepare_market(context, validate=False)
    returns = fast_backtest_returns(market, strategy, masked, costs)
    metrics = fast_backtest_metrics(market, strategy, masked, costs)
    return metrics, returns


def _robust_selection_score(
    base: dict[str, float], stressed: dict[str, float]
) -> float:
    evidence_penalty = max(0.0, 5.0 - base["trades"]) * 0.1
    return float(
        base["expectancy"] * 100.0
        + min(base["profit_factor"], 3.0) * 0.1
        + stressed["expectancy"] * 100.0
        + min(stressed["profit_factor"], 3.0) * 0.1
        + base["total_return"]
        + stressed["total_return"]
        - base["max_drawdown"]
        - stressed["max_drawdown"]
        - evidence_penalty
    )


def deflated_sharpe_probability(
    returns: np.ndarray,
    *,
    trial_count: int,
    sharpe_variance: float,
) -> float:
    """DEPRECATED. Use ``factory.stats.deflated_sharpe_ratio`` with the global trial count.

    This legacy version is fed the number of validation finalists (at most 25)
    as its trial count, not the thousands of candidates that were screened, and
    it is computed on the same returns that selected the strategy. Its output
    is therefore inflated and must not be used as evidence.
    """
    warnings.warn(
        "validation.deflated_sharpe_probability is deprecated and overstates significance; "
        "use adaptive_trading_lab.factory.stats.deflated_sharpe_ratio with the global trial count",
        DeprecationWarning, stacklevel=2)
    if len(returns) < 3 or trial_count < 1:
        return 0.0
    standard_deviation = float(returns.std(ddof=1))
    if standard_deviation <= 0:
        return 0.0
    observed_sharpe = float(returns.mean() / standard_deviation)
    gamma = 0.5772156649015329
    normal = NormalDist()
    if trial_count == 1 or sharpe_variance <= 0:
        expected_max_sharpe = 0.0
    else:
        n = float(trial_count)
        expected_max_sharpe = np.sqrt(sharpe_variance) * (
            (1.0 - gamma) * normal.inv_cdf(1.0 - 1.0 / n)
            + gamma * normal.inv_cdf(1.0 - 1.0 / (n * np.e))
        )
    centered = returns - returns.mean()
    moment_2 = float(np.mean(centered**2))
    if moment_2 <= 0:
        return 0.0
    skew = float(np.mean(centered**3) / moment_2**1.5)
    kurtosis = float(np.mean(centered**4) / moment_2**2)
    denominator_squared = (
        1.0
        - skew * observed_sharpe
        + ((kurtosis - 1.0) / 4.0) * observed_sharpe**2
    )
    if denominator_squared <= 0:
        return 0.0
    statistic = (
        (observed_sharpe - expected_max_sharpe)
        * np.sqrt(len(returns) - 1.0)
        / np.sqrt(denominator_squared)
    )
    return float(normal.cdf(statistic))


def _aggregate_tests(folds: list[FoldResult]) -> dict[str, float]:
    if not folds:
        return {}
    returns = np.asarray([fold.test_metrics["total_return"] for fold in folds], dtype=float)
    trades = np.asarray([fold.test_metrics["trades"] for fold in folds], dtype=float)
    total_trades = float(trades.sum())
    weighted_win_rate = (
        float(
            np.average(
                [fold.test_metrics["win_rate"] for fold in folds],
                weights=trades,
            )
        )
        if total_trades > 0
        else 0.0
    )
    return {
        "folds": float(len(folds)),
        "positive_test_fold_rate": float((returns > 0).mean()),
        "compounded_test_return": float(np.prod(1.0 + returns) - 1.0),
        "total_test_trades": total_trades,
        "weighted_test_win_rate": weighted_win_rate,
        "median_test_profit_factor": float(
            np.median([fold.test_metrics["profit_factor"] for fold in folds])
        ),
        "worst_test_drawdown": float(
            max(fold.test_metrics["max_drawdown"] for fold in folds)
        ),
        "mean_validation_dsr_probability": float(
            np.mean([fold.deflated_sharpe_probability for fold in folds])
        ),
    }
