from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .backtest import BacktestConfig
from .dsl import StrategySpec
from .search import SearchResult, screen_candidates


@dataclass(frozen=True, slots=True)
class CrossMarketResult:
    strategy: StrategySpec
    market_metrics: Mapping[str, dict[str, float]]
    cross_market_score: float

    def to_record(self) -> dict[str, object]:
        returns = [metrics["total_return"] for metrics in self.market_metrics.values()]
        profit_factors = [
            metrics["profit_factor"] for metrics in self.market_metrics.values()
        ]
        drawdowns = [metrics["max_drawdown"] for metrics in self.market_metrics.values()]
        record: dict[str, object] = {
            "name": self.strategy.name,
            "family": self.strategy.family,
            "cross_market_score": self.cross_market_score,
            "markets": len(self.market_metrics),
            "positive_market_rate": float(np.mean(np.asarray(returns) > 0)),
            "worst_market_return": float(min(returns)),
            "median_profit_factor": float(np.median(profit_factors)),
            "worst_market_drawdown": float(max(drawdowns)),
            "total_trades": float(
                sum(metrics["trades"] for metrics in self.market_metrics.values())
            ),
        }
        for market, metrics in self.market_metrics.items():
            for metric in (
                "trades",
                "win_rate",
                "reward_risk",
                "profit_factor",
                "max_drawdown",
                "total_return",
            ):
                record[f"{market}_{metric}"] = metrics[metric]
        return record


def cross_market_screen(
    markets: Mapping[str, pd.DataFrame],
    candidates: Iterable[StrategySpec],
    *,
    config: BacktestConfig | None = None,
    max_candidates: int | None = None,
) -> list[CrossMarketResult]:
    """Rank identical strategy specifications across multiple discovery datasets."""

    if len(markets) < 2:
        raise ValueError("Cross-market screening requires at least two markets")
    candidate_list = list(
        islice(candidates, max_candidates)
        if max_candidates is not None
        else candidates
    )
    if not candidate_list:
        return []

    by_market: dict[str, dict[str, SearchResult]] = {}
    for market, frame in markets.items():
        results = screen_candidates(frame, candidate_list, config=config)
        by_market[market] = {result.strategy.name: result for result in results}

    combined: list[CrossMarketResult] = []
    for strategy in candidate_list:
        results = [by_market[market][strategy.name] for market in markets]
        metrics = {
            market: by_market[market][strategy.name].metrics for market in markets
        }
        scores = np.asarray([result.screening_score for result in results], dtype=float)
        returns = np.asarray(
            [result.metrics["total_return"] for result in results], dtype=float
        )
        low_trade_penalty = sum(
            max(0.0, 20.0 - result.metrics["trades"]) * 0.05
            for result in results
        )
        score = float(
            np.median(scores)
            + scores.min()
            + (returns > 0).mean() * 0.5
            - scores.std() * 0.25
            - low_trade_penalty
        )
        combined.append(CrossMarketResult(strategy, metrics, score))
    return sorted(combined, key=lambda item: item.cross_market_score, reverse=True)


def cross_market_frame(results: Iterable[CrossMarketResult]) -> pd.DataFrame:
    return pd.DataFrame([result.to_record() for result in results])
