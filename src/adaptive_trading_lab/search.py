from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import Iterable, Iterator

import pandas as pd

from .backtest import BacktestConfig, prepare_market
from .compiler import CompiledStrategy, compile_strategy
from .data import validate_ohlcv
from .dsl import IndicatorSpec, Rule, StrategySpec
from .indicators import IndicatorCache
from .fast import fast_backtest_metrics


PRICE = IndicatorSpec("price", field="close")


def generate_candidates() -> Iterator[StrategySpec]:
    generators = [
        _trend_candidates(),
        _breakout_candidates(),
        _mean_reversion_candidates(),
        _momentum_candidates(),
        _volatility_breakout_candidates(),
        _vwap_reversion_candidates(),
        _momentum_divergence_candidates(),
    ]
    while generators:
        remaining = []
        for generator in generators:
            try:
                yield next(generator)
                remaining.append(generator)
            except StopIteration:
                pass
        generators = remaining


def _trend_candidates() -> Iterator[StrategySpec]:
    for fast in (5, 8, 10, 12, 16, 20, 24, 30):
        for slow in (32, 40, 50, 64, 80, 100, 120, 150, 200):
            if fast >= slow:
                continue
            for rsi_period in (7, 10, 14, 21):
                for upper, lower in ((65.0, 35.0), (70.0, 30.0), (75.0, 25.0)):
                    for stop in (1.25, 1.5, 2.0, 2.5, 3.0):
                        for target in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
                            fast_ema = IndicatorSpec("ema", fast)
                            slow_ema = IndicatorSpec("ema", slow)
                            rsi = IndicatorSpec("rsi", rsi_period)
                            yield StrategySpec(
                                name=(
                                    f"ema_{fast}_{slow}_rsi_{rsi_period}_"
                                    f"{lower:g}_{upper:g}_{stop:g}_{target:g}"
                                ),
                                family="ema_rsi_trend",
                                long_entry_all=(
                                    Rule(fast_ema, "cross_above", slow_ema),
                                    Rule(rsi, "lt", upper),
                                ),
                                short_entry_all=(
                                    Rule(fast_ema, "cross_below", slow_ema),
                                    Rule(rsi, "gt", lower),
                                ),
                                atr_period=14,
                                stop_atr=stop,
                                target_atr=target,
                                max_holding_bars=72,
                            )


def _breakout_candidates() -> Iterator[StrategySpec]:
    for channel in (12, 18, 24, 36, 48, 72, 96):
        for volume_period in (12, 24, 48, 72):
            for stop in (1.0, 1.5, 2.0, 2.5, 3.0):
                for target in (1.5, 2.0, 3.0, 4.0, 5.0):
                    volume = IndicatorSpec("price", field="volume")
                    volume_average = IndicatorSpec("volume_sma", volume_period)
                    yield StrategySpec(
                        name=f"breakout_{channel}_vol_{volume_period}_{stop:g}_{target:g}",
                        family="donchian_breakout",
                        long_entry_all=(
                            Rule(PRICE, "gt", IndicatorSpec("donchian_high", channel, shift=1)),
                            Rule(volume, "gt", volume_average),
                        ),
                        short_entry_all=(
                            Rule(PRICE, "lt", IndicatorSpec("donchian_low", channel, shift=1)),
                            Rule(volume, "gt", volume_average),
                        ),
                        atr_period=14,
                        stop_atr=stop,
                        target_atr=target,
                        max_holding_bars=channel * 2,
                    )


def _mean_reversion_candidates() -> Iterator[StrategySpec]:
    for period in (16, 20, 30, 40, 60, 80):
        for deviation in (1.5, 2.0, 2.5, 3.0):
            lower_band = IndicatorSpec("bollinger_lower", period, multiplier=deviation)
            upper_band = IndicatorSpec("bollinger_upper", period, multiplier=deviation)
            for stop in (1.0, 1.5, 2.0, 2.5, 3.0):
                for target in (0.75, 1.0, 1.5, 2.0, 2.5, 3.0):
                    yield StrategySpec(
                        name=f"bollinger_{period}_{deviation:g}_{stop:g}_{target:g}",
                        family="bollinger_mean_reversion",
                        long_entry_all=(Rule(PRICE, "cross_below", lower_band),),
                        short_entry_all=(Rule(PRICE, "cross_above", upper_band),),
                        atr_period=14,
                        stop_atr=stop,
                        target_atr=target,
                        max_holding_bars=period,
                    )


def _momentum_candidates() -> Iterator[StrategySpec]:
    for momentum_period in (3, 6, 12, 24, 36, 48, 72):
        for threshold in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
            momentum = IndicatorSpec("roc", momentum_period)
            for trend_period in (24, 50, 80, 100, 150, 200):
                trend = IndicatorSpec("ema", trend_period)
                for stop in (1.0, 1.5, 2.0, 2.5, 3.0):
                    for target in (1.5, 2.0, 3.0, 4.0, 5.0):
                        yield StrategySpec(
                            name=(
                                f"momentum_{momentum_period}_{threshold:g}_"
                                f"ema_{trend_period}_{stop:g}_{target:g}"
                            ),
                            family="momentum_trend",
                            long_entry_all=(
                                Rule(momentum, "gt", threshold),
                                Rule(PRICE, "gt", trend),
                            ),
                            short_entry_all=(
                                Rule(momentum, "lt", -threshold),
                                Rule(PRICE, "lt", trend),
                            ),
                            atr_period=14,
                            stop_atr=stop,
                            target_atr=target,
                            max_holding_bars=max(12, momentum_period),
                        )


def _volatility_breakout_candidates() -> Iterator[StrategySpec]:
    """Volatility expansion (ATR ratio) confirming a range breakout, with a volume spike filter."""
    for channel in (12, 18, 24, 36, 48):
        for atr_expansion_period in (10, 14, 20):
            for expansion_threshold in (1.1, 1.25, 1.5):
                for volume_period in (12, 24, 48):
                    for spike_threshold in (1.25, 1.5, 2.0):
                        atr_ratio = IndicatorSpec("atr_ratio", atr_expansion_period)
                        spike = IndicatorSpec("volume_spike", volume_period)
                        for stop in (1.0, 1.5, 2.0, 2.5):
                            for target in (1.5, 2.0, 3.0, 4.0):
                                yield StrategySpec(
                                    name=(
                                        f"volbreak_{channel}_atr_{atr_expansion_period}_{expansion_threshold:g}_"
                                        f"vol_{volume_period}_{spike_threshold:g}_{stop:g}_{target:g}"
                                    ),
                                    family="volatility_breakout",
                                    long_entry_all=(
                                        Rule(PRICE, "gt", IndicatorSpec("donchian_high", channel, shift=1)),
                                        Rule(atr_ratio, "gt", expansion_threshold),
                                        Rule(spike, "gt", spike_threshold),
                                    ),
                                    short_entry_all=(
                                        Rule(PRICE, "lt", IndicatorSpec("donchian_low", channel, shift=1)),
                                        Rule(atr_ratio, "gt", expansion_threshold),
                                        Rule(spike, "gt", spike_threshold),
                                    ),
                                    atr_period=14,
                                    stop_atr=stop,
                                    target_atr=target,
                                    max_holding_bars=channel * 2,
                                )


def _vwap_reversion_candidates() -> Iterator[StrategySpec]:
    """Fade price extensions away from a rolling VWAP, using ATR-scaled bands (not stdev)."""
    for period in (16, 20, 30, 40, 60, 80):
        for deviation in (1.0, 1.5, 2.0, 2.5):
            lower_band = IndicatorSpec("vwap_lower", period, multiplier=deviation)
            upper_band = IndicatorSpec("vwap_upper", period, multiplier=deviation)
            for stop in (1.0, 1.5, 2.0, 2.5, 3.0):
                for target in (0.75, 1.0, 1.5, 2.0, 2.5, 3.0):
                    yield StrategySpec(
                        name=f"vwaprev_{period}_{deviation:g}_{stop:g}_{target:g}",
                        family="vwap_reversion",
                        long_entry_all=(Rule(PRICE, "cross_below", lower_band),),
                        short_entry_all=(Rule(PRICE, "cross_above", upper_band),),
                        atr_period=14,
                        stop_atr=stop,
                        target_atr=target,
                        max_holding_bars=period,
                    )


def _momentum_divergence_candidates() -> Iterator[StrategySpec]:
    """RSI and/or MACD-histogram divergence: price extremity not confirmed by the oscillator."""
    for window in (10, 14, 20, 30, 40):
        rsi_bull = IndicatorSpec("rsi_bull_divergence", window)
        rsi_bear = IndicatorSpec("rsi_bear_divergence", window)
        macd_bull = IndicatorSpec("macd_bull_divergence", window)
        macd_bear = IndicatorSpec("macd_bear_divergence", window)
        variants = (
            ("rsi", (Rule(rsi_bull, "gt", 0.5),), (Rule(rsi_bear, "gt", 0.5),)),
            ("macd", (Rule(macd_bull, "gt", 0.5),), (Rule(macd_bear, "gt", 0.5),)),
            ("rsi_macd_confirmed",
             (Rule(rsi_bull, "gt", 0.5), Rule(macd_bull, "gt", 0.5)),
             (Rule(rsi_bear, "gt", 0.5), Rule(macd_bear, "gt", 0.5))),
        )
        for source, long_rules, short_rules in variants:
            for stop in (1.0, 1.5, 2.0, 2.5, 3.0):
                for target in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0):
                    yield StrategySpec(
                        name=f"divergence_{source}_{window}_{stop:g}_{target:g}",
                        family="momentum_divergence",
                        long_entry_all=long_rules,
                        short_entry_all=short_rules,
                        atr_period=14,
                        stop_atr=stop,
                        target_atr=target,
                        max_holding_bars=max(24, window * 2),
                    )


@dataclass(frozen=True, slots=True)
class SearchResult:
    strategy: StrategySpec
    metrics: dict[str, float]
    screening_score: float

    def to_record(self) -> dict[str, object]:
        return {
            "name": self.strategy.name,
            "family": self.strategy.family,
            "screening_score": self.screening_score,
            **self.metrics,
        }


def screen_candidates(
    frame: pd.DataFrame,
    candidates: Iterable[StrategySpec],
    *,
    config: BacktestConfig | None = None,
    max_candidates: int | None = None,
    entry_mask: pd.Series | None = None,
) -> list[SearchResult]:
    settings = config or BacktestConfig()
    validated = validate_ohlcv(frame)
    market = prepare_market(validated, validate=False)
    cache = IndicatorCache(validated)
    if entry_mask is not None:
        if len(entry_mask) != len(validated):
            raise ValueError("entry_mask length must match the market data")
        mask = pd.Series(entry_mask.to_numpy(dtype=bool), index=validated.index)
    else:
        mask = None
    compiled_cache: dict[tuple[object, ...], object] = {}
    selected = islice(candidates, max_candidates) if max_candidates is not None else candidates
    results: list[SearchResult] = []
    for strategy in selected:
        signal_key = (
            strategy.long_entry_all,
            strategy.short_entry_all,
            strategy.atr_period,
        )
        compiled = compiled_cache.get(signal_key)
        if compiled is None:
            compiled = compile_strategy(strategy, validated, cache)
            compiled_cache[signal_key] = compiled
        active_compiled = compiled
        if mask is not None:
            active_compiled = CompiledStrategy(
                long_entry=compiled.long_entry & mask,
                short_entry=compiled.short_entry & mask,
                atr=compiled.atr,
            )
        metrics = fast_backtest_metrics(market, strategy, active_compiled, settings)
        trade_count = metrics["trades"]
        score = (
            metrics["expectancy"] * 100.0
            + min(metrics["profit_factor"], 3.0) * 0.15
            + metrics["total_return"]
            - metrics["max_drawdown"] * 2.0
        )
        if trade_count < 20:
            score -= (20.0 - trade_count) * 0.05
        results.append(SearchResult(strategy, metrics, float(score)))
    return sorted(results, key=lambda item: item.screening_score, reverse=True)


def results_frame(results: Iterable[SearchResult]) -> pd.DataFrame:
    return pd.DataFrame([result.to_record() for result in results])
