"""Robustness funnel for survivors: increasingly expensive tests, stopping at the first failure.

Stages, cheapest first:

1. ``trade_monte_carlo``  - reshuffle the trade order and randomly skip trades (no backtest);
2. ``parameter_perturbation`` - every one-knob neighbour of the strategy;
3. ``price_noise``        - the same strategy on prices with small random noise;
4. ``cross_checks``       - sibling market (MNQ <-> MES), adjacent timeframe, 1-minute precision.

A stage passes when, at the configured confidence (95% by default), profit is
still positive and drawdown is still within the limit: the 5th percentile of
total return must be above zero and the 95th percentile of maximum drawdown
below ``max_drawdown``. Stages with only a few outcomes use the worst one.
Every backtest is counted as a trial.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..backtest import BacktestConfig
from .intraday import IntradaySpec, SessionFrame, prepare
from .search2 import evaluate, neighbours
from .sessions import SessionCalendar
from .trials import TrialCounter

STAGES = ("trade_monte_carlo", "parameter_perturbation", "price_noise", "cross_checks")


@dataclass(frozen=True, slots=True)
class RobustnessConfig:
    confidence: float = 0.95
    max_drawdown: float = 0.10          # in return units (share of starting equity in contract mode)
    mc_runs: int = 2_000
    skip_probability: float = 0.10
    noise_runs: int = 20
    noise_bps: float = 2.0
    min_trades: int = 30
    seed: int = 7

    def __post_init__(self) -> None:
        if not 0.5 < self.confidence < 1.0 or self.max_drawdown <= 0 or not 0.0 <= self.skip_probability < 1.0:
            raise ValueError("Invalid robustness configuration")


@dataclass(frozen=True, slots=True)
class StageResult:
    stage: str
    passed: bool
    outcomes: int
    return_at_confidence: float      # total return at the low percentile
    drawdown_at_confidence: float    # max drawdown at the high percentile
    detail: str = ""


def _drawdown(returns: np.ndarray) -> float:
    curve = np.r_[0.0, np.cumsum(returns)]
    return float(np.max(np.maximum.accumulate(curve) - curve))


def _judge(stage: str, totals: np.ndarray, drawdowns: np.ndarray, config: RobustnessConfig,
           detail: str = "") -> StageResult:
    if len(totals) == 0:
        return StageResult(stage, False, 0, 0.0, 0.0, detail or "no outcomes")
    few = len(totals) < 20
    low = float(totals.min() if few else np.quantile(totals, 1.0 - config.confidence))
    high = float(drawdowns.max() if few else np.quantile(drawdowns, config.confidence))
    return StageResult(stage, bool(low > 0 and high <= config.max_drawdown), int(len(totals)), low, high, detail)


def trade_monte_carlo(returns: np.ndarray, config: RobustnessConfig) -> StageResult:
    """Random trade order and random skipped trades: is the result an accident of sequence or of a few fills?"""
    returns = np.asarray(returns, dtype=float)
    if len(returns) < config.min_trades:
        return StageResult("trade_monte_carlo", False, 0, 0.0, 0.0, f"fewer than {config.min_trades} trades")
    rng = np.random.default_rng(config.seed)
    totals, drawdowns = np.empty(config.mc_runs), np.empty(config.mc_runs)
    for run in range(config.mc_runs):
        sample = rng.permutation(returns)[rng.random(len(returns)) >= config.skip_probability]
        totals[run], drawdowns[run] = sample.sum(), _drawdown(sample)
    return _judge("trade_monte_carlo", totals, drawdowns, config)


def noisy_frame(sf: SessionFrame, bps: float, rng: np.random.Generator, calendar: SessionCalendar) -> SessionFrame:
    """The same bars with each bar's prices scaled by a small random factor (OHLC order preserved)."""
    frame = sf.data.frame.copy()
    factor = 1.0 + rng.normal(0.0, bps / 10_000.0, size=len(frame))
    for column in ("open", "high", "low", "close"):
        frame[column] = frame[column].to_numpy() * factor
    return prepare(sf.data.derive(frame), calendar)


def robustness_funnel(sf: SessionFrame, spec: IntradaySpec, costs: BacktestConfig, counter: TrialCounter,
                      calendar: SessionCalendar, *, start: int, end: int,
                      cross: Mapping[str, tuple[SessionFrame, BacktestConfig]] | None = None,
                      context: Mapping[str, pd.Series] | None = None,
                      config: RobustnessConfig | None = None) -> dict[str, Any]:
    """Run the stages in order and stop at the first failure.

    ``cross`` maps a label (``sibling:MES``, ``timeframe:15m``, ``precision:1m``)
    to another prepared frame and its cost configuration; each is evaluated
    over its whole length.
    """
    settings = config or RobustnessConfig()
    session = counter.session(sf.dataset_id, "robustness")
    base = evaluate(sf, spec, costs, session, start, end, context=context, min_trades=settings.min_trades)
    stages: list[StageResult] = [trade_monte_carlo(base.result.returns, settings)]

    def perturbation() -> StageResult:
        results = [evaluate(sf, other, costs, session, start, end, context=context) for other in neighbours(spec)]
        return _judge("parameter_perturbation", np.array([r.total_return for r in results]),
                      np.array([_drawdown(r.result.returns) for r in results]), settings)

    def noise() -> StageResult:
        rng = np.random.default_rng(settings.seed + 1)
        totals, drawdowns = [], []
        for _ in range(settings.noise_runs):
            noisy = noisy_frame(sf, settings.noise_bps, rng, calendar)
            result = evaluate(noisy, spec, costs, session, start, end, context=context)
            totals.append(result.total_return)
            drawdowns.append(_drawdown(result.result.returns))
        return _judge("price_noise", np.array(totals), np.array(drawdowns), settings)

    def cross_checks() -> StageResult:
        if not cross:
            return StageResult("cross_checks", False, 0, 0.0, 0.0, "no sibling market or timeframe supplied")
        totals, drawdowns, labels = [], [], []
        for label, (other, other_costs) in cross.items():
            other_session = counter.session(other.dataset_id, "robustness_cross")
            result = evaluate(other, spec, other_costs, other_session, 0, len(other.frame), context=context)
            totals.append(result.total_return)
            drawdowns.append(_drawdown(result.result.returns))
            labels.append(f"{label}={result.total_return:+.4f}")
        return _judge("cross_checks", np.array(totals), np.array(drawdowns), settings, "; ".join(labels))

    for stage in (perturbation, noise, cross_checks):
        if not stages[-1].passed:
            break
        stages.append(stage())
    return {"strategy": spec.name, "passed": len(stages) == len(STAGES) and all(s.passed for s in stages),
            "failed_at": next((s.stage for s in stages if not s.passed), None),
            "stages": {s.stage: {"passed": s.passed, "outcomes": s.outcomes,
                                 "return_at_confidence": s.return_at_confidence,
                                 "drawdown_at_confidence": s.drawdown_at_confidence, "detail": s.detail}
                       for s in stages},
            "stages_run": len(stages), "base_trades": base.trades, "base_return": base.total_return,
            "trials": session.trials, "confidence": settings.confidence}
