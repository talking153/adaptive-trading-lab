"""Budgeted search over intraday strategies: successive halving, plateau score, near-miss mutation.

Every evaluation goes through a ``TrialSession`` and is counted. A search has
a hard trial budget and stops when it is spent; it never silently exceeds it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from ..backtest import BacktestConfig
from .engine2 import EngineInputs, EngineResult
from .intraday import IntradaySpec, SessionFrame, compile_intraday, too_small_for_costs
from .trials import TrialCounter, TrialSession


class BudgetExhausted(RuntimeError):
    """The search's trial budget is spent."""


@dataclass(frozen=True, slots=True)
class Evaluation:
    spec: IntradaySpec
    result: EngineResult
    trades: int
    total_return: float
    score: float           # t-statistic of the mean trade return; -inf without a usable sample


def _restrict(inputs: EngineInputs, start: int, end: int) -> EngineInputs:
    """Signals outside rows [start, end) are removed; sessions keep positions inside the window."""
    keep = np.zeros(len(inputs.open), dtype=bool)
    keep[start:end] = True
    return replace(inputs, long_signal=inputs.long_signal & keep, short_signal=inputs.short_signal & keep)


def evaluate(sf: SessionFrame, spec: IntradaySpec, costs: BacktestConfig, session: TrialSession,
             start: int, end: int, *, context: Mapping[str, pd.Series] | None = None,
             min_trades: int = 20) -> Evaluation:
    """One counted backtest of ``spec`` on rows [start, end)."""
    inputs = _restrict(compile_intraday(sf, spec, context), start, end)
    result = session.run_v2(inputs, spec.exits, costs, spec.name)
    returns = result.returns
    score = -math.inf
    if len(returns) >= max(2, min_trades) and returns.std(ddof=1) > 0:
        score = float(returns.mean() / returns.std(ddof=1) * math.sqrt(len(returns)))
    return Evaluation(spec, result, int(len(returns)), float(returns.sum()), score)


def _session_start(sf: SessionFrame, row: int, start: int, end: int) -> int:
    """Move a rung boundary back to the first bar of its session, so no trade runs past the rung.

    If that would leave the rung empty, move it forward to the next session instead.
    """
    if row >= end:
        return end
    sessions = sf.frame["session_date"].to_numpy()
    back = row
    while back > start and sessions[back - 1] == sessions[row]:
        back -= 1
    if back > start:
        return back
    forward = row
    while forward < end and sessions[forward] == sessions[row]:
        forward += 1
    return forward


@dataclass(frozen=True, slots=True)
class HalvingReport:
    survivors: tuple[Evaluation, ...]
    rungs: tuple[dict[str, float], ...]      # per rung: rows used, candidates in, candidates kept
    trials: int
    rejected_for_costs: int
    budget_exhausted: bool


def successive_halving(sf: SessionFrame, specs: Sequence[IntradaySpec], costs: BacktestConfig,
                       counter: TrialCounter, *, start: int, end: int, round_trip_points: float,
                       max_trials: int, eta: int = 3, rungs: int = 3, min_trades: int = 20,
                       context: Mapping[str, pd.Series] | None = None) -> HalvingReport:
    """Spend few trials on weak candidates: test all on a little data, the best third on more, and so on.

    Rung ``k`` uses the EARLIEST ``1 / eta**(rungs-1-k)`` share of rows [start, end),
    so later rungs only add data the earlier ones never saw. Setups whose target
    is under three round-trip costs are rejected before any backtest: that costs
    no trial. Only candidates with a positive score advance.
    """
    if eta < 2 or rungs < 1 or max_trials < 1 or end <= start:
        raise ValueError("Require eta >= 2, rungs >= 1, a positive budget and a nonempty window")
    session = counter.session(sf.dataset_id, "successive_halving")
    alive = [spec for spec in specs if not too_small_for_costs(sf, spec, round_trip_points)]
    rejected = len(specs) - len(alive)
    log: list[dict[str, float]] = []
    evaluations: list[Evaluation] = []
    exhausted = False
    for rung in range(rungs):
        share = 1.0 / eta ** (rungs - 1 - rung)
        rows = _session_start(sf, start + max(1, int((end - start) * share)), start, end)
        # The sample requirement shrinks with the data: a fixed minimum on a small rung
        # would eliminate every once-a-day strategy regardless of its quality.
        rung_min_trades = max(5, math.ceil(min_trades * share))
        evaluations = []
        for spec in alive:
            if session.trials >= max_trials:
                exhausted = True
                break
            evaluations.append(evaluate(sf, spec, costs, session, start, rows, context=context,
                                        min_trades=rung_min_trades))
        ranked = sorted((item for item in evaluations if item.score > 0), key=lambda item: -item.score)
        keep = ranked if rung == rungs - 1 else ranked[: max(1, math.ceil(len(alive) / eta))]
        log.append({"rung": rung, "rows": rows - start, "candidates": len(alive), "evaluated": len(evaluations),
                    "kept": len(keep)})
        evaluations = keep
        alive = [item.spec for item in keep]
        if exhausted or not alive:
            break
    return HalvingReport(tuple(evaluations), tuple(log), session.trials, rejected, exhausted)


def neighbours(spec: IntradaySpec, factors: tuple[float, ...] = (0.8, 1.25)) -> tuple[IntradaySpec, ...]:
    """The spec with one numeric knob at a time moved down and up. Direction flags are left alone."""
    flags = {"reversion", "fade", "continuation", "kind"}
    result = []
    for key, value in spec.params:
        if key in flags or value == 0:
            continue
        for factor in factors:
            moved = tuple(sorted({**dict(spec.params), key: value * factor}.items()))
            result.append(replace(spec, name=f"{spec.name}~{key}x{factor:g}", params=moved))
    for field in ("stop_atr", "target_atr"):
        value = getattr(spec.exits, field)
        if value <= 0:
            continue
        for factor in factors:
            try:
                exits = replace(spec.exits, **{field: value * factor})
            except ValueError:
                continue                     # e.g. a target pulled inside the partial take-profit
            result.append(replace(spec, name=f"{spec.name}~{field}x{factor:g}", exits=exits))
    return tuple(result)


@dataclass(frozen=True, slots=True)
class Plateau:
    score: float               # share of neighbours that are profitable
    relative_median: float     # median neighbour return / the centre's return
    neighbours: int
    centre_return: float


def plateau_score(sf: SessionFrame, spec: IntradaySpec, costs: BacktestConfig, counter: TrialCounter,
                  *, start: int, end: int, context: Mapping[str, pd.Series] | None = None) -> Plateau:
    """Prefer a parameter region where the neighbours also work over a sharp peak."""
    session = counter.session(sf.dataset_id, "plateau")
    centre = evaluate(sf, spec, costs, session, start, end, context=context)
    around = [evaluate(sf, other, costs, session, start, end, context=context).total_return
              for other in neighbours(spec)]
    if not around:
        return Plateau(0.0, 0.0, 0, centre.total_return)
    relative = float(np.median(around) / centre.total_return) if centre.total_return > 0 else 0.0
    return Plateau(float(np.mean(np.asarray(around) > 0)), relative, len(around), centre.total_return)


def near_miss_mutations(spec: IntradaySpec, checks: Mapping[str, bool]) -> tuple[IntradaySpec, ...]:
    """Targeted variants of a strategy that failed exactly one gate; nothing otherwise.

    * failed only on costs  -> fewer, larger trades (wider target, stricter entry);
    * failed only on sample -> more trades (looser entry);
    * failed only on regime consistency -> restrict to a volatility band;
    * failed only on period stability   -> trade with the higher-timeframe trend.
    """
    failed = [name for name, ok in checks.items() if not ok]
    if len(failed) != 1:
        return ()
    gate, params = failed[0], dict(spec.params)

    def scaled(factor: float) -> list[IntradaySpec]:
        out = []
        for key in ("or_minutes", "band_atr", "min_gap_atr", "min_move_atr"):
            if key in params:
                moved = tuple(sorted({**params, key: params[key] * factor}.items()))
                out.append(replace(spec, name=f"{spec.name}>{key}x{factor:g}", params=moved))
        return out

    if gate == "cost_stress":
        target = spec.exits.target_atr * 1.5 if spec.exits.target_atr > 0 else spec.exits.stop_atr * 3.0
        wider = replace(spec, name=f"{spec.name}>target{target:g}", exits=replace(spec.exits, target_atr=target))
        return (wider, *scaled(1.5))
    if gate == "sample_size":
        return tuple(scaled(0.67))
    if gate == "regime_consistency":
        return tuple(replace(spec, name=f"{spec.name}>vol{low:g}-{high:g}",
                             filters=(*spec.filters, ("atr_percentile", (("high", high), ("low", low)))))
                     for low, high in ((0.0, 0.5), (0.5, 1.0)))
    if gate == "period_stability":
        return tuple(replace(spec, name=f"{spec.name}>trend{bars}",
                             filters=(*spec.filters, ("htf_trend", (("bars", float(bars)),))))
                     for bars in (100, 300))
    return ()
