"""Rolling walk-forward validation with a regime-coverage requirement.

Each fold re-selects a strategy on its training window only, then trades it,
frozen, on the following test window. Out-of-sample trades are attributed to
the market state of their entry day (see ``market_state``), which is fixed
before that day starts. A strategy set passes only if its
out-of-sample evidence spans at least ``min_regimes`` regimes with enough trades
in each, and is profitable in a sufficient share of them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..backtest import BacktestConfig
from ..dsl import StrategySpec
from ..regime import REGIMES, RegimeConfig, classify_regimes
from .evaluation import WindowResult, evaluate_window
from .holdout import ResearchFrame, timeframe_delta
from .ledger import period_returns
from .market_state import MARKET_STATES, daily_market_states
from .trials import TrialCounter


@dataclass(frozen=True, slots=True)
class WalkForwardConfig:
    train_bars: int
    test_bars: int
    purge_bars: int = 24
    warmup_bars: int = 1_000
    min_folds: int = 4
    min_train_trades: int = 20
    min_regimes: int = 4
    min_trades_per_regime: int = 20
    min_positive_regime_fraction: float = 0.75
    # False trades the best-scoring candidate even when its training result is
    # negative: used to evaluate one fixed, pre-specified strategy in every fold.
    require_positive_training: bool = True
    # "daily_state": market state of the entry day, fixed before the day starts and
    # independent of the entry signal (owner-approved after the phase 2 calibration).
    # "bar_signal": the legacy bar-level classifier at the signal bar.
    regime_model: str = "daily_state"

    def __post_init__(self) -> None:
        if self.regime_model not in {"daily_state", "bar_signal"}:
            raise ValueError("regime_model must be 'daily_state' or 'bar_signal'")
        if min(self.train_bars, self.test_bars, self.min_folds, self.min_regimes,
               self.min_trades_per_regime) < 1 or min(self.purge_bars, self.warmup_bars,
                                                      self.min_train_trades) < 0:
            raise ValueError("Walk-forward sizes must be positive (purge/warm-up non-negative)")
        if self.min_regimes > len(REGIMES):
            raise ValueError(f"The regime classifier defines only {len(REGIMES)} regimes")
        if not 0.0 < self.min_positive_regime_fraction <= 1.0:
            raise ValueError("min_positive_regime_fraction must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class Fold:
    number: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def build_folds(total_bars: int, config: WalkForwardConfig) -> tuple[Fold, ...]:
    """Rolling folds with disjoint, contiguous test windows and a purge gap after training."""
    folds: list[Fold] = []
    train_start = 0
    while True:
        train_end = train_start + config.train_bars
        test_start = train_end + config.purge_bars
        test_end = test_start + config.test_bars
        if test_end > total_bars:
            break
        folds.append(Fold(len(folds) + 1, train_start, train_end, test_start, test_end))
        train_start += config.test_bars
    return tuple(folds)


@dataclass(frozen=True, slots=True)
class RegimeEvidence:
    trades: int
    expectancy: float | None
    total_return: float
    sufficient: bool
    positive: bool


@dataclass(frozen=True, slots=True)
class RegimeGate:
    regimes: dict[str, RegimeEvidence]
    covered: int
    positive: int
    coverage_pass: bool
    consistency_pass: bool


def regime_gate(returns: np.ndarray, regimes: Sequence[str], config: WalkForwardConfig,
                names: Sequence[str] = ()) -> RegimeGate:
    """Coverage and consistency of trade returns across regimes. 'unknown' never counts.

    Works with any label set. ``names`` only adds empty rows for regimes that
    exist in the model but received no trade.
    """
    returns = np.asarray(returns, dtype=float)
    labels = np.asarray(list(regimes), dtype=object)
    if returns.shape != labels.shape:
        raise ValueError("Every trade needs exactly one regime label")
    evidence: dict[str, RegimeEvidence] = {}
    for regime in sorted((set(labels.tolist()) | set(names)) - {"unknown"}):
        values = returns[labels == regime]
        sufficient = len(values) >= config.min_trades_per_regime
        expectancy = float(values.mean()) if len(values) else None
        evidence[regime] = RegimeEvidence(int(len(values)), expectancy, float(values.sum()), sufficient,
                                          bool(sufficient and expectancy is not None and expectancy > 0))
    covered = sum(item.sufficient for item in evidence.values())
    positive = sum(item.positive for item in evidence.values())
    coverage = covered >= config.min_regimes
    return RegimeGate(evidence, covered, positive, coverage,
                      bool(coverage and positive / covered >= config.min_positive_regime_fraction))


@dataclass(frozen=True, slots=True)
class FoldResult:
    fold: Fold
    selected: str | None
    train_trades: int
    train_score: float | None
    test_trades: int
    test_return_sum: float


@dataclass(frozen=True, slots=True)
class WalkForwardReport:
    dataset_id: str
    folds: tuple[FoldResult, ...]
    oos_returns: np.ndarray
    oos_exit_ns: np.ndarray
    oos_regimes: tuple[str, ...]
    daily_returns: np.ndarray
    regime_gate: RegimeGate
    checks: dict[str, bool]
    trials_recorded: int
    funnel: dict[str, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return all(self.checks.values())


def _train_score(result: WindowResult, minimum_trades: int, require_positive: bool = True) -> float | None:
    """t-statistic of the mean trade return; None when the sample is ineligible."""
    if result.trades < max(2, minimum_trades):
        return None
    deviation = float(result.returns.std(ddof=1))
    mean = float(result.returns.mean())
    if deviation <= 0 or (require_positive and mean <= 0):
        return None
    return mean / deviation * float(np.sqrt(result.trades))


def walk_forward(data: ResearchFrame, candidates: Sequence[StrategySpec], costs: BacktestConfig,
                 counter: TrialCounter, config: WalkForwardConfig,
                 regime_config: RegimeConfig | None = None) -> WalkForwardReport:
    """Run the walk-forward. Every training and test backtest is counted as a trial."""
    if not isinstance(data, ResearchFrame):
        raise TypeError("walk_forward only accepts a ResearchFrame; the holdout is never walked")
    if not candidates:
        raise ValueError("At least one candidate strategy is required")
    folds = build_folds(len(data.frame), config)
    if not folds:
        raise ValueError("Not enough research data for a single walk-forward fold")
    if config.regime_model == "daily_state":
        # The entry day's own label: it was fixed from earlier days before the day began.
        regimes, lag, names = daily_market_states(data.frame).to_numpy(), 0, MARKET_STATES
    else:
        # The bar-level regime known at the signal bar, i.e. the bar before the entry.
        regimes, lag, names = classify_regimes(data.frame, regime_config).to_numpy(), 1, REGIMES
    compounding = costs.point_value is None
    train_session = counter.session(data.dataset_id, "walk_forward_train")
    test_session = counter.session(data.dataset_id, "walk_forward_test")
    fold_results: list[FoldResult] = []
    oos_returns: list[np.ndarray] = []
    oos_exits: list[np.ndarray] = []
    oos_regimes: list[str] = []
    for fold in folds:
        best: tuple[float, StrategySpec, int] | None = None
        for strategy in candidates:
            trained = evaluate_window(data, strategy, fold.train_start, fold.train_end, costs,
                                      train_session, warmup_bars=config.warmup_bars)
            score = _train_score(trained, config.min_train_trades, config.require_positive_training)
            if score is not None and (best is None or score > best[0]):
                best = (score, strategy, trained.trades)
        if best is None:
            # Nothing qualified in-sample: stay flat. A skipped fold is evidence too.
            fold_results.append(FoldResult(fold, None, 0, None, 0, 0.0))
            continue
        tested = evaluate_window(data, best[1], fold.test_start, fold.test_end, costs, test_session,
                                 warmup_bars=config.warmup_bars)
        oos_returns.append(tested.returns)
        oos_exits.append(tested.exit_ns)
        oos_regimes.extend(str(regimes[index - lag]) for index in tested.entry_index)
        fold_results.append(FoldResult(fold, best[1].name, best[2], best[0], tested.trades,
                                       float(tested.returns.sum())))
    returns = np.concatenate(oos_returns) if oos_returns else np.empty(0)
    exits = np.concatenate(oos_exits) if oos_exits else np.empty(0, dtype=np.int64)
    stamps = data.frame["timestamp"].astype("int64").to_numpy()
    span_end = int(stamps[folds[-1].test_end - 1]) + int(timeframe_delta(data.timeframe).value)
    daily = period_returns(returns, exits, start_ns=int(stamps[folds[0].test_start]), end_ns=span_end,
                           compounding=compounding)
    gate = regime_gate(returns, oos_regimes, config, names)
    traded = sum(result.selected is not None for result in fold_results)
    checks = {"enough_folds": len(folds) >= config.min_folds,
              "oos_expectancy_positive": bool(len(returns) and returns.mean() > 0),
              "regime_coverage": gate.coverage_pass,
              "regime_consistency": gate.consistency_pass}
    return WalkForwardReport(
        dataset_id=data.dataset_id, folds=tuple(fold_results), oos_returns=returns, oos_exit_ns=exits,
        oos_regimes=tuple(oos_regimes), daily_returns=daily, regime_gate=gate, checks=checks,
        trials_recorded=train_session.trials + test_session.trials,
        funnel={"candidates": len(candidates), "folds": len(folds), "folds_with_selection": traded,
                "oos_trades": int(len(returns)), "regimes_covered": gate.covered,
                "regimes_positive": gate.positive, "passed": int(all(checks.values()))})
