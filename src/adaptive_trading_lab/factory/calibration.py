"""Gate calibration: measure power and false-positive rate before trusting or changing any gate.

Three experiments, from cheap and controlled to slow and realistic:

1. ``power_table``: single synthetic strategies with a KNOWN net edge (and
   zero-edge controls) are pushed through every stream-level gate.
2. ``selection_experiment``: the best of many strategies is picked and tested
   with DSR, using the raw trial count and the clustered effective count. This
   is what a search actually does, and where effective N can go wrong.
3. ``planted_breakout_pipeline``: a known pattern is planted in synthetic prices
   and a mixed candidate set runs through DSL -> engine -> walk-forward -> gates.

Everything here is synthetic except ``known_strategy_checks`` and
``catalog_effective_trials``, which use old, exhausted BTC/ETH research data
for calibration only and count every backtest they run.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ..backtest import BacktestConfig
from ..data import validate_ohlcv
from ..dsl import IndicatorSpec, Rule, StrategySpec
from ..fleet_models import fingerprint
from ..regime import REGIMES
from ..research_models import strategy_identity
from ..search import generate_candidates
from .effective_trials import cluster_returns
from .evaluation import evaluate_window
from .gates import GATE_ORDER, GateConfig, evaluate_gates
from .holdout import HoldoutLock, HoldoutRegistry, ResearchFrame, research_view, timeframe_delta
from .ledger import period_index, period_returns
from .stats import deflated_sharpe_ratio, probability_of_backtest_overfitting
from .store import FactoryStore
from .trials import TrialCounter
from .walkforward import WalkForwardConfig, walk_forward

SELECTION_VARIANTS = ("no_deflation", "raw_n", "raw_n_null_variance",
                      "effective_n_threshold", "effective_n_threshold_null_variance",
                      "effective_n_silhouette", "effective_n_silhouette_null_variance")


# --------------------------------------------------------------------------- 1. single strategies
@dataclass(frozen=True, slots=True)
class StreamScenario:
    """A synthetic strategy. ``edge`` is the NET mean trade return in units of trade volatility."""

    days: int
    trades: int
    edge: float
    regime_specific: bool = False   # the whole edge sits in two of the four regimes
    cost_ratio: float = 0.05        # one extra round-trip cost, in units of trade volatility
    sigma: float = 0.01
    periods_per_year: float = 365.0

    @property
    def annual_sharpe(self) -> float:
        """True annualized Sharpe implied by the per-trade edge and the trade frequency."""
        return self.edge * math.sqrt(self.trades * self.periods_per_year / self.days)


def regime_path(days: int, rng: np.random.Generator, persistence: float = 0.95) -> np.ndarray:
    """A persistent four-state regime per day (mean run length 1 / (1 - persistence))."""
    path = np.empty(days, dtype=np.int64)
    path[0] = rng.integers(len(REGIMES))
    switch = rng.random(days) > persistence
    jumps = rng.integers(1, len(REGIMES), size=days)
    for day in range(1, days):
        path[day] = (path[day - 1] + jumps[day]) % len(REGIMES) if switch[day] else path[day - 1]
    return path


def synthetic_stream(scenario: StreamScenario, rng: np.random.Generator
                     ) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """(net trade returns, exit day per trade, regime per trade, daily return stream)."""
    regimes = regime_path(scenario.days, rng)
    day = np.sort(rng.integers(0, scenario.days, size=scenario.trades))
    noise = rng.standard_t(4, size=scenario.trades) / math.sqrt(2.0)   # fat tails, unit variance
    edge = np.full(scenario.trades, scenario.edge)
    if scenario.regime_specific:
        edge = np.where(regimes[day] < 2, 2.0 * scenario.edge, 0.0)
    returns = scenario.sigma * (edge + noise)
    daily = np.bincount(day, weights=returns, minlength=scenario.days)
    return returns, day, [REGIMES[index] for index in regimes[day]], daily


def power_table(scenarios: Sequence[StreamScenario], trial_counts: Sequence[int], *, repetitions: int,
                seed: int, config: GateConfig | None = None) -> list[dict[str, Any]]:
    """Pass rate of every gate, and of the whole gate set, per scenario and trial count.

    For ``edge == 0`` the overall pass rate is the per-strategy false-positive
    rate; for ``edge > 0`` it is the power.
    """
    rows = []
    for number, scenario in enumerate(scenarios):
        rng = np.random.default_rng([seed, number])
        streams = [synthetic_stream(scenario, rng) for _ in range(repetitions)]
        for trials in trial_counts:
            passed, without_dsr, without_regime = 0, 0, 0
            per_gate: Counter[str] = Counter()
            first: Counter[str] = Counter()
            for returns, day, regimes, daily in streams:
                result = evaluate_gates(returns, day, regimes, daily, trial_count=trials, config=config,
                                        extra_cost_per_trade=scenario.cost_ratio * scenario.sigma)
                passed += result.passed
                without_dsr += all(ok for name, ok in result.checks.items() if name != "dsr")
                without_regime += all(ok for name, ok in result.checks.items()
                                      if not name.startswith("regime_"))
                per_gate.update(name for name, ok in result.checks.items() if ok)
                if result.first_failure:
                    first[result.first_failure] += 1
            rows.append({
                "days": scenario.days, "trades": scenario.trades, "edge_per_trade": scenario.edge,
                "true_annual_sharpe": round(scenario.annual_sharpe, 3),
                "regime_specific": scenario.regime_specific, "trial_count": trials,
                "pass_rate": passed / repetitions, "pass_rate_without_dsr": without_dsr / repetitions,
                "pass_rate_without_regime_gates": without_regime / repetitions,
                "gate_pass_rate": {name: per_gate[name] / repetitions for name in GATE_ORDER},
                "first_failing_gate": {name: first[name] / repetitions for name in GATE_ORDER if first[name]},
                "repetitions": repetitions})
    return rows


# --------------------------------------------------------------------------- 2. selection
@dataclass(frozen=True, slots=True)
class SelectionScenario:
    """A search: ``strategies`` variants built from ``groups`` independent ideas.

    Variants of the same idea correlate ``pair_correlation`` with each other.
    ``planted_sharpe_annual`` > 0 gives every variant of idea 0 a true edge.
    """

    strategies: int
    groups: int
    pair_correlation: float
    days: int = 670
    planted_sharpe_annual: float = 0.0
    periods_per_year: float = 365.0


def selection_cohort(scenario: SelectionScenario, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(days x strategies return matrix, group of each strategy)."""
    if scenario.strategies % scenario.groups or not 0.0 <= scenario.pair_correlation < 1.0:
        raise ValueError("strategies must be a multiple of groups and pair_correlation in [0, 1)")
    group = np.repeat(np.arange(scenario.groups), scenario.strategies // scenario.groups)
    loading = math.sqrt(scenario.pair_correlation)
    ideas = rng.standard_normal((scenario.days, scenario.groups))
    matrix = loading * ideas[:, group] + math.sqrt(1.0 - loading ** 2) * rng.standard_normal(
        (scenario.days, scenario.strategies))
    matrix[:, group == 0] += scenario.planted_sharpe_annual / math.sqrt(scenario.periods_per_year)
    return 0.01 * matrix, group


def selection_experiment(scenario: SelectionScenario, *, repetitions: int, seed: int,
                         min_correlation: float = 0.5, threshold: float = 0.95) -> dict[str, Any]:
    """Pick the best Sharpe of a cohort and test it with raw-N and effective-N DSR.

    Without a planted edge every pass is a false positive (a family-wise one:
    the cohort produced a "discovery" from noise). With a planted edge, power is
    the share of cohorts whose winner is a truly skilled variant AND passes.
    Each count is tested with the default variance (cohort spread, floored at
    the null) and with the null variance alone.
    """
    rng = np.random.default_rng(seed)
    passes: Counter[str] = Counter()
    effective: dict[str, list[int]] = {"threshold": [], "silhouette": []}

    def significant(stream: np.ndarray, trials: int, sharpes: np.ndarray | None, null_only: bool) -> bool:
        result = deflated_sharpe_ratio(stream, trial_count=trials, trial_sharpes=sharpes,
                                       null_variance_only=null_only)
        return result.probability is not None and result.probability >= threshold

    for _ in range(repetitions):
        matrix, group = selection_cohort(scenario, rng)
        sharpes = matrix.mean(axis=0) / matrix.std(axis=0, ddof=1)
        best = matrix[:, int(sharpes.argmax())]
        genuine = scenario.planted_sharpe_annual == 0.0 or group[int(sharpes.argmax())] == 0
        passes["no_deflation"] += genuine and significant(best, 1, None, False)
        passes["raw_n"] += genuine and significant(best, scenario.strategies, sharpes, False)
        passes["raw_n_null_variance"] += genuine and significant(best, scenario.strategies, None, True)
        for method in effective:
            clustered = cluster_returns(matrix, method=method, min_correlation=min_correlation)
            effective[method].append(clustered.clusters)
            passes[f"effective_n_{method}"] += genuine and significant(
                best, clustered.clusters, clustered.cluster_sharpes, False)
            passes[f"effective_n_{method}_null_variance"] += genuine and significant(
                best, clustered.clusters, None, True)
    return {"strategies": scenario.strategies, "independent_ideas": scenario.groups,
            "pair_correlation": scenario.pair_correlation, "days": scenario.days,
            "planted_sharpe_annual": scenario.planted_sharpe_annual,
            "measures": "power" if scenario.planted_sharpe_annual else "family_wise_false_positive_rate",
            "pass_rate": {name: passes[name] / repetitions for name in SELECTION_VARIANTS},
            "mean_effective_n": {method: float(np.mean(values)) for method, values in effective.items()},
            "repetitions": repetitions}


# --------------------------------------------------------------------------- 3. end to end
SYNTHETIC_MARKET = "SYNTHBRK"


def planted_breakout_frame(bars: int, seed: int, *, drift_per_bar: float, channel: int = 24,
                           hold: int = 12, sigma: float = 0.006) -> pd.DataFrame:
    """Hourly prices that drift for ``hold`` bars after a close breaks its ``channel``-bar range.

    ``drift_per_bar`` is the planted edge (log return per bar, in the breakout's
    direction); 0 gives a pure random walk with identical noise.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=bars)
    spread = np.abs(rng.normal(0.002, 0.001, size=bars))
    close, high, low, open_ = (np.empty(bars) for _ in range(4))
    direction, remaining, price = 0, -hold, 30_000.0
    for bar in range(bars):
        open_[bar] = price
        price *= math.exp(noise[bar] + (direction * drift_per_bar if remaining > 0 else 0.0))
        remaining -= 1
        close[bar] = price
        high[bar] = max(open_[bar], price) * (1.0 + spread[bar])
        low[bar] = min(open_[bar], price) * (1.0 - spread[bar])
        # A new event needs a quiet period after the previous drift; otherwise the
        # drift itself keeps breaking the range and the pattern feeds on itself.
        if bar >= channel and remaining <= -hold:
            if price > high[bar - channel:bar].max():
                direction, remaining = 1, hold
            elif price < low[bar - channel:bar].min():
                direction, remaining = -1, hold
    return validate_ohlcv(pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=bars, freq="h", tz="UTC"),
        "open": open_, "high": high, "low": low, "close": close,
        "volume": rng.lognormal(8.0, 0.4, size=bars)}))


def _breakout(channel: int, stop: float, target: float, hold: int) -> StrategySpec:
    price = IndicatorSpec("price", field="close")
    return StrategySpec(
        name=f"planted_breakout_{channel}_{stop:g}_{target:g}_{hold}", family="planted_breakout",
        long_entry_all=(Rule(price, "gt", IndicatorSpec("donchian_high", channel, shift=1)),),
        short_entry_all=(Rule(price, "lt", IndicatorSpec("donchian_low", channel, shift=1)),),
        stop_atr=stop, target_atr=target, max_holding_bars=hold, max_holding_minutes=hold * 60)


def _intraday(spec: StrategySpec) -> StrategySpec:
    return replace(spec, max_holding_bars=min(spec.max_holding_bars, 23),
                   max_holding_minutes=min(spec.max_holding_minutes, 1_380))


def pipeline_candidates(decoys_per_family: int = 8) -> tuple[StrategySpec, ...]:
    """Variants of the planted breakout plus unrelated catalog strategies as decoys."""
    planted = [_breakout(channel, stop, target, 12)
               for channel in (18, 24, 36) for stop in (2.0, 3.0) for target in (3.0, 5.0)]
    wanted = ("ema_rsi_trend", "bollinger_mean_reversion", "momentum_trend", "vwap_reversion")
    families: dict[str, list[StrategySpec]] = {name: [] for name in wanted}
    for spec in generate_candidates():
        if spec.family in families:
            families[spec.family].append(spec)
    decoys = []
    for name in wanted:   # evenly spaced through each family's parameter grid, fully deterministic
        for index in np.linspace(0, len(families[name]) - 1, decoys_per_family).astype(int):
            decoys.append(_intraday(families[name][index]))
    return tuple(planted + decoys)


def _synthetic_view(frame: pd.DataFrame, store: FactoryStore) -> ResearchFrame:
    last = frame["timestamp"].iloc[-1] + pd.Timedelta(hours=1)
    lock = HoldoutLock(market=SYNTHETIC_MARKET, start_utc=last.isoformat(), end_utc=None,
                       pristine_from_utc=last.isoformat(), locked_at=last.isoformat(),
                       note="synthetic calibration data; nothing real is locked")
    return research_view(frame, SYNTHETIC_MARKET, "1h", HoldoutRegistry((lock,)), store)


def cohort_matrix(data: ResearchFrame, candidates: Sequence[StrategySpec], costs: BacktestConfig,
                  counter: TrialCounter, start: int, end: int, *, source: str) -> np.ndarray:
    """(days x candidates) daily returns of every candidate on rows [start, end). Each run is a trial."""
    stamps = data.frame["timestamp"].astype("int64").to_numpy()
    start_ns = int(stamps[start])
    end_ns = int(stamps[end - 1]) + int(timeframe_delta(data.timeframe).value)
    session = counter.session(data.dataset_id, source)
    columns = []
    for strategy in candidates:
        result = evaluate_window(data, strategy, start, end, costs, session)
        columns.append(period_returns(result.returns, result.exit_ns, start_ns=start_ns, end_ns=end_ns,
                                      compounding=False))
    return np.column_stack(columns)


def _round_trip_cost(costs: BacktestConfig) -> float:
    """What a doubling of percentage costs removes from each trade: one more round trip."""
    return 2.0 * (costs.fee_bps + costs.slippage_bps) / 10_000.0


def _daily_sharpe(daily: np.ndarray) -> float:
    deviation = float(daily.std(ddof=1)) if len(daily) > 1 else 0.0
    return float(daily.mean() / deviation) if deviation > 0 else 0.0


def register_cohort(data: ResearchFrame, candidates: Sequence[StrategySpec], matrix: np.ndarray,
                    counter: TrialCounter, raw_before: int, *, min_correlation: float = 0.5
                    ) -> tuple[int, int, int]:
    """Cluster a cohort's return streams and record how many independent trials it really was.

    Every backtest counted since ``raw_before`` re-ran one of these candidates,
    so all of them are covered by the cohort's cluster count. Returns the
    dataset's (raw trial count, global effective trial count, cohort clusters).
    """
    raw_trials = counter.count(data.dataset_id)
    covered = raw_trials - raw_before
    clusters = cluster_returns(matrix, method="threshold", min_correlation=min_correlation).clusters
    cohort_id = fingerprint([[strategy_identity(spec) for spec in candidates], raw_before, covered])
    counter.register_cohort(data.dataset_id, cohort_id, covered_raw=covered, effective=min(clusters, covered),
                            detail=f"threshold clustering, min_correlation={min_correlation}, "
                                   f"{len(candidates)} candidates")
    return raw_trials, counter.effective_count(data.dataset_id), clusters


def run_pipeline(data: ResearchFrame, candidates: Sequence[StrategySpec], costs: BacktestConfig,
                 store: FactoryStore, config: WalkForwardConfig, *, gate_config: GateConfig | None = None,
                 pbo_blocks: int = 10) -> dict[str, Any]:
    """Walk-forward, cohort statistics and every stream-level gate, with a funnel."""
    counter = TrialCounter(store)
    raw_before = counter.count(data.dataset_id)
    report = walk_forward(data, candidates, costs, counter, config)
    first, last = report.folds[0].fold.test_start, report.folds[-1].fold.test_end
    matrix = cohort_matrix(data, candidates, costs, counter, first, last, source="cohort_matrix")
    raw_trials, effective_trials, clusters = register_cohort(data, candidates, matrix, counter, raw_before)
    stamps = data.frame["timestamp"].astype("int64").to_numpy()
    days = period_index(report.oos_exit_ns, start_ns=int(stamps[first]))
    spreads = matrix.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sharpes = np.where(spreads > 0, matrix.mean(axis=0) / spreads, 0.0)
    daily = report.daily_returns
    gates = evaluate_gates(report.oos_returns, days, report.oos_regimes, daily,
                           extra_cost_per_trade=_round_trip_cost(costs), trial_count=effective_trials,
                           raw_trial_count=raw_trials, config=gate_config)
    pbo = probability_of_backtest_overfitting(matrix, blocks=pbo_blocks)
    selected = [fold.selected for fold in report.folds if fold.selected]
    checks = dict(gates.checks)
    return {
        "dataset": data.dataset_id, "selected_strategies": dict(Counter(selected)),
        "oos_trades": int(len(report.oos_returns)),
        "oos_total_return": float(report.oos_returns.sum()),
        "oos_daily_sharpe": _daily_sharpe(daily),
        "checks": checks, "passed": all(checks.values()),
        "first_failing_gate": gates.first_failure,
        # The effective-N DSR decides the gate; the raw-N DSR is reported beside it.
        "dsr_effective": gates.dsr.probability, "dsr_raw": gates.dsr_raw.probability,
        # The pre-calibration default (cohort Sharpe spread), kept for comparison only.
        "dsr_raw_cohort_variance": deflated_sharpe_ratio(
            daily, trial_count=raw_trials, trial_sharpes=sharpes, null_variance_only=False).probability,
        "raw_trials": raw_trials, "effective_trials": effective_trials, "cohort_clusters": clusters,
        "pbo": pbo.pbo,
        "regimes": {name: {"trades": item.trades, "expectancy": item.expectancy}
                    for name, item in report.regime_gate.regimes.items()},
        "funnel": {"candidates": len(candidates), "folds": len(report.folds),
                   "folds_with_selection": len(selected), "oos_trades": int(len(report.oos_returns)),
                   "gates_passed": sum(checks.values()), "gates_total": len(checks),
                   "survivors": int(all(checks.values()))}}


def planted_breakout_pipeline(*, drift_per_bar: float, seed: int, directory: Path, bars: int = 12_000,
                              config: WalkForwardConfig | None = None) -> dict[str, Any]:
    """One end-to-end run on synthetic prices with a known planted breakout edge."""
    settings = config or WalkForwardConfig(train_bars=3_000, test_bars=1_500, warmup_bars=500)
    frame = planted_breakout_frame(bars, seed, drift_per_bar=drift_per_bar)
    with FactoryStore(Path(directory) / f"calibration-{seed}-{drift_per_bar:g}.sqlite3") as store:
        result = run_pipeline(_synthetic_view(frame, store), pipeline_candidates(), BacktestConfig(),
                              store, settings)
    planted = sum(count for name, count in result["selected_strategies"].items()
                  if name.startswith("planted_breakout"))
    return {**result, "drift_per_bar": drift_per_bar, "seed": seed,
            "planted_family_selection_share": planted / max(1, result["funnel"]["folds_with_selection"])}


# --------------------------------------------------------------------------- real, exhausted data
def known_strategies() -> tuple[StrategySpec, ...]:
    """Textbook parameterizations, fixed in advance: nothing here was tuned on any data."""
    price = IndicatorSpec("price", field="close")
    return (
        _breakout(24, 2.0, 3.0, 23),
        StrategySpec(name="known_ema_20_100_trend", family="known",
                     long_entry_all=(Rule(IndicatorSpec("ema", 20), "cross_above", IndicatorSpec("ema", 100)),),
                     short_entry_all=(Rule(IndicatorSpec("ema", 20), "cross_below", IndicatorSpec("ema", 100)),),
                     stop_atr=2.0, target_atr=3.0, max_holding_bars=23, max_holding_minutes=1_380),
        StrategySpec(name="known_bollinger_20_2_reversion", family="known",
                     long_entry_all=(Rule(price, "cross_below", IndicatorSpec("bollinger_lower", 20, multiplier=2.0)),),
                     short_entry_all=(Rule(price, "cross_above", IndicatorSpec("bollinger_upper", 20, multiplier=2.0)),),
                     stop_atr=2.0, target_atr=1.5, max_holding_bars=23, max_holding_minutes=1_380),
    )


def known_strategy_checks(data: ResearchFrame, store: FactoryStore, costs: BacktestConfig,
                          config: WalkForwardConfig | None = None) -> list[dict[str, Any]]:
    """Run each well-known strategy, fixed, through the pipeline on real research data."""
    settings = config or WalkForwardConfig(train_bars=4_000, test_bars=1_500, min_train_trades=0,
                                           require_positive_training=False)
    cohort = known_strategies()
    counter = TrialCounter(store)
    raw_before = counter.count(data.dataset_id)
    reports = [walk_forward(data, (strategy,), costs, counter, settings) for strategy in cohort]
    first, last = reports[0].folds[0].fold.test_start, reports[0].folds[-1].fold.test_end
    stamps = data.frame["timestamp"].astype("int64").to_numpy()
    matrix = cohort_matrix(data, cohort, costs, counter, first, last, source="known_strategy_cohort")
    raw_trials, effective_trials, _ = register_cohort(data, cohort, matrix, counter, raw_before)
    rows = []
    for strategy, report in zip(cohort, reports):
        daily = report.daily_returns
        gates = evaluate_gates(report.oos_returns, period_index(report.oos_exit_ns, start_ns=int(stamps[first])),
                               report.oos_regimes, daily, extra_cost_per_trade=_round_trip_cost(costs),
                               trial_count=effective_trials, raw_trial_count=raw_trials)
        rows.append({"dataset": data.dataset_id, "strategy": strategy.name, "folds": len(report.folds),
                     "oos_trades": int(len(report.oos_returns)),
                     "oos_total_return": float(report.oos_returns.sum()),
                     "oos_annual_sharpe": _daily_sharpe(daily) * math.sqrt(365.0),
                     "checks": dict(gates.checks), "first_failing_gate": gates.first_failure,
                     "dsr_no_deflation": deflated_sharpe_ratio(daily, trial_count=1).probability,
                     "dsr_raw": gates.dsr_raw.probability, "raw_trials": raw_trials,
                     "dsr_effective": gates.dsr.probability, "effective_trials": effective_trials,
                     "regimes": {name: {"trades": item.trades, "expectancy": item.expectancy}
                                 for name, item in report.regime_gate.regimes.items()}})
    return rows


def catalog_effective_trials(data: ResearchFrame, store: FactoryStore, costs: BacktestConfig, *,
                             sample: int, seed: int, min_correlations: Sequence[float] = (0.3, 0.5, 0.7)
                             ) -> dict[str, Any]:
    """How many independent trials a random sample of the legacy catalog really is."""
    catalog = list(generate_candidates())
    rng = np.random.default_rng(seed)
    chosen = [_intraday(catalog[index]) for index in sorted(rng.choice(len(catalog), size=sample, replace=False))]
    matrix = cohort_matrix(data, chosen, costs, TrialCounter(store), 1_000, len(data.frame),
                           source="catalog_effective_trials")
    output: dict[str, Any] = {"dataset": data.dataset_id, "sampled_strategies": sample,
                              "families": dict(Counter(spec.family for spec in chosen)),
                              "days": int(matrix.shape[0]), "threshold": {}}
    for level in min_correlations:
        clustered = cluster_returns(matrix, method="threshold", min_correlation=level)
        output["threshold"][str(level)] = {"effective_trials": clustered.clusters,
                                           "ratio": clustered.clusters / sample,
                                           "never_traded": clustered.inactive}
    silhouette = cluster_returns(matrix, method="silhouette")
    output["silhouette"] = {"effective_trials": silhouette.clusters, "ratio": silhouette.clusters / sample}
    output["pbo"] = probability_of_backtest_overfitting(matrix, blocks=10).pbo
    return output
