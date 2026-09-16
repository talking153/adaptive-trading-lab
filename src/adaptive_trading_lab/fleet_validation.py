"""Predeclared, per-bot internal validation. Final holdout values are never loaded."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import islice
from pathlib import Path
from statistics import NormalDist
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .backtest import BacktestConfig, run_backtest
from .compiler import CompiledStrategy, compile_strategy
from .dsl import StrategySpec
from .fleet import _discovery_artifact, _publish, _snapshot, traversal_index
from .fleet_models import (FleetBot, canonical_json, fingerprint, strategy_from_dict,
                           strategy_semantics)
from .fleet_registry import FleetRegistry, utc_now
from .search import generate_candidates

PROTOCOL_VERSION = "fixed-bot-internal-oos-v1"
LEGACY_SPEC_COUNT = 10_000
LEGACY_TRIAL_FLOOR = 100_000  # Known strategy/market/regime evaluation slots, conservatively counted.


@dataclass(frozen=True, slots=True)
class ValidationProtocol:
    reserve_bars: int = 4_320
    folds: int = 12
    purge_bars: int = 24
    warmup_bars: int = 1_000
    batch_size: int = 48
    finalists: int = 3
    seed: int = 19

    def __post_init__(self) -> None:
        if self.reserve_bars < 4_320 or self.folds < 12 or self.reserve_bars % self.folds:
            raise ValueError("Require at least 4,320 reserve bars and >=12 equal disjoint folds")
        if self.reserve_bars // self.folds < 48 or self.reserve_bars % 24:
            raise ValueError("Folds must contain >=48 bars and reserve must contain whole 24-hour bins")
        if self.purge_bars < 24 or self.warmup_bars < 1_000:
            raise ValueError("Require >=24 purge bars and >=1,000 causal warmup bars")
        if not 1 <= self.batch_size <= 256 or not 1 <= self.finalists <= 10:
            raise ValueError("Bounded experiment requires batch 1..256 and finalists 1..10")


def _fleet_spec(spec: StrategySpec) -> StrategySpec:
    return replace(spec, max_holding_bars=min(spec.max_holding_bars, 23),
                   max_holding_minutes=min(spec.max_holding_minutes, 1_380))


@lru_cache(maxsize=1)
def legacy_semantics() -> frozenset[str]:
    return frozenset(fingerprint(strategy_semantics(_fleet_spec(spec)))
                     for spec in islice(generate_candidates(), LEGACY_SPEC_COUNT))


def _finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def return_metrics(values: Iterable[float]) -> dict[str, Any]:
    returns = np.asarray(list(values), dtype=float)
    if not np.isfinite(returns).all() or (returns <= -1).any():
        return {"trades": len(returns), "total_return": None, "profit_factor": None,
                "max_drawdown": None, "expectancy": None, "invalid_returns": True}
    curve = np.r_[1., np.cumprod(1. + returns)]
    gains, losses = returns[returns > 0].sum(), -returns[returns < 0].sum()
    return _finite({"trades": len(returns), "total_return": float(curve[-1] - 1.),
                    "profit_factor": float(gains / losses) if losses > 0 else None,
                    "max_drawdown": float(np.max(1. - curve / np.maximum.accumulate(curve))),
                    "expectancy": float(returns.mean()) if len(returns) else 0.})


def daily_returns(hourly: Iterable[float]) -> np.ndarray:
    values = np.asarray(list(hourly), dtype=float)
    complete = len(values) // 24 * 24
    return np.prod(1. + values[:complete].reshape(-1, 24), axis=1) - 1.


def evaluate_segment(data: pd.DataFrame, bot: FleetBot, start: int, end: int,
                     costs: BacktestConfig, warmup_bars: int) -> dict[str, Any]:
    """Flat boundaries; only test trades count. Warmup supplies causal indicators."""
    context_start = max(0, start - warmup_bars)
    context = data.iloc[context_start:end].reset_index(drop=True)
    local_start = start - context_start
    compiled = compile_strategy(bot.strategy, context)
    long_entry, short_entry = compiled.long_entry.copy(), compiled.short_entry.copy()
    # A close signal immediately preceding the first test bar can execute at its open.
    signal_start = max(0, local_start - 1)
    # Stop new signals early enough for the strict holding limit to flatten the fold.
    cutoff = len(context) - bot.strategy.max_holding_bars
    for entries in (long_entry, short_entry):
        entries.iloc[:signal_start] = False
        entries.iloc[cutoff:] = False
    masked = CompiledStrategy(long_entry, short_entry, compiled.atr)
    result = run_backtest(context, bot.strategy, masked, costs)
    hourly = np.zeros(end - start)
    trades = []
    for trade in result.trades:
        if not local_start <= trade.entry_index <= trade.exit_index < len(context):
            raise RuntimeError("Warmup/cross-boundary trade leaked into a validation fold")
        if trade.exit_reason == "end_of_data":
            raise RuntimeError("Fold did not flatten within the declared holding limit")
        offset = trade.exit_index - local_start
        hourly[offset] = (1. + hourly[offset]) * (1. + trade.net_return) - 1.
        trades.append({"entry_utc": context.timestamp.iloc[trade.entry_index].isoformat(),
                       "exit_utc": context.timestamp.iloc[trade.exit_index].isoformat(),
                       "return": trade.net_return, "exit_reason": trade.exit_reason})
    returns = [trade["return"] for trade in trades]
    return _finite({"bot_id": bot.bot_id, "spec_sha256": fingerprint(bot.identity),
                    "span": _snapshot(data.iloc[start:end], bot.market).to_dict(),
                    "warmup_start_utc": context.timestamp.iloc[0].isoformat(),
                    "metrics": return_metrics(returns), "returns": returns,
                    "hourly_returns": hourly.tolist(), "trades": trades,
                    "flat_start": True, "flat_end": True,
                    "drawdown_basis": "closed_trade_equity", "costs": asdict(costs)})


def dsr_evidence(returns: np.ndarray, trial_count: int, training_sharpes: list[float]) -> dict[str, Any]:
    """DSR moment correction with a conservative null variance/serial penalty.

    Uses equally spaced 24-hour realized-return bins, not irregular trade samples.
    Empirical cross-trial SR variance is estimated from all training candidates;
    the null sampling-variance floor prevents a tiny cohort suppressing multiplicity.
    This remains an approximation, not a guarantee of future performance.
    """
    evidence: dict[str, Any] = {"probability": None, "trial_count": trial_count,
        "samples": len(returns), "method": "moment_DSR_24h_realized_with_positive_serial_inflation",
        "training_cohort_size": len(training_sharpes), "reason": "insufficient_dsr_evidence"}
    if len(returns) < 60 or len(training_sharpes) < 2 or not np.isfinite(returns).all():
        return evidence
    std = float(returns.std(ddof=1))
    if std <= 0 or trial_count < 2:
        return evidence
    centered = returns - returns.mean()
    m2 = float(np.mean(centered ** 2))
    serial = 1. + 2. * sum(max(0., float(np.mean(centered[:-lag] * centered[lag:]) / m2))
                           * (1. - lag / len(returns)) for lag in range(1, min(11, len(returns))))
    effective_n = len(returns) / serial
    evidence["effective_samples"] = effective_n
    if effective_n < 60:
        return evidence
    sr = float(returns.mean() / std)
    variance = max(float(np.var(training_sharpes, ddof=1)), 1. / (effective_n - 1.))
    normal = NormalDist()
    gamma = 0.5772156649015329
    expected_max = math.sqrt(variance) * ((1. - gamma) * normal.inv_cdf(1. - 1. / trial_count)
                    + gamma * normal.inv_cdf(1. - 1. / (trial_count * math.e)))
    skew = float(np.mean(centered ** 3) / m2 ** 1.5)
    kurtosis = float(np.mean(centered ** 4) / m2 ** 2)
    denominator = 1. - skew * sr + (kurtosis - 1.) / 4. * sr ** 2
    if denominator <= 0 or not math.isfinite(denominator):
        return evidence
    probability = normal.cdf((sr - expected_max) * math.sqrt(effective_n - 1.) / math.sqrt(denominator))
    return _finite({**evidence, "probability": probability, "reason": None, "observed_sharpe": sr,
                    "sharpe_variance": variance, "expected_max_sharpe": expected_max})


GATES = (("folds", ">=", 12), ("oos_trades", ">=", 200),
         ("positive_fold_rate", ">=", .67), ("oos_return", ">", 0.),
         ("median_fold_pf", ">=", 1.15), ("worst_fold_dd", "<=", .10),
         ("dsr", ">=", .95), ("stress_return", ">", 0.),
         ("stress_pf", ">=", 1.10), ("stress_dd", "<=", .12))


def promotion_gate(summary: dict[str, Any]) -> dict[str, Any]:
    checks = []
    for metric, operator, threshold in GATES:
        value = summary.get(metric)
        finite = type(value) in (float, int) and math.isfinite(value)
        passed = finite and ((value >= threshold) if operator == ">=" else
                             (value > threshold) if operator == ">" else (value <= threshold))
        checks.append({"metric": metric, "value": value if finite else None,
                       "operator": operator, "threshold": threshold, "passed": bool(passed)})
    reasons = [check["metric"] + ("_insufficient_or_invalid" if check["value"] is None else "_gate_failed")
               for check in checks if not check["passed"]]
    return {"passed": not reasons, "checks": checks, "rejection_reasons": reasons,
            "scope": "internal_validation_only", "paper": "locked", "live": "disabled"}


def _stage(registry: FleetRegistry, experiment_id: str, name: str, evidence: dict) -> None:
    registry.connection.execute("INSERT OR IGNORE INTO validation_stages VALUES (?,?,?,?)",
                                (experiment_id, name, canonical_json(_finite(evidence)), utc_now()))


def _load_discovery(registry: FleetRegistry, epoch_id: str) -> tuple[dict, dict[str, pd.DataFrame]]:
    row = registry.connection.execute("SELECT metadata_json FROM dataset_epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
    if row is None:
        raise ValueError("Create a frozen fleet epoch before validation")
    metadata = json.loads(row[0])
    frames = {}
    for market, spans in metadata["markets"].items():
        # Empty fallback forbids recovery from live data: only the already frozen
        # discovery artifact is opened. No holdout file or live CSV is accessed.
        frames[market], _ = _discovery_artifact(registry, epoch_id, market, spans["discovery"], pd.DataFrame())
    return metadata, frames


def _definition(epoch_id: str, metadata: dict, frames: dict, settings: ValidationProtocol,
                catalog: list[StrategySpec]) -> dict:
    total = len(next(iter(frames.values())))
    reserve_start = total - settings.reserve_bars
    train_end = reserve_start - settings.purge_bars
    if train_end < settings.warmup_bars + 200:
        raise ValueError("Insufficient frozen discovery for training, purge and internal reserve")
    width = settings.reserve_bars // settings.folds
    markets = {}
    for market, frame in frames.items():
        if len(frame) != total:
            raise ValueError("Validation markets must have aligned frozen history")
        markets[market] = {"training": _snapshot(frame.iloc[:train_end], market).to_dict(),
            "purge": _snapshot(frame.iloc[train_end:reserve_start], market).to_dict(),
            "internal_validation": _snapshot(frame.iloc[reserve_start:], market).to_dict(),
            "final_holdout": metadata["markets"][market]["holdout"],
            "folds": [_snapshot(frame.iloc[reserve_start+i*width:reserve_start+(i+1)*width], market).to_dict()
                      for i in range(settings.folds)]}
    return {"version": PROTOCOL_VERSION, "epoch_id": epoch_id, "settings": asdict(settings),
            "markets": markets, "train_end": train_end, "reserve_start": reserve_start,
            "fold_width": width, "catalog_sha256": fingerprint([strategy_semantics(spec) for spec in catalog]),
            "capacity": len(catalog) * len(markets), "legacy_excluded_specs": LEGACY_SPEC_COUNT,
            "legacy_semantics_sha256": fingerprint(sorted(legacy_semantics())),
            "legacy_trial_floor": LEGACY_TRIAL_FLOOR, "costs": asdict(BacktestConfig()),
            "stress_multiplier": 2., "gates": GATES, "min_training_trades": 20,
            "finalist_selection": "top_training_score_after_min_trades; no reserve-dependent substitution",
            "holdout_evaluations": 0, "flat_folds": True, "final_holdout_sealed": True}


def _contaminated_semantics(registry: FleetRegistry, reserve_start: str) -> set[str]:
    contaminated = set()
    for row in registry.connection.execute(
        "SELECT DISTINCT b.identity_json,d.metadata_json,b.market FROM evaluations e "
        "JOIN bots b USING(bot_id) JOIN dataset_epochs d ON d.epoch_id=e.epoch_id"
    ):
        span = json.loads(row["metadata_json"])["markets"][row["market"]]["discovery"]
        if pd.Timestamp(span["end_utc"]) >= pd.Timestamp(reserve_start):
            contaminated.add(fingerprint(json.loads(row["identity_json"])["strategy"]))
    # A spec once admitted to a previous cohort is never retrospectively made clean,
    # even if that run failed before exposing its reserve. Conservative on recovery.
    contaminated.update(row[0] for row in registry.connection.execute(
        "SELECT DISTINCT semantic_hash FROM validation_attempts WHERE eligible=1"
    ))
    return contaminated


def _freeze_cohort(registry: FleetRegistry, experiment_id: str, definition: dict,
                   catalog: list[StrategySpec]) -> None:
    db = registry.connection
    markets = sorted(definition["markets"])
    settings = definition["settings"]
    reserve_start = definition["markets"][markets[0]]["internal_validation"]["start_utc"]
    contaminated = _contaminated_semantics(registry, reserve_start)
    seen = set()
    for position in range(min(settings["batch_size"], definition["capacity"])):
        index = traversal_index(position, definition["capacity"], settings["seed"])
        bot = FleetBot(catalog[index // len(markets)], markets[index % len(markets)])
        semantic_hash = fingerprint(strategy_semantics(bot.strategy))
        reasons = []
        if semantic_hash in legacy_semantics():
            reasons.append("legacy_first_10000_reserve_exposure")
        if semantic_hash in contaminated:
            reasons.append("prior_reserve_exposure_or_prior_cohort")
        if bot.bot_id in seen:
            reasons.append("duplicate_identity_in_cohort")
        seen.add(bot.bot_id)
        if not reasons:
            registry.register_bot(bot)
        db.execute("INSERT INTO validation_attempts VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (experiment_id, position, index, bot.bot_id, semantic_hash, bot.market,
                    canonical_json(bot.strategy.to_dict()), int(not reasons), canonical_json(reasons), utc_now()))
    historical = db.execute("SELECT COUNT(*) FROM generation_attempts").fetchone()[0]
    attempted = db.execute("SELECT COUNT(*) FROM validation_attempts").fetchone()[0]
    _stage(registry, experiment_id, "cohort_frozen", {
        "trial_count": LEGACY_TRIAL_FLOOR + historical + attempted,
        "trial_count_sources": {"legacy_evaluation_floor": LEGACY_TRIAL_FLOOR,
                                "recorded_fleet_attempts": historical, "all_validation_attempts_including_exclusions": attempted},
        "legacy_excluded_prefix": LEGACY_SPEC_COUNT, "contaminated_semantic_count": len(contaminated),
    })


def _train_and_freeze_finalists(registry: FleetRegistry, experiment_id: str, definition: dict, frames: dict) -> None:
    db = registry.connection
    if db.execute("SELECT 1 FROM validation_stages WHERE experiment_id=? AND stage='finalists_frozen'", (experiment_id,)).fetchone():
        return
    eligible = db.execute("SELECT * FROM validation_attempts WHERE experiment_id=? AND eligible=1 ORDER BY position", (experiment_id,)).fetchall()
    rankings, sharpes = [], []
    for row in eligible:
        bot = FleetBot(strategy_from_dict(json.loads(row["spec_json"])), row["market"])
        training = frames[bot.market].iloc[:definition["train_end"]].reset_index(drop=True)
        result = evaluate_segment(training, bot, 0, len(training), BacktestConfig(), 0)
        metrics = result["metrics"]
        daily = daily_returns(result["hourly_returns"])
        sr = float(daily.mean() / daily.std(ddof=1)) if len(daily) > 1 and daily.std(ddof=1) > 0 else None
        if sr is not None and math.isfinite(sr):
            sharpes.append(sr)
        valid = all(isinstance(metrics.get(key), (int, float)) and math.isfinite(metrics[key])
                    for key in ("expectancy", "profit_factor", "total_return", "max_drawdown"))
        score = (metrics["expectancy"] * 100. + min(metrics["profit_factor"], 3.) * .15
                 + metrics["total_return"] - metrics["max_drawdown"] * 2.) if valid else None
        train_pass = valid and metrics["trades"] >= definition["min_training_trades"]
        record = _finite({"metrics": metrics, "screening_score": score, "daily_sharpe": sr,
                          "passed_training_filter": train_pass, "span": result["span"],
                          "reason": None if train_pass else "training_insufficient_or_invalid",
                          "rejection_reasons": (["invalid_training_metrics"] if not valid else [])
                          + (["training_trades_below_20"] if metrics["trades"] < 20 else [])})
        db.execute("INSERT OR IGNORE INTO validation_training VALUES (?,?,?,?)",
                   (experiment_id, bot.bot_id, canonical_json(record), utc_now()))
        if train_pass:
            rankings.append((score, bot))
    rankings.sort(key=lambda row: (-row[0], row[1].bot_id))
    selected = rankings[:definition["settings"]["finalists"]]
    ids = {bot.bot_id for _, bot in selected}
    for rank, (_, bot) in enumerate(selected, 1):
        db.execute("INSERT INTO validation_finalists VALUES (?,?,?,?,?)",
                   (experiment_id, bot.bot_id, rank, fingerprint(bot.identity), utc_now()))
        registry.event(bot.bot_id, "screened", f"validation:{experiment_id}:training_only_finalist")
    for row in eligible:
        if row["bot_id"] not in ids:
            registry.event(row["bot_id"], "rejected", f"validation:{experiment_id}:training_not_selected")
    _stage(registry, experiment_id, "finalists_frozen", {
        "bot_ids": [bot.bot_id for _, bot in selected], "training_sharpes": sharpes,
        "selection_sha256": fingerprint([bot.identity for _, bot in selected]),
        "reserve_evaluations_at_freeze": 0,
    })


def _aggregate(registry: FleetRegistry, experiment_id: str, bot_id: str) -> tuple[dict, dict]:
    db = registry.connection
    evidence = {mode: [json.loads(row[0]) for row in db.execute(
        "SELECT evidence_json FROM validation_folds WHERE experiment_id=? AND bot_id=? AND cost_mode=? ORDER BY fold",
        (experiment_id, bot_id, mode))] for mode in ("normal", "stress")}
    stage = {row[0]: json.loads(row[1]) for row in db.execute(
        "SELECT stage,evidence_json FROM validation_stages WHERE experiment_id=?", (experiment_id,))}
    normal = evidence["normal"]
    base_returns = [value for fold in normal for value in fold["returns"]]
    stress_returns = [value for fold in evidence["stress"] for value in fold["returns"]]
    base, stress = return_metrics(base_returns), return_metrics(stress_returns)
    daily = daily_returns(value for fold in normal for value in fold["hourly_returns"])
    dsr = dsr_evidence(daily, stage["cohort_frozen"]["trial_count"], stage["finalists_frozen"]["training_sharpes"])
    pfs = [fold["metrics"]["profit_factor"] for fold in normal]
    dds = [fold["metrics"]["max_drawdown"] for fold in normal]
    fold_returns = [fold["metrics"]["total_return"] for fold in normal]
    summary = _finite({"folds": min(len(normal), len(evidence["stress"])), "oos_trades": base["trades"],
        "positive_fold_rate": sum(value is not None and value > 0 for value in fold_returns) / len(normal) if normal else None,
        "oos_return": base["total_return"], "median_fold_pf": float(np.median(pfs)) if pfs and None not in pfs else None,
        "worst_fold_dd": max(dds) if dds and None not in dds else None, "dsr": dsr["probability"],
        "stress_return": stress["total_return"], "stress_pf": stress["profit_factor"], "stress_dd": stress["max_drawdown"]})
    gate = promotion_gate(summary)
    return {"summary": summary, "dsr": dsr, "trial_cohort": stage["cohort_frozen"],
            "normal": base, "stress": stress, "daily_returns": _finite(daily.tolist()),
            "stitching": "same immutable bot; disjoint flat folds; compound chronological net trade returns",
            "drawdown_basis": "closed_trade_equity", "final_holdout_evaluations": 0}, gate


def validation_projection(registry: FleetRegistry, experiment_id: str) -> dict:
    db = registry.connection
    definition = json.loads(db.execute("SELECT definition_json FROM validation_experiments WHERE experiment_id=?", (experiment_id,)).fetchone()[0])
    attempts = [dict(row) for row in db.execute("SELECT * FROM validation_attempts WHERE experiment_id=? ORDER BY position", (experiment_id,))]
    eligible = sum(row["eligible"] for row in attempts)
    training = db.execute("SELECT COUNT(*) FROM validation_training WHERE experiment_id=?", (experiment_id,)).fetchone()[0]
    finalists = db.execute("SELECT COUNT(*) FROM validation_finalists WHERE experiment_id=?", (experiment_id,)).fetchone()[0]
    outcomes = {row[0]: row[1] for row in db.execute("SELECT status,COUNT(*) FROM validation_lifecycle WHERE experiment_id=? GROUP BY status", (experiment_id,))}
    stages = {row[0]: json.loads(row[1]) for row in db.execute("SELECT stage,evidence_json FROM validation_stages WHERE experiment_id=?", (experiment_id,))}
    bots = []
    for row in db.execute("SELECT a.bot_id,a.evidence_json,a.gate_json,b.market,b.spec_json FROM validation_aggregates a JOIN bots b USING(bot_id) WHERE experiment_id=?", (experiment_id,)):
        gate = json.loads(row["gate_json"])
        bots.append({"bot_id": row["bot_id"], "market": row["market"], "name": json.loads(row["spec_json"])["name"],
                     "status": "validated" if gate["passed"] else "rejected", "gate": gate, **json.loads(row["evidence_json"])})
    return {"schema_version": 1, "experiment_id": experiment_id, "definition": definition,
        "completed_at": utc_now(), "status": "complete" if "complete" in stages else "pending",
        "counts": {"attempts": len(attempts), "eligible": eligible, "excluded": len(attempts)-eligible,
                   "training_evaluations": training, "finalists": finalists, "validated": outcomes.get("validated", 0),
                   "rejected": (eligible-finalists if "finalists_frozen" in stages else 0) + outcomes.get("rejected", 0),
                   "queued": (eligible-training) + finalists-sum(outcomes.values()),
                   "fold_evaluations": db.execute("SELECT COUNT(*) FROM validation_folds WHERE experiment_id=?", (experiment_id,)).fetchone()[0]},
        "exclusions": [{"bot_id": row["bot_id"], "market": row["market"], "reasons": json.loads(row["reasons_json"])} for row in attempts if not row["eligible"]],
        "stages": stages, "bots": bots, "fleet_counts": registry.counts(),
        "scope": "internal_validation_only", "final_holdout_sealed": True, "paper": "locked", "live": "disabled"}


def run_validation_experiment(*, experiment_id: str, registry_path: Path = Path("state/fleet.sqlite3"),
        state_path: Path = Path("state/validation.json"), epoch_id: str | None = None,
        protocol: ValidationProtocol | None = None, candidates: Iterable[StrategySpec] | None = None) -> dict:
    settings = protocol or ValidationProtocol()
    catalog = [_fleet_spec(spec) for spec in (generate_candidates() if candidates is None else candidates)]
    if not experiment_id or not catalog:
        raise ValueError("Require an explicit experiment ID and nonempty candidate catalog")
    registry = FleetRegistry(registry_path)
    db = registry.connection
    try:
        db.execute("BEGIN IMMEDIATE")
        existing = db.execute("SELECT epoch_id,definition_json FROM validation_experiments WHERE experiment_id=?", (experiment_id,)).fetchone()
        selected_epoch = epoch_id or (existing[0] if existing else registry.active_epoch_id())
        if selected_epoch is None:
            raise ValueError("No active frozen discovery epoch exists")
        metadata, frames = _load_discovery(registry, selected_epoch)
        definition = _definition(selected_epoch, metadata, frames, settings, catalog)
        if existing and existing[1] != canonical_json(definition):
            raise ValueError("Experiment definition is immutable; replay with its original options")
        if not existing:
            db.execute("INSERT INTO validation_experiments VALUES (?,?,?,?)", (experiment_id, selected_epoch, canonical_json(definition), utc_now()))
            _stage(registry, experiment_id, "split_frozen", {"definition_sha256": fingerprint(definition)})
            _freeze_cohort(registry, experiment_id, definition, catalog)
        db.execute("COMMIT")  # Split, exclusions, and all trials exist before any screen.
        _publish(state_path, validation_projection(registry, experiment_id))
        db.execute("BEGIN IMMEDIATE")
        _train_and_freeze_finalists(registry, experiment_id, definition, frames)
        db.execute("COMMIT")  # Exact finalist list exists before any reserve evaluation.
        _publish(state_path, validation_projection(registry, experiment_id))
        finalists = db.execute("SELECT f.*,b.spec_json,b.market FROM validation_finalists f JOIN bots b USING(bot_id) WHERE experiment_id=? ORDER BY rank", (experiment_id,)).fetchall()
        for row in finalists:
            bot = FleetBot(strategy_from_dict(json.loads(row["spec_json"])), row["market"])
            if fingerprint(bot.identity) != row["spec_sha256"]:
                raise ValueError("Frozen finalist identity changed")
            for fold in range(settings.folds):
                start = definition["reserve_start"] + fold * definition["fold_width"]
                end = start + definition["fold_width"]
                for mode, multiplier in (("normal", 1.), ("stress", 2.)):
                    db.execute("BEGIN IMMEDIATE")
                    if not db.execute("SELECT 1 FROM validation_folds WHERE experiment_id=? AND bot_id=? AND fold=? AND cost_mode=?", (experiment_id, bot.bot_id, fold, mode)).fetchone():
                        costs = replace(BacktestConfig(), fee_bps=5.*multiplier, slippage_bps=2.*multiplier)
                        result = evaluate_segment(frames[bot.market], bot, start, end, costs, settings.warmup_bars)
                        db.execute("INSERT INTO validation_folds VALUES (?,?,?,?,?,?)", (experiment_id, bot.bot_id, fold, mode, canonical_json(result), utc_now()))
                    db.execute("COMMIT")
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM validation_aggregates WHERE experiment_id=? AND bot_id=?", (experiment_id, bot.bot_id)).fetchone():
                aggregate, gate = _aggregate(registry, experiment_id, bot.bot_id)
                db.execute("INSERT INTO validation_aggregates VALUES (?,?,?,?,?)", (experiment_id, bot.bot_id, canonical_json(aggregate), canonical_json(gate), utc_now()))
            registry.record_validation_outcome(experiment_id, bot.bot_id)
            db.execute("COMMIT")
        db.execute("BEGIN IMMEDIATE")
        _stage(registry, experiment_id, "complete", {"final_holdout_evaluations": 0})
        state = validation_projection(registry, experiment_id)
        db.execute("COMMIT")
        _publish(state_path, state)
        return state
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        # Persisted split/attempts/finalists/folds survive interruption. Replaying
        # this same experiment resumes its fixed cohort without duplicate evidence.
        raise
    finally:
        registry.close()
