"""Versioned research identities and append-only evidence, separate from deployments."""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .backtest import BacktestConfig
from .dsl import IndicatorSpec, StrategySpec
from .fleet_models import canonical_json, fingerprint
from .regime import RegimeConfig


IDENTITY_VERSION = "research-dsl-v2"
MULTIPLIER_INDICATORS = frozenset({"bollinger_upper", "bollinger_lower", "vwap_upper", "vwap_lower"})


def strategy_identity(spec: StrategySpec) -> dict:
    """Normalize known DSL equivalences, not arbitrary logical theorem proving.

    Legacy fleet hashes remain unchanged. Market is an evaluation dimension,
    not a different strategy. Ignored indicator arguments cannot create novelty.
    """
    def indicator(value: IndicatorSpec) -> dict:
        if value.field not in {"open", "high", "low", "close", "volume"}:
            raise ValueError("Unsupported indicator field")
        if type(value.shift) is not int or value.shift < 0:
            raise ValueError("shift must be a nonnegative integer")
        item = {"kind": value.kind, "shift": value.shift}
        if value.kind != "price":
            if type(value.period) is not int or value.period < 1:
                raise ValueError("period must be a positive integer")
            item["period"] = value.period
        if value.kind not in {"atr", "donchian_high", "donchian_low", "volume_sma"}:
            item["field"] = value.field
        # Every indicator whose value depends on the band multiplier must carry it,
        # otherwise distinct band widths collapse into one strategy identity.
        if value.kind in MULTIPLIER_INDICATORS:
            item["multiplier"] = number(value.multiplier)
        return item

    def number(value) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Strategy numbers must be finite, non-boolean numbers")
        return float(value) if value else 0.0

    result = {"version": IDENTITY_VERSION}
    for key in ("atr_period", "max_holding_bars", "max_holding_minutes"):
        value = getattr(spec, key)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        result[key] = value
    for key in ("stop_atr", "target_atr"):
        result[key] = number(getattr(spec, key))
    for key in ("long_entry_all", "short_entry_all"):
        rules = []
        for rule in getattr(spec, key):
            right = indicator(rule.right) if isinstance(rule.right, IndicatorSpec) else number(rule.right)
            left, operator = indicator(rule.left), rule.operator
            # A > B and B < A describe identical indicator comparisons.
            if isinstance(right, dict) and canonical_json(left) > canonical_json(right):
                left, right = right, left
                operator = {"gt": "lt", "gte": "lte", "lt": "gt", "lte": "gte",
                            "cross_above": "cross_below", "cross_below": "cross_above"}[operator]
            rules.append(canonical_json({"left": left, "operator": operator, "right": right}))
        result[key] = [json.loads(rule) for rule in sorted(set(rules))]
    return result


def entry_identity(spec: StrategySpec) -> str:
    identity = strategy_identity(spec)
    return fingerprint({key: identity[key] for key in ("version", "long_entry_all", "short_entry_all")})


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    question: str
    hypothesis: str
    seed: int
    candidate_budget: int
    dataset_json: str
    software_hash: str
    train_bars: int
    validation_bars: int
    generation: int = 0
    parent_experiment: str | None = None
    parent_candidates: tuple[str, ...] = ()
    proposal_json: str | None = None
    markets: tuple[str, ...] = ("BTCUSDT", "ETHUSDT")
    timeframe: str = "1h"
    horizons_hours: tuple[int, ...] = (2, 4, 8, 12, 23)
    finalists: int = 3
    folds: int = 4
    purge_bars: int = 24
    min_train_trades: int = 20
    min_train_pf: float = 1.05
    max_per_family: int = 1
    max_entry_jaccard: float = .90
    minimum_overlap_events: int = 20
    selection_policy: str = "training-only-entry-diversity-v1"
    regime_config: RegimeConfig = RegimeConfig()
    minimum_regime_trades: int = 30
    parameter_space: tuple[tuple[str, tuple], ...] = (
        ("stop_atr_mutation", (1., 1.25, 1.5, 2., 2.5, 3.)),
        ("target_atr_mutation", (.75, 1., 1.5, 2., 3., 4., 5.)),
        ("families", ("ema_rsi_trend", "donchian_breakout", "bollinger_mean_reversion", "momentum_trend",
                      "volatility_breakout", "vwap_reversion", "momentum_divergence")),
    )
    robustness_filters: tuple[tuple[str, float], ...] = (
        ("positive_period_fraction", .75), ("profitable_neighbor_fraction", .75),
        ("minimum_validation_trades", 100), ("maximum_top5_gross_profit_share", .5),
    )
    costs: BacktestConfig = BacktestConfig()
    algorithm: str = "seeded-catalog-and-parent-mutation-v1"
    exposure: str = "historically_exposed_diagnostic_only"
    holdout_policy: str = "never_load_or_score_final_tail; no_clean_holdout_claim"
    protocol: str = "research-factory-v2-diversity-regimes"
    family_weights: tuple[tuple[str, float], ...] = ()
    parent_policy: str = "training-expectancy-v1"
    catalog_manifest_json: str = "{}"
    data_labels: tuple[str, str] = ("RESEARCH", "EXPOSED_OOS")
    source_epoch: str | None = None
    git_revision: str | None = None
    training_checkpoint_size: int = 100

    def __post_init__(self):
        if not self.question.strip() or not self.hypothesis.strip() or not self.software_hash:
            raise ValueError("Question, hypothesis and software hash are required")
        if not 1 <= self.candidate_budget <= 10_000 or not 1 <= self.finalists <= 10:
            raise ValueError("Budget 1..10,000 and finalists 1..10 required")
        if self.timeframe != "1h" or not self.horizons_hours or any(type(h) is not int or not 1 <= h <= 23 for h in self.horizons_hours):
            raise ValueError("This protocol requires whole-hour intraday horizons 1..23")
        if self.train_bars < 500 or self.folds < 2 or self.validation_bars % self.folds or self.validation_bars // self.folds < 48 or self.purge_bars < 24:
            raise ValueError("Invalid train, purge, or validation folds")
        if self.costs.point_value is not None or self.costs.allocation != 1:
            raise ValueError("Factory v1 supports full-allocation crypto simulation only")
        if any(not math.isfinite(v) or v < 0 for v in (self.costs.fee_bps, self.costs.slippage_bps, self.min_train_pf)):
            raise ValueError("Non-finite or negative cost/filter")
        data = json.loads(self.dataset_json)
        if set(data) != set(self.markets) or len(set(self.markets)) != len(self.markets):
            raise ValueError("Dataset/market mismatch")
        if self.exposure != "historically_exposed_diagnostic_only":
            raise ValueError("Clean prospective evidence requires a separate protocol")
        if not 0 <= self.generation or not 1 <= self.min_train_trades:
            raise ValueError("Invalid generation or sample filter")
        for name in ("seed", "candidate_budget", "train_bars", "validation_bars", "generation", "finalists", "folds", "purge_bars", "min_train_trades"):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if self.algorithm != "seeded-catalog-and-parent-mutation-v1":
            raise ValueError("Unsupported search algorithm")
        space = dict(self.parameter_space)
        if set(space) != {"families", "stop_atr_mutation", "target_atr_mutation"}:
            raise ValueError("Unsupported parameter space")
        for name in ("stop_atr_mutation", "target_atr_mutation"):
            if not space[name] or any(isinstance(x, bool) or not math.isfinite(x) or x <= 0 for x in space[name]):
                raise ValueError("Mutation parameters must be positive and finite")
        thresholds = dict(self.robustness_filters)
        expected = {"positive_period_fraction", "profitable_neighbor_fraction", "minimum_validation_trades", "maximum_top5_gross_profit_share"}
        if set(thresholds) != expected or any(not math.isfinite(v) or v <= 0 for v in thresholds.values()):
            raise ValueError("Invalid robustness filters")
        if any(thresholds[k] > 1 for k in expected - {"minimum_validation_trades"}):
            raise ValueError("Fraction filters cannot exceed one")
        if type(self.max_per_family) is not int or not 1 <= self.max_per_family <= self.finalists:
            raise ValueError("Family cap must be 1..finalists")
        if not math.isfinite(self.max_entry_jaccard) or not 0 < self.max_entry_jaccard <= 1:
            raise ValueError("Entry-overlap threshold must be in (0,1]")
        if any(type(value) is not int or value < 1 for value in (self.minimum_overlap_events, self.minimum_regime_trades)):
            raise ValueError("Diversity and regime sample minimums must be positive integers")
        if self.selection_policy != "training-only-entry-diversity-v1":
            raise ValueError("Unsupported finalist selection policy")
        if self.data_labels != ("RESEARCH", "EXPOSED_OOS"):
            raise ValueError("This adaptive protocol cannot consume protected or unseen data")
        if type(self.training_checkpoint_size) is not int or not 1 <= self.training_checkpoint_size <= 100:
            raise ValueError("Training checkpoints must be bounded to 1..100 records")
        if self.parent_policy not in {"training-expectancy-v1", "multiobjective-exposed-v1"}:
            raise ValueError("Unknown parent policy")
        if self.family_weights:
            weights = dict(self.family_weights)
            if len(weights) != len(self.family_weights) or set(weights) != set(space["families"]):
                raise ValueError("Every search family must retain exploration")
            if any(type(v) not in (int, float) or not math.isfinite(v) or not .1 <= v <= 10 for v in weights.values()):
                raise ValueError("Family weights must be finite in [0.1,10]")
        object.__setattr__(self, "catalog_manifest_json", canonical_json(json.loads(self.catalog_manifest_json)))
        object.__setattr__(self, "dataset_json", canonical_json(data))

    @property
    def experiment_id(self) -> str:
        return fingerprint(asdict(self))


def experiment_from_dict(document: dict) -> ExperimentSpec:
    """Deserialize new frozen specs without interpreting arbitrary executable data."""
    values = dict(document)
    for key in ("parent_candidates", "markets", "horizons_hours", "data_labels"):
        if key in values:
            values[key] = tuple(values[key])
    for key in ("parameter_space", "robustness_filters", "family_weights"):
        if key in values:
            values[key] = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in values[key])
    values["costs"] = BacktestConfig(**values["costs"])
    values["regime_config"] = RegimeConfig(**values["regime_config"])
    return ExperimentSpec(**values)


class ResearchStore:
    """Small append-only event store. Equal replay is allowed; changed history fails."""
    def __init__(self, path: Path):
        self.write_seconds = 0.
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=60)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS experiments(id TEXT PRIMARY KEY, definition TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS research_software(hash TEXT PRIMARY KEY, document TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS strategies(id TEXT PRIMARY KEY, identity TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS evidence(
                experiment_id TEXT NOT NULL REFERENCES experiments(id),
                kind TEXT NOT NULL, key TEXT NOT NULL, document TEXT NOT NULL,
                PRIMARY KEY(experiment_id,kind,key));
        """)
        for table in ("experiments", "strategies", "evidence", "research_software"):
            for action in ("UPDATE", "DELETE"):
                self.connection.execute(f"CREATE TRIGGER IF NOT EXISTS research_{table}_{action} BEFORE {action} ON {table} BEGIN SELECT RAISE(ABORT,'append-only research history'); END")
        self.connection.commit()

    def close(self):
        self.connection.close()

    def freeze(self, spec: ExperimentSpec):
        started = time.perf_counter()
        if not self.connection.execute("SELECT 1 FROM research_software WHERE hash=?", (spec.software_hash,)).fetchone():
            from .research_factory import software_hash
            if spec.software_hash == software_hash():
                import sys
                import numpy
                import pandas
                import numba
                bundle = {"source_files": {p.name: p.read_bytes().decode("utf-8") for p in sorted(Path(__file__).parent.glob("*.py"))},
                          "runtime": {"python": sys.version, "numpy": numpy.__version__, "pandas": pandas.__version__, "numba": numba.__version__},
                          "note": "Archived source for research reproduction, never automatically executed from database."}
                self.connection.execute("INSERT OR IGNORE INTO research_software VALUES (?,?)", (spec.software_hash, canonical_json(bundle)))
        document = canonical_json(asdict(spec))
        self.connection.execute("INSERT OR IGNORE INTO experiments VALUES (?,?)", (spec.experiment_id, document))
        if self.connection.execute("SELECT definition FROM experiments WHERE id=?", (spec.experiment_id,)).fetchone()[0] != document:
            raise ValueError("Immutable experiment conflict")
        self.connection.commit()

        self.write_seconds += time.perf_counter() - started

    def get(self, experiment_id: str, kind: str, key: str = "main"):
        row = self.connection.execute("SELECT document FROM evidence WHERE experiment_id=? AND kind=? AND key=?", (experiment_id, kind, key)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, experiment_id: str, kind: str, value: dict, key: str = "main"):
        started = time.perf_counter()
        serialized = canonical_json(value)
        old = self.get(experiment_id, kind, key)
        if old is not None and canonical_json(old) != serialized:
            raise ValueError("Attempt to overwrite immutable research evidence")
        self.connection.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?)", (experiment_id, kind, key, serialized))
        self.connection.commit()
        self.write_seconds += time.perf_counter() - started

    def strategy(self, spec: StrategySpec) -> str:
        started = time.perf_counter()
        identity = strategy_identity(spec)
        strategy_id = fingerprint(identity)
        self.connection.execute("INSERT OR IGNORE INTO strategies VALUES (?,?)", (strategy_id, canonical_json(identity)))
        self.connection.commit()
        self.write_seconds += time.perf_counter() - started
        return strategy_id

    def put_many(self, experiment_id: str, kind: str, records: list[tuple[str, dict]]):
        """Atomic bounded checkpoint; conflicting evidence rolls back the whole batch."""
        if len(records) > 100:
            raise ValueError("Checkpoint exceeds 100 records")
        started = time.perf_counter()
        with self.connection:
            for key, value in records:
                serialized = canonical_json(value)
                old = self.connection.execute("SELECT document FROM evidence WHERE experiment_id=? AND kind=? AND key=?",
                                              (experiment_id, kind, key)).fetchone()
                if old is not None and old[0] != serialized:
                    raise ValueError("Attempt to overwrite immutable checkpoint evidence")
                self.connection.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?)", (experiment_id, kind, key, serialized))
        self.write_seconds += time.perf_counter() - started
