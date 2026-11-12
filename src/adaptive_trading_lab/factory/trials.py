"""Global trial counter: every backtest is counted against its dataset before it runs.

``TrialSession.run`` is the only sanctioned way to execute a backtest inside the
factory package (a test enforces that no other factory module calls an engine).
The count is what the Deflated Sharpe Ratio deflates by.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..backtest import BacktestConfig, PreparedMarket
from ..compiler import CompiledStrategy
from ..dsl import StrategySpec
from ..fast import fast_backtest_trades
from .engine2 import EngineInputs, EngineResult, ExitSpec, simulate
from .store import FactoryStore, utc_now

LEGACY_TRIAL_FLOOR = 100_000  # same conservative floor as fleet_validation.LEGACY_TRIAL_FLOOR


class TradeArrays(NamedTuple):
    returns: np.ndarray
    entry_index: np.ndarray
    exit_index: np.ndarray


class TrialCounter:
    def __init__(self, store: FactoryStore) -> None:
        self.store = store

    def record(self, dataset_id: str, count: int, source: str, detail: str = "") -> None:
        if not dataset_id or not source or type(count) is not int or count < 1:
            raise ValueError("A trial record needs a dataset, a source and a positive integer count")
        self.store.connection.execute(
            "INSERT INTO trial_events(dataset_id, source, count, detail, at) VALUES (?,?,?,?,?)",
            (dataset_id, source, count, detail, utc_now()))
        self.store.connection.commit()

    def count(self, dataset_id: str) -> int:
        row = self.store.connection.execute(
            "SELECT COALESCE(SUM(count), 0) FROM trial_events WHERE dataset_id=?", (dataset_id,)).fetchone()
        return int(row[0])

    def breakdown(self, dataset_id: str) -> dict[str, int]:
        return {source: int(total) for source, total in self.store.connection.execute(
            "SELECT source, SUM(count) FROM trial_events WHERE dataset_id=? GROUP BY source ORDER BY source",
            (dataset_id,))}

    def datasets(self) -> dict[str, int]:
        return {dataset: int(total) for dataset, total in self.store.connection.execute(
            "SELECT dataset_id, SUM(count) FROM trial_events GROUP BY dataset_id ORDER BY dataset_id")}

    def session(self, dataset_id: str, source: str) -> TrialSession:
        return TrialSession(self, dataset_id, source)

    # ---- effective (independent) trials -------------------------------------------------
    def covered(self, dataset_id: str) -> int:
        row = self.store.connection.execute(
            "SELECT COALESCE(SUM(covered_raw), 0) FROM trial_cohorts WHERE dataset_id=?", (dataset_id,)).fetchone()
        return int(row[0])

    def register_cohort(self, dataset_id: str, cohort_id: str, *, covered_raw: int, effective: int,
                        detail: str = "") -> None:
        """Declare that ``covered_raw`` already-counted trials are only ``effective`` independent ones.

        Only trials whose return streams were clustered can be covered. A cohort
        can never cover more raw trials than exist uncovered, and a registration
        is permanent. Registering the same cohort twice is refused.
        """
        if type(covered_raw) is not int or type(effective) is not int or not 1 <= effective <= covered_raw:
            raise ValueError("Require integers with 1 <= effective <= covered_raw")
        if not cohort_id:
            raise ValueError("A cohort needs an id")
        if self.covered(dataset_id) + covered_raw > self.count(dataset_id):
            raise ValueError("A cohort cannot cover more raw trials than were counted and are still uncovered")
        self.store.connection.execute(
            "INSERT INTO trial_cohorts VALUES (?,?,?,?,?,?)",
            (dataset_id, cohort_id, covered_raw, effective, detail, utc_now()))
        self.store.connection.commit()

    def effective_count(self, dataset_id: str) -> int:
        """Global effective trial count: clustered cohorts by their cluster count, everything else raw.

        Cluster counts of different cohorts are summed, which over-counts ideas
        shared between cohorts. Trials never clustered (all legacy trials) count
        in full. Both choices err toward a higher, more conservative number.
        """
        row = self.store.connection.execute(
            "SELECT COALESCE(SUM(covered_raw), 0), COALESCE(SUM(effective), 0) FROM trial_cohorts "
            "WHERE dataset_id=?", (dataset_id,)).fetchone()
        return self.count(dataset_id) - int(row[0]) + int(row[1])


class TrialSession:
    """Runs backtests for one dataset and one purpose, counting each one first."""

    def __init__(self, counter: TrialCounter, dataset_id: str, source: str) -> None:
        self.counter, self.dataset_id, self.source = counter, dataset_id, source
        self.trials = 0

    def run(self, market: PreparedMarket, strategy: StrategySpec, compiled: CompiledStrategy,
            config: BacktestConfig) -> TradeArrays:
        # Count first: a backtest that crashes or is discarded was still a look.
        self.counter.record(self.dataset_id, 1, self.source, strategy.name)
        self.trials += 1
        return TradeArrays(*fast_backtest_trades(market, strategy, compiled, config))

    def run_v2(self, inputs: EngineInputs, exits: ExitSpec, config: BacktestConfig, name: str, *,
               fast: bool = True) -> EngineResult:
        """Engine v2 (exit library, intrabar equity). Counted first, like every other backtest."""
        self.counter.record(self.dataset_id, 1, self.source, name)
        self.trials += 1
        return simulate(inputs, exits, config, fast=fast)


def seed_legacy_trials(counter: TrialCounter, *, research_database: Path, fleet_database: Path,
                       datasets: tuple[str, ...] = ("BTCUSDT:1h", "ETHUSDT:1h")) -> dict[str, dict[str, int]]:
    """Carry every legacy backtest into the global counter. Idempotent.

    The legacy ledgers do not index backtests by market cheaply, so each dataset
    is charged the combined total of both markets. Overcounting is the
    conservative direction for a deflation statistic.
    """
    sources: dict[str, int] = {"legacy_unregistered_search_floor": LEGACY_TRIAL_FLOOR}
    research = sqlite3.connect(f"file:{Path(research_database).as_posix()}?mode=ro", uri=True)
    try:
        for kind, name in (("training", "legacy_research_training_backtests"),
                           ("robustness_segment", "legacy_research_robustness_segments")):
            sources[name] = int(research.execute(
                "SELECT COUNT(*) FROM evidence WHERE kind=?", (kind,)).fetchone()[0])
    finally:
        research.close()
    fleet = sqlite3.connect(f"file:{Path(fleet_database).as_posix()}?mode=ro", uri=True)
    try:
        for table, name in (("evaluations", "legacy_fleet_screen_evaluations"),
                            ("validation_training", "legacy_fleet_validation_training"),
                            ("validation_folds", "legacy_fleet_validation_folds")):
            sources[name] = int(fleet.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        fleet.close()
    detail = json.dumps({"research_database": str(research_database), "fleet_database": str(fleet_database),
                         "allocation": "combined total of all legacy markets charged to each dataset"},
                        sort_keys=True)
    for dataset_id in datasets:
        existing = counter.breakdown(dataset_id)
        for source, count in sources.items():
            if count > 0 and source not in existing:
                counter.record(dataset_id, count, source, detail)
    return {dataset_id: counter.breakdown(dataset_id) for dataset_id in datasets}
