"""Append-only SQLite store for the factory. Separate from the legacy research ledger."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DATABASE = Path("state/factory_v3.sqlite3")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS holdout_locks(
    market TEXT PRIMARY KEY, document TEXT NOT NULL, pinned_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS holdout_evaluations(
    market TEXT PRIMARY KEY, subject_id TEXT NOT NULL, command TEXT NOT NULL,
    started_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS holdout_results(
    market TEXT PRIMARY KEY REFERENCES holdout_evaluations(market),
    document TEXT NOT NULL, completed_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS holdout_access_log(
    id INTEGER PRIMARY KEY AUTOINCREMENT, market TEXT NOT NULL, subject_id TEXT NOT NULL,
    action TEXT NOT NULL, detail TEXT NOT NULL, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS trial_events(
    id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id TEXT NOT NULL, source TEXT NOT NULL,
    count INTEGER NOT NULL CHECK(count > 0), detail TEXT NOT NULL, at TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS trial_events_one_seed_per_source
    ON trial_events(dataset_id, source) WHERE source LIKE 'legacy_%';
CREATE INDEX IF NOT EXISTS trial_events_dataset ON trial_events(dataset_id);
CREATE TABLE IF NOT EXISTS trial_cohorts(
    dataset_id TEXT NOT NULL, cohort_id TEXT NOT NULL,
    covered_raw INTEGER NOT NULL CHECK(covered_raw > 0),
    effective INTEGER NOT NULL CHECK(effective > 0 AND effective <= covered_raw),
    detail TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY(dataset_id, cohort_id));
CREATE TABLE IF NOT EXISTS incubation_entries(
    strategy_id TEXT PRIMARY KEY, document TEXT NOT NULL, started_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS incubation_days(
    strategy_id TEXT NOT NULL REFERENCES incubation_entries(strategy_id), day TEXT NOT NULL,
    pnl REAL NOT NULL, low REAL NOT NULL, source TEXT NOT NULL CHECK(source IN ('paper', 'sim')),
    recorded_at TEXT NOT NULL, PRIMARY KEY(strategy_id, day));
"""
_TABLES = ("holdout_locks", "holdout_evaluations", "holdout_results", "holdout_access_log", "trial_events",
           "trial_cohorts", "incubation_entries", "incubation_days")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FactoryStore:
    """History can be added to, never updated or deleted (enforced by triggers)."""

    def __init__(self, path: Path = DEFAULT_DATABASE) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=60)
        self.connection.execute("PRAGMA journal_mode=WAL")
        # WAL + NORMAL survives a process crash; only an OS/power failure can lose
        # the last commits. Counting a trial must stay cheap enough to never skip.
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript(_SCHEMA)
        for table in _TABLES:
            for action in ("UPDATE", "DELETE"):
                self.connection.execute(
                    f"CREATE TRIGGER IF NOT EXISTS factory_{table}_{action} BEFORE {action} ON {table} "
                    "BEGIN SELECT RAISE(ABORT,'append-only factory history'); END")
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> FactoryStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
