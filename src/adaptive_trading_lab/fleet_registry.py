"""Append-only SQLite history, with transactions owned by the fleet cycle."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .fleet_models import FleetBot, LIFECYCLES, canonical_json


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class FleetRegistry:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=60, isolation_level=None)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS bots (
                bot_id TEXT PRIMARY KEY, identity_json TEXT NOT NULL,
                spec_json TEXT NOT NULL, market TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dataset_epochs (
                epoch_id TEXT PRIMARY KEY, metadata_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS dataset_snapshots (
                epoch_id TEXT NOT NULL REFERENCES dataset_epochs,
                market TEXT NOT NULL, kind TEXT NOT NULL, sha256 TEXT NOT NULL,
                metadata_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(epoch_id, market, kind, sha256)
            );
            CREATE TABLE IF NOT EXISTS dataset_artifacts (
                epoch_id TEXT NOT NULL REFERENCES dataset_epochs, market TEXT NOT NULL,
                kind TEXT NOT NULL, sha256 TEXT NOT NULL, path TEXT NOT NULL,
                created_at TEXT NOT NULL, PRIMARY KEY(epoch_id,market,kind)
            );
            CREATE TABLE IF NOT EXISTS dataset_epoch_events (
                event_id INTEGER PRIMARY KEY, epoch_id TEXT NOT NULL REFERENCES dataset_epochs,
                status TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT NOT NULL,
                UNIQUE(epoch_id,status,reason)
            );
            CREATE TABLE IF NOT EXISTS generators (
                generator_id TEXT PRIMARY KEY, config_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS generation_cursor (
                generator_id TEXT NOT NULL REFERENCES generators,
                position INTEGER NOT NULL CHECK(position >= 0), created_at TEXT NOT NULL,
                PRIMARY KEY(generator_id, position)
            );
            CREATE TABLE IF NOT EXISTS generation_attempts (
                generator_id TEXT NOT NULL REFERENCES generators,
                position INTEGER NOT NULL, candidate_index INTEGER NOT NULL,
                bot_id TEXT NOT NULL REFERENCES bots, duplicate_skip INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY(generator_id, position), UNIQUE(generator_id, candidate_index)
            );
            CREATE TABLE IF NOT EXISTS evaluations (
                evaluation_id INTEGER PRIMARY KEY, bot_id TEXT NOT NULL REFERENCES bots,
                epoch_id TEXT NOT NULL REFERENCES dataset_epochs, discovery_sha256 TEXT NOT NULL,
                protocol_json TEXT NOT NULL, result_json TEXT NOT NULL, created_at TEXT NOT NULL,
                UNIQUE(bot_id, epoch_id, discovery_sha256, protocol_json)
            );
            CREATE TABLE IF NOT EXISTS lifecycle_events (
                event_id INTEGER PRIMARY KEY, bot_id TEXT NOT NULL REFERENCES bots,
                status TEXT NOT NULL CHECK(status IN ('generated','screened','rejected')),
                reason TEXT NOT NULL, created_at TEXT NOT NULL,
                UNIQUE(bot_id, status, reason)
            );
            CREATE TABLE IF NOT EXISTS validation_experiments (
                experiment_id TEXT PRIMARY KEY, epoch_id TEXT NOT NULL REFERENCES dataset_epochs,
                definition_json TEXT NOT NULL, created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS validation_stages (
                experiment_id TEXT NOT NULL REFERENCES validation_experiments,
                stage TEXT NOT NULL, evidence_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(experiment_id,stage)
            );
            CREATE TABLE IF NOT EXISTS validation_attempts (
                experiment_id TEXT NOT NULL REFERENCES validation_experiments,
                position INTEGER NOT NULL, candidate_index INTEGER NOT NULL, bot_id TEXT NOT NULL,
                semantic_hash TEXT NOT NULL, market TEXT NOT NULL, spec_json TEXT NOT NULL,
                eligible INTEGER NOT NULL, reasons_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(experiment_id,position), UNIQUE(experiment_id,candidate_index)
            );
            CREATE TABLE IF NOT EXISTS validation_training (
                experiment_id TEXT NOT NULL REFERENCES validation_experiments,
                bot_id TEXT NOT NULL REFERENCES bots, result_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(experiment_id,bot_id)
            );
            CREATE TABLE IF NOT EXISTS validation_finalists (
                experiment_id TEXT NOT NULL REFERENCES validation_experiments,
                bot_id TEXT NOT NULL REFERENCES bots, rank INTEGER NOT NULL,
                spec_sha256 TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(experiment_id,bot_id), UNIQUE(experiment_id,rank)
            );
            CREATE TABLE IF NOT EXISTS validation_folds (
                experiment_id TEXT NOT NULL, bot_id TEXT NOT NULL, fold INTEGER NOT NULL,
                cost_mode TEXT NOT NULL CHECK(cost_mode IN ('normal','stress')),
                evidence_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(experiment_id,bot_id,fold,cost_mode),
                FOREIGN KEY(experiment_id,bot_id) REFERENCES validation_finalists(experiment_id,bot_id)
            );
            CREATE TABLE IF NOT EXISTS validation_aggregates (
                experiment_id TEXT NOT NULL, bot_id TEXT NOT NULL, evidence_json TEXT NOT NULL,
                gate_json TEXT NOT NULL, created_at TEXT NOT NULL,
                PRIMARY KEY(experiment_id,bot_id),
                FOREIGN KEY(experiment_id,bot_id) REFERENCES validation_finalists(experiment_id,bot_id)
            );
            CREATE TABLE IF NOT EXISTS validation_lifecycle (
                experiment_id TEXT NOT NULL, bot_id TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('validated','rejected')),
                created_at TEXT NOT NULL, PRIMARY KEY(experiment_id,bot_id),
                FOREIGN KEY(experiment_id,bot_id) REFERENCES validation_aggregates(experiment_id,bot_id)
            );
        """)
        for table in ("bots", "dataset_epochs", "dataset_snapshots", "generators",
                      "generation_cursor", "generation_attempts", "evaluations", "lifecycle_events",
                      "dataset_artifacts", "dataset_epoch_events", "validation_experiments",
                      "validation_stages", "validation_attempts", "validation_training",
                      "validation_finalists", "validation_folds", "validation_aggregates", "validation_lifecycle"):
            for operation in ("UPDATE", "DELETE"):
                self.connection.execute(
                    f"CREATE TRIGGER IF NOT EXISTS immutable_{table}_{operation} "
                    f"BEFORE {operation} ON {table} BEGIN SELECT RAISE(ABORT, 'append-only history'); END"
                )

    def close(self) -> None:
        self.connection.close()

    def epoch_event(self, epoch_id: str, status: str, reason: str) -> None:
        self.connection.execute(
            "INSERT OR IGNORE INTO dataset_epoch_events(epoch_id,status,reason,created_at) VALUES (?,?,?,?)",
            (epoch_id, status, reason, utc_now()),
        )

    def epochs(self) -> list[dict[str, Any]]:
        return [dict(row) for row in self.connection.execute(
            "SELECT e.epoch_id, COALESCE(l.status,'legacy_without_artifact') AS status, l.reason "
            "FROM dataset_epochs e LEFT JOIN dataset_epoch_events l ON l.epoch_id=e.epoch_id "
            "AND l.event_id=(SELECT MAX(event_id) FROM dataset_epoch_events WHERE epoch_id=e.epoch_id)"
        )]

    def active_epoch_id(self) -> str | None:
        """Authoritative epoch selected for the next default cycle."""
        row = self.connection.execute(
            "SELECT epoch_id FROM dataset_epoch_events WHERE status='active' AND event_id IN "
            "(SELECT MAX(event_id) FROM dataset_epoch_events GROUP BY epoch_id) "
            "ORDER BY event_id DESC LIMIT 1"
        ).fetchone()
        return row[0] if row else None

    def has_evaluation(self, bot_id: str, epoch_id: str, sha256: str, protocol: dict) -> bool:
        return self.connection.execute(
            "SELECT 1 FROM evaluations WHERE bot_id=? AND epoch_id=? AND discovery_sha256=? AND protocol_json=?",
            (bot_id, epoch_id, sha256, canonical_json(protocol)),
        ).fetchone() is not None

    def register_bot(self, bot: FleetBot) -> bool:
        result = self.connection.execute(
            "INSERT OR IGNORE INTO bots VALUES (?, ?, ?, ?, ?)",
            (bot.bot_id, canonical_json(bot.identity), canonical_json(bot.strategy.to_dict()), bot.market, utc_now()),
        )
        if result.rowcount:
            self.event(bot.bot_id, "generated", "new_immutable_identity")
        return result.rowcount == 1

    def event(self, bot_id: str, status: str, reason: str) -> None:
        if status not in ("generated", "screened", "rejected"):
            raise ValueError("Direct promotion is prohibited; use the persisted per-bot validation gate")
        self.connection.execute(
            "INSERT OR IGNORE INTO lifecycle_events(bot_id,status,reason,created_at) VALUES (?,?,?,?)",
            (bot_id, status, reason, utc_now()),
        )

    def evaluate(self, bot_id: str, epoch_id: str, discovery_sha256: str,
                 protocol: dict[str, Any], result: dict[str, Any]) -> bool:
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO evaluations(bot_id,epoch_id,discovery_sha256,protocol_json,result_json,created_at) "
            "VALUES (?,?,?,?,?,?)",
            (bot_id, epoch_id, discovery_sha256, canonical_json(protocol), canonical_json(result), utc_now()),
        )
        return cursor.rowcount == 1

    def record_validation_outcome(self, experiment_id: str, bot_id: str) -> str:
        row = self.connection.execute(
            "SELECT gate_json FROM validation_aggregates WHERE experiment_id=? AND bot_id=?",
            (experiment_id, bot_id),
        ).fetchone()
        if row is None:
            raise ValueError("A persisted per-bot gate is required before promotion")
        gate = json.loads(row[0])
        if gate.get("passed") is True:
            from .fleet_validation import GATES, promotion_gate
            checks = gate.get("checks", [])
            expected = {(key, operator, threshold) for key, operator, threshold in GATES}
            supplied = {(check.get("metric"), check.get("operator"), check.get("threshold")) for check in checks}
            metrics = {check.get("metric"): check.get("value") for check in checks}
            folds = dict(self.connection.execute(
                "SELECT cost_mode,COUNT(*) FROM validation_folds WHERE experiment_id=? AND bot_id=? GROUP BY cost_mode",
                (experiment_id, bot_id),
            ).fetchall())
            if supplied != expected or not promotion_gate(metrics)["passed"] or min(folds.get("normal", 0), folds.get("stress", 0)) < 12:
                raise ValueError("Promotion requires the complete strict gate and >=12 persisted normal/stress folds")
        # Historical periods were exposed by earlier adaptive searches. A new
        # parameter combination and approximate DSR cannot restore clean OOS.
        # Keep numeric gates as diagnostics; this legacy protocol cannot promote.
        status = "rejected"
        self.connection.execute("INSERT OR IGNORE INTO validation_lifecycle VALUES (?,?,?,?)",
                                (experiment_id, bot_id, status, utc_now()))
        if status == "rejected":
            self.event(bot_id, "rejected", f"validation:{experiment_id}:historical_evidence_not_promotion_eligible")
        return status

    def counts(self) -> dict[str, Any]:
        counts = {}
        for name, table in (("unique_bots", "bots"), ("generation_attempts", "generation_attempts"),
                            ("bot_market_evaluations", "evaluations")):
            counts[name] = self.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        counts["duplicate_skips"] = self.connection.execute(
            "SELECT COALESCE(SUM(duplicate_skip),0) FROM generation_attempts"
        ).fetchone()[0]
        lifecycle = dict.fromkeys(LIFECYCLES, 0)
        for row in self.connection.execute(
            "SELECT status, COUNT(*) AS n FROM lifecycle_events WHERE event_id IN "
            "(SELECT MAX(event_id) FROM lifecycle_events GROUP BY bot_id) GROUP BY status"
        ):
            lifecycle[row["status"]] = row["n"]
        counts["lifecycle"] = lifecycle
        validated = {row[0] for row in self.connection.execute(
            "SELECT DISTINCT bot_id FROM validation_lifecycle WHERE status='validated'"
        )}
        for bot_id in validated:
            previous = self.connection.execute("SELECT status FROM lifecycle_events WHERE bot_id=? ORDER BY event_id DESC LIMIT 1", (bot_id,)).fetchone()
            if previous:
                lifecycle[previous[0]] -= 1
            lifecycle["validated"] += 1
        counts["validation_training_evaluations"] = self.connection.execute("SELECT COUNT(*) FROM validation_training").fetchone()[0]
        counts["validation_fold_evaluations"] = self.connection.execute("SELECT COUNT(*) FROM validation_folds").fetchone()[0]
        return counts

    def top_screened(self, limit: int = 15, *, epoch_id: str | None = None) -> list[dict[str, Any]]:
        rows = []
        for row in self.connection.execute(
            "SELECT e.*, b.spec_json, b.market, l.status FROM evaluations e JOIN bots b USING(bot_id) "
            "JOIN lifecycle_events l ON l.bot_id=b.bot_id WHERE l.event_id="
            "(SELECT MAX(event_id) FROM lifecycle_events WHERE bot_id=b.bot_id) "
            "AND (? IS NULL OR e.epoch_id=?)", (epoch_id, epoch_id)
        ):
            result = json.loads(row["result_json"])
            status = result.get("status", row["status"])
            if status != "screened":
                continue
            rows.append({
                "bot_id": row["bot_id"], "market": row["market"],
                "name": json.loads(row["spec_json"])["name"], "status": status,
                "validation_reason": "not_validated", "epoch_id": row["epoch_id"],
                "discovery_sha256": row["discovery_sha256"], **result,
            })
        return sorted(rows, key=lambda row: (-row["screening_score"], row["bot_id"]))[:limit]
