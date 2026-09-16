"""One bounded, restartable discovery cycle. The sealed tail is never screened."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .backtest import BacktestConfig
from .data import REQUIRED_COLUMNS, validate_ohlcv
from .dsl import StrategySpec
from .fleet_models import (DatasetSnapshot, FleetBot, GENERATOR_VERSION,
                           IMPLEMENTATION_VERSION, canonical_json, fingerprint, strategy_semantics)
from .fleet_registry import FleetRegistry, utc_now
from .search import generate_candidates, screen_candidates


def traversal_index(position: int, capacity: int, seed: int) -> int:
    """Versioned affine permutation: bounded memory, deterministic, no replacement."""
    if not 0 <= position < capacity:
        raise ValueError("Cursor is outside the search space")
    digest = int(hashlib.sha256(str(seed).encode("ascii")).hexdigest(), 16)
    stride = digest % capacity or 1
    while math.gcd(stride, capacity) != 1:
        stride += 1
    return (position * stride + (digest >> 64) % capacity) % capacity


def _snapshot(frame: pd.DataFrame, market: str) -> DatasetSnapshot:
    # Canonical numeric bytes include funding; timestamp/content access here is
    # fingerprinting only. The holdout frame never enters an indicator or scorer.
    columns = list(REQUIRED_COLUMNS[1:])
    if "funding_rate" in frame:
        columns.append("funding_rate")
    digest = hashlib.sha256(canonical_json(columns).encode("ascii"))
    digest.update(frame["timestamp"].astype("int64").to_numpy(dtype="<i8").tobytes())
    digest.update(frame[columns].to_numpy(dtype="<f8").tobytes())
    return DatasetSnapshot(market, "1h", frame.timestamp.iloc[0].isoformat(),
                           frame.timestamp.iloc[-1].isoformat(), len(frame), digest.hexdigest())


def _load_inputs(inputs: dict[str, Path]) -> dict[str, pd.DataFrame]:
    if set(inputs) != {"BTCUSDT", "ETHUSDT"}:
        raise ValueError("The initial fleet requires BTCUSDT and ETHUSDT discovery inputs")
    frames = {}
    for market, path in sorted(inputs.items()):
        frame = validate_ohlcv(pd.read_csv(path, float_precision="round_trip"))
        if len(frame) < 2 or not frame.timestamp.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
            raise ValueError(f"{market}: fleet requires uninterrupted hourly bars")
        if "funding_rate" in frame:
            frame["funding_rate"] = pd.to_numeric(frame["funding_rate"], errors="raise")
            if not np.isfinite(frame.funding_rate).all():
                raise ValueError(f"{market}: non-finite funding rate")
        frames[market] = frame
    if not frames["BTCUSDT"].timestamp.equals(frames["ETHUSDT"].timestamp):
        raise ValueError("Fleet markets must have matching hourly timestamps")
    return frames


class DiscoveryUnavailable(ValueError):
    """A legacy epoch cannot be reconstructed exactly from the remaining source."""


def _discovery_artifact(registry: FleetRegistry, epoch_id: str, market: str,
                        expected: dict, source: pd.DataFrame) -> tuple[pd.DataFrame, Path]:
    path = (registry.path.parent / "fleet_snapshots" / fingerprint(epoch_id)
            / f"{market}-{expected['sha256']}.npz").resolve()
    if not path.exists():
        if source.empty or _snapshot(source, market).to_dict() != expected:
            raise DiscoveryUnavailable(f"{epoch_id}/{market}: frozen discovery artifact absent and original content unavailable; migrate to an explicit new epoch")
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = list(REQUIRED_COLUMNS[1:]) + (["funding_rate"] if "funding_rate" in source else [])
        fd, temporary = tempfile.mkstemp(prefix="discovery-", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                np.savez(stream, timestamp=source.timestamp.astype("int64").to_numpy(dtype="<i8"),
                         values=source[columns].to_numpy(dtype="<f8"), columns=np.asarray(columns))
                stream.flush()
                os.fsync(stream.fileno())
            # Exclusive publication never replaces a previously frozen artifact.
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        finally:
            os.unlink(temporary)
    with np.load(path, allow_pickle=False) as archive:
        frozen = pd.DataFrame(archive["values"], columns=archive["columns"].tolist())
        frozen.insert(0, "timestamp", pd.to_datetime(archive["timestamp"], utc=True))
    frozen = validate_ohlcv(frozen)
    if _snapshot(frozen, market).to_dict() != expected:
        raise ValueError(f"{epoch_id}/{market}: frozen discovery artifact hash mismatch")
    return frozen, path


def _epoch(registry: FleetRegistry, frames: dict[str, pd.DataFrame],
           epoch_id: str, holdout_bars: int) -> tuple[dict, dict[str, pd.DataFrame]]:
    db = registry.connection
    existing = db.execute("SELECT metadata_json FROM dataset_epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
    metadata = json.loads(existing[0]) if existing else {"holdout_bars": holdout_bars, "markets": {}}
    if metadata["holdout_bars"] != holdout_bars:
        raise ValueError("The epoch holdout size is immutable")
    discovery_frames = {}
    artifacts = {}
    current = {}
    for market, frame in frames.items():
        current[market] = _snapshot(frame, market).to_dict()
        if existing:
            frozen = metadata["markets"][market]
            discovery = frame.loc[frame.timestamp.between(frozen["discovery"]["start_utc"], frozen["discovery"]["end_utc"])]
        else:
            discovery, holdout = frame.iloc[:-holdout_bars], frame.iloc[-holdout_bars:]
            # New epochs cannot turn any earlier sealed holdout into discovery.
            previous = [json.loads(row[0])["markets"][market]["holdout"] for row in
                        db.execute("SELECT metadata_json FROM dataset_epochs")]
            protected = min(previous, key=lambda span: span["start_utc"]) if previous else None
            if protected:
                discovery = frame.loc[frame.timestamp < pd.Timestamp(protected["start_utc"])]
            if len(discovery) < 200:
                raise ValueError("At least 200 discovery bars are required before the sealed holdout")
            metadata["markets"][market] = {
                "available_at_freeze": current[market],
                "discovery": _snapshot(discovery, market).to_dict(),
                "holdout": protected or _snapshot(holdout, market).to_dict(),
            }
            frozen = metadata["markets"][market]
        # A complete live holdout can still be fingerprint-checked. Missing rows
        # due to rolling retention do not invalidate its historical sealed hash.
        holdout = frame.loc[frame.timestamp.between(frozen["holdout"]["start_utc"], frozen["holdout"]["end_utc"])]
        if len(holdout) == frozen["holdout"]["rows"] and _snapshot(holdout, market).to_dict() != frozen["holdout"]:
            raise ValueError(f"{market}: immutable holdout content changed")
        discovery_frames[market], artifact = _discovery_artifact(registry, epoch_id, market, frozen["discovery"], discovery)
        artifacts[market] = {"path": str(artifact), "sha256": frozen["discovery"]["sha256"], "verified": True}
    if not existing:
        db.execute("INSERT INTO dataset_epochs VALUES (?,?,?)", (epoch_id, canonical_json(metadata), utc_now()))
    for market, artifact in artifacts.items():
        db.execute("INSERT OR IGNORE INTO dataset_artifacts VALUES (?,?,?,?,?,?)",
                   (epoch_id, market, "discovery", artifact["sha256"], artifact["path"], utc_now()))
    # Artifact verification is not an activation request. Historical replay must
    # preserve the epoch's existing superseded/legacy lifecycle.
    if not db.execute("SELECT 1 FROM dataset_epoch_events WHERE epoch_id=?", (epoch_id,)).fetchone():
        registry.epoch_event(epoch_id, "active", "frozen_discovery_artifacts_verified")
    for market, frozen in metadata["markets"].items():
        for kind, snapshot in {**frozen, "available": current[market]}.items():
            db.execute("INSERT OR IGNORE INTO dataset_snapshots VALUES (?,?,?,?,?,?)",
                       (epoch_id, market, kind, snapshot["sha256"], canonical_json(snapshot), utc_now()))
    return {**metadata, "epoch_id": epoch_id, "available": current, "discovery_artifacts": artifacts,
            "holdout_sealed": True, "holdout_evaluations": 0}, discovery_frames


def _publish(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix="fleet-", suffix=".json.tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(state, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        # Windows readers may briefly hold a non-delete-sharing file handle.
        # Keep replacement atomic; never truncate the visible projection.
        for attempt in range(7):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                if attempt == 6:
                    raise
                time.sleep(.02 * (2 ** attempt))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run_fleet_cycle(
    inputs: dict[str, Path], *, registry_path: Path = Path("state/fleet.sqlite3"),
    state_path: Path = Path("state/fleet.json"), batch_size: int = 200,
    seed: int = 7, epoch_id: str | None = None, holdout_bars: int = 1_440,
    through_cursor: int | None = None, candidates: Iterable[StrategySpec] | None = None,
    migrate_from: str | None = None,
) -> dict:
    """Advance at most batch_size bot-market positions, optionally up to a fixed target.

    Replaying a completed through_cursor only rebuilds the projection. Default
    calls advance the next batch. All authoritative history is committed together.
    """
    if batch_size < 1 or batch_size > 10_000 or holdout_bars < 1:
        raise ValueError("Require batch size 1..10,000 and a positive holdout size")
    if through_cursor is not None and through_cursor < 0:
        raise ValueError("through_cursor cannot be negative")
    frames = _load_inputs(inputs)
    catalog = [replace(spec, max_holding_minutes=min(spec.max_holding_minutes, 1_380),
                       max_holding_bars=min(spec.max_holding_bars, 23))
               for spec in (generate_candidates() if candidates is None else candidates)]
    if not catalog:
        raise ValueError("The candidate catalog is empty")
    markets = sorted(frames)
    capacity = len(catalog) * len(markets)
    config = BacktestConfig()
    protocol = {"implementation_version": IMPLEMENTATION_VERSION, "costs": asdict(config),
                "stage": "discovery_screen", "minimum_trades": 20,
                "promotion_allowed": False}
    registry = FleetRegistry(registry_path)
    db = registry.connection
    try:
        db.execute("BEGIN IMMEDIATE")
        if migrate_from and (not epoch_id or migrate_from == epoch_id):
            raise ValueError("Migration requires an explicit, different target epoch")
        if epoch_id is None:
            epoch_id = registry.active_epoch_id() or "discovery-v1"
        if migrate_from:
            if not db.execute("SELECT 1 FROM dataset_epochs WHERE epoch_id=?", (migrate_from,)).fetchone():
                raise ValueError("Migration source epoch does not exist")
            try:
                _epoch(registry, frames, migrate_from, holdout_bars)
            except DiscoveryUnavailable as error:
                registry.epoch_event(migrate_from, "legacy_unrecoverable", str(error))
            else:
                registry.epoch_event(migrate_from, "superseded", f"explicit migration to {epoch_id}")
        generator = {"version": GENERATOR_VERSION, "seed": seed, "capacity": capacity,
                     "catalog_sha256": fingerprint([strategy_semantics(spec) for spec in catalog]),
                     "markets": markets, "interval": "1h", "epoch_id": epoch_id, "protocol": protocol}
        generator_id = fingerprint({"epoch_id": epoch_id, "protocol": protocol, "version": GENERATOR_VERSION})
        legacy = db.execute("SELECT config_json FROM generators WHERE generator_id='default'").fetchone()
        if legacy:
            legacy_config = json.loads(legacy[0])
            if legacy_config["epoch_id"] == epoch_id and legacy_config["protocol"] == protocol:
                generator_id = "default"
        existing = db.execute("SELECT config_json FROM generators WHERE generator_id=?", (generator_id,)).fetchone()
        if existing and existing[0] != canonical_json(generator):
            raise ValueError("Generator/epoch/protocol is immutable; use the original configuration")
        dataset, discovery = _epoch(registry, frames, epoch_id, holdout_bars)
        db.execute("INSERT OR IGNORE INTO generators VALUES (?,?,?)", (generator_id, canonical_json(generator), utc_now()))
        start = db.execute("SELECT COALESCE(MAX(position),0) FROM generation_cursor WHERE generator_id=?", (generator_id,)).fetchone()[0]
        end = max(start, min(capacity, start + batch_size, through_cursor if through_cursor is not None else capacity))
        if end > start and db.execute("SELECT 1 FROM validation_experiments LIMIT 1").fetchone():
            raise ValueError("An internal validation reserve is locked. Use fleet-validate for new training-only candidates; fleet-cycle permits completed-target replay only")
        pending: dict[str, list[FleetBot]] = {market: [] for market in markets}
        queued = set()
        for position in range(start, end):
            index = traversal_index(position, capacity, seed)
            bot = FleetBot(catalog[index // len(markets)], markets[index % len(markets)])
            created = registry.register_bot(bot)
            db.execute("INSERT INTO generation_attempts VALUES (?,?,?,?,?,?)",
                       (generator_id, position, index, bot.bot_id, int(not created), utc_now()))
            sha256 = dataset["markets"][bot.market]["discovery"]["sha256"]
            if bot.bot_id not in queued and not registry.has_evaluation(bot.bot_id, epoch_id, sha256, protocol):
                pending[bot.market].append(bot)
                queued.add(bot.bot_id)
        for market, bots in pending.items():
            if not bots:
                continue
            results = screen_candidates(discovery[market], [bot.strategy for bot in bots], config=config)
            for result in results:
                bot = FleetBot(result.strategy, market)
                record = {"screening_score": result.screening_score, **result.metrics}
                passed = (result.metrics["trades"] >= 20 and result.metrics["expectancy"] > 0
                          and result.metrics["total_return"] > 0)
                record["status"] = "screened" if passed else "rejected"
                registry.evaluate(bot.bot_id, epoch_id, dataset["markets"][market]["discovery"]["sha256"], protocol, record)
                registry.event(bot.bot_id, "screened" if passed else "rejected",
                               f"{epoch_id}:{fingerprint(protocol)}:" + ("not_validated" if passed else "discovery_filter_failed_not_validated"))
        db.execute("INSERT OR IGNORE INTO generation_cursor VALUES (?,?,?)", (generator_id, end, utc_now()))
        active_epoch_id = registry.active_epoch_id()
        counts = registry.counts()
        state = {
            "schema_version": 1, "completed_at": utc_now(),
            "status": "internally_validated_only" if counts["lifecycle"]["validated"] else "no_validated_strategy",
            "validation_reason": "Discovery screening alone is not validation; see the separate per-bot experiment evidence",
            "counts": counts, "generator": {**generator, "generator_id": generator_id, "cursor": end, "exhausted": end == capacity},
            "cycle": {"start_cursor": start, "end_cursor": end, "attempts": end - start},
            "dataset": dataset, "epochs": registry.epochs(), "top_screened": registry.top_screened(epoch_id=epoch_id),
            "active_epoch_id": active_epoch_id, "displayed_epoch_id": epoch_id,
            "displayed_epoch_role": "active" if epoch_id == active_epoch_id else "historical",
            "epoch_evaluations": db.execute("SELECT COUNT(*) FROM evaluations WHERE epoch_id=?", (epoch_id,)).fetchone()[0],
            "max_holding_minutes": 1_380, "paper": "locked", "live": "disabled",
        }
        # History commits before projection. Reacquire the writer lock and verify
        # the cursor so concurrent cycles cannot publish an older state over a newer
        # one. After projection failure, replay the target to republish safely.
        db.execute("COMMIT")
        db.execute("BEGIN IMMEDIATE")
        latest = db.execute("SELECT MAX(position) FROM generation_cursor WHERE generator_id=?", (generator_id,)).fetchone()[0]
        if latest == end:
            _publish(state_path, state)
        db.execute("COMMIT")
        return state
    except BaseException as error:
        if db.in_transaction:
            db.execute("ROLLBACK")
        if isinstance(error, DiscoveryUnavailable) and epoch_id and db.execute("SELECT 1 FROM dataset_epochs WHERE epoch_id=?", (epoch_id,)).fetchone():
            registry.epoch_event(epoch_id, "legacy_unrecoverable", str(error))
        raise
    finally:
        registry.close()
