import json
import sqlite3
from dataclasses import replace
from itertools import islice

import pandas as pd
import pytest

from adaptive_trading_lab import fleet
from adaptive_trading_lab.data import synthetic_regime_data
from adaptive_trading_lab.search import SearchResult, generate_candidates


@pytest.fixture
def setup_fleet(tmp_path):
    frame = synthetic_regime_data(320)
    inputs = {market: tmp_path / f"{market}.csv" for market in ("BTCUSDT", "ETHUSDT")}
    for path in inputs.values():
        frame.to_csv(path, index=False)
    settings = {"registry_path": tmp_path / "fleet.sqlite3", "state_path": tmp_path / "fleet.json",
                "holdout_bars": 40, "candidates": list(islice(generate_candidates(), 4))}
    return inputs, settings


def test_cycle_advances_without_replacement_and_completed_target_replays(setup_fleet):
    inputs, settings = setup_fleet
    first = fleet.run_fleet_cycle(inputs, batch_size=3, through_cursor=3, **settings)
    repeat = fleet.run_fleet_cycle(inputs, batch_size=3, through_cursor=3, **settings)
    assert first["counts"] == repeat["counts"]
    assert repeat["cycle"]["attempts"] == 0
    assert first["counts"]["unique_bots"] == first["counts"]["bot_market_evaluations"] == 3
    last = fleet.run_fleet_cycle(inputs, batch_size=10, **settings)
    assert last["generator"]["cursor"] == last["generator"]["capacity"] == 8
    assert last["generator"]["exhausted"]
    assert last["counts"]["unique_bots"] == 8
    assert last["counts"]["generation_attempts"] == 8
    assert last["counts"]["bot_market_evaluations"] == 8
    assert last["counts"]["duplicate_skips"] == 0
    assert sum(last["counts"]["lifecycle"].values()) == 8
    for status in ("validated", "shadow", "champion"):
        assert last["counts"]["lifecycle"][status] == 0
    exhausted = fleet.run_fleet_cycle(inputs, **settings)
    assert exhausted["counts"] == last["counts"]
    assert json.loads(settings["state_path"].read_text())["counts"] == last["counts"]
    with sqlite3.connect(settings["registry_path"]) as db:
        assert db.execute("SELECT COUNT(DISTINCT candidate_index) FROM generation_attempts").fetchone()[0] == 8


def test_permutation_covers_space_once():
    for size in (1, 2, 19, 64, 150):
        traversal = [fleet.traversal_index(i, size, 7) for i in range(size)]
        assert sorted(traversal) == list(range(size))
        assert traversal == [fleet.traversal_index(i, size, 7) for i in range(size)]
    assert [fleet.traversal_index(i, 64, 7) for i in range(64)] != [fleet.traversal_index(i, 64, 9) for i in range(64)]


def test_semantic_duplicate_attempts_are_counted_but_not_evaluated(setup_fleet):
    inputs, settings = setup_fleet
    spec = settings["candidates"][0]
    settings["candidates"] = [spec, replace(spec, name="alias")]
    state = fleet.run_fleet_cycle(inputs, batch_size=4, **settings)
    assert state["counts"]["generation_attempts"] == 4
    assert state["counts"]["unique_bots"] == 2
    assert state["counts"]["duplicate_skips"] == 2
    assert state["counts"]["bot_market_evaluations"] == 2


def test_appended_data_never_moves_or_enters_epoch_holdout(setup_fleet, monkeypatch):
    inputs, settings = setup_fleet
    seen = []
    def screen(frame, candidates, *, config):
        seen.append((frame.timestamp.iloc[-1].isoformat(), len(frame)))
        assert config.fee_bps == 5 and config.slippage_bps == 2
        return [SearchResult(spec, {"trades": 30., "expectancy": .001, "total_return": .03}, .3) for spec in candidates]
    monkeypatch.setattr(fleet, "screen_candidates", screen)
    before = fleet.run_fleet_cycle(inputs, batch_size=2, **settings)
    for path in inputs.values():
        frame = pd.read_csv(path, float_precision="round_trip")
        extra = frame.iloc[-1:].copy()
        extra["timestamp"] = pd.to_datetime(extra.timestamp, utc=True) + pd.Timedelta(hours=1)
        pd.concat([frame, extra], ignore_index=True).to_csv(path, index=False)
    after = fleet.run_fleet_cycle(inputs, batch_size=2, **settings)
    assert before["dataset"]["markets"] == after["dataset"]["markets"]
    assert after["dataset"]["available"]["BTCUSDT"]["rows"] == 321
    assert after["dataset"]["available"]["BTCUSDT"]["sha256"] != before["dataset"]["available"]["BTCUSDT"]["sha256"]
    discovery = before["dataset"]["markets"]["BTCUSDT"]["discovery"]
    assert all(span == (discovery["end_utc"], 280) for span in seen)
    assert after["dataset"]["holdout_evaluations"] == 0
    assert after["top_screened"]
    assert all(row["validation_reason"] == "not_validated" and row["status"] == "screened" for row in after["top_screened"])


def test_changed_frozen_content_is_rejected_before_more_evaluations(setup_fleet):
    inputs, settings = setup_fleet
    fleet.run_fleet_cycle(inputs, batch_size=2, **settings)
    frame = pd.read_csv(inputs["BTCUSDT"], float_precision="round_trip")
    frame.loc[len(frame)-1, "volume"] += 1
    frame.to_csv(inputs["BTCUSDT"], index=False)
    with pytest.raises(ValueError, match="immutable holdout content"):
        fleet.run_fleet_cycle(inputs, batch_size=2, **settings)
    with sqlite3.connect(settings["registry_path"]) as db:
        assert db.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0] == 2


def test_failure_rolls_back_attempts_cursor_and_results(setup_fleet, monkeypatch):
    inputs, settings = setup_fleet
    def fail(*args, **kwargs):
        raise RuntimeError("screen failed")
    monkeypatch.setattr(fleet, "screen_candidates", fail)
    with pytest.raises(RuntimeError, match="screen failed"):
        fleet.run_fleet_cycle(inputs, **settings)
    with sqlite3.connect(settings["registry_path"]) as db:
        for table in ("bots", "generation_attempts", "generation_cursor", "evaluations"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


def test_generator_cannot_silently_restart_with_changed_seed(setup_fleet):
    inputs, settings = setup_fleet
    fleet.run_fleet_cycle(inputs, batch_size=2, **settings)
    with pytest.raises(ValueError, match="immutable"):
        fleet.run_fleet_cycle(inputs, seed=8, **settings)


def roll_live_window(inputs, bars=2):
    for path in inputs.values():
        frame = pd.read_csv(path, float_precision="round_trip")
        extras = pd.concat([frame.iloc[-1:]] * bars, ignore_index=True)
        extras["timestamp"] = pd.date_range(pd.Timestamp(frame.timestamp.iloc[-1]) + pd.Timedelta(hours=1), periods=bars, freq="h")
        pd.concat([frame.iloc[bars:], extras], ignore_index=True).to_csv(path, index=False)


def test_rolling_source_pruning_replays_and_screens_original_artifact(setup_fleet, monkeypatch):
    inputs, settings = setup_fleet
    before = fleet.run_fleet_cycle(inputs, batch_size=2, through_cursor=2, **settings)
    roll_live_window(inputs)
    replay = fleet.run_fleet_cycle(inputs, batch_size=2, through_cursor=2, **settings)
    assert replay["counts"] == before["counts"]
    assert replay["cycle"]["attempts"] == 0
    assert replay["dataset"]["markets"] == before["dataset"]["markets"]
    assert replay["dataset"]["available"]["BTCUSDT"]["rows"] == 320
    seen = []
    def screen(frame, candidates, *, config):
        seen.append((frame.timestamp.iloc[0].isoformat(), frame.timestamp.iloc[-1].isoformat(), len(frame)))
        return [SearchResult(spec, {"trades": 30., "expectancy": .001, "total_return": .03}, .3) for spec in candidates]
    monkeypatch.setattr(fleet, "screen_candidates", screen)
    advanced = fleet.run_fleet_cycle(inputs, batch_size=2, **settings)
    frozen = before["dataset"]["markets"]["BTCUSDT"]["discovery"]
    assert seen and all(span == (frozen["start_utc"], frozen["end_utc"], 280) for span in seen)
    assert advanced["counts"]["bot_market_evaluations"] == 4


def test_artifact_hash_is_verified_before_replay(setup_fleet):
    from pathlib import Path
    import numpy as np
    inputs, settings = setup_fleet
    state = fleet.run_fleet_cycle(inputs, batch_size=2, **settings)
    artifact = Path(state["dataset"]["discovery_artifacts"]["BTCUSDT"]["path"])
    with np.load(artifact, allow_pickle=False) as original:
        contents = {key: original[key] for key in original.files}
    contents["values"][0, -1] += 1
    np.savez(artifact, **contents)
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        fleet.run_fleet_cycle(inputs, through_cursor=2, **settings)


def test_explicit_migration_preserves_legacy_and_reevaluates_existing_bots(setup_fleet):
    from pathlib import Path
    inputs, settings = setup_fleet
    first = fleet.run_fleet_cycle(inputs, batch_size=2, **settings)
    # Model the original release: metadata exists, but discovery bytes were never saved.
    for artifact in first["dataset"]["discovery_artifacts"].values():
        Path(artifact["path"]).unlink()
    roll_live_window(inputs)
    with pytest.raises(fleet.DiscoveryUnavailable, match="original content unavailable"):
        fleet.run_fleet_cycle(inputs, through_cursor=2, **settings)
    migrated = fleet.run_fleet_cycle(inputs, epoch_id="discovery-v2", migrate_from="discovery-v1", batch_size=2, **settings)
    assert migrated["counts"]["unique_bots"] == 2
    assert migrated["counts"]["bot_market_evaluations"] == 4
    assert migrated["counts"]["duplicate_skips"] == 2
    assert migrated["epoch_evaluations"] == 2
    assert migrated["generator"]["generator_id"] != first["generator"]["generator_id"]
    assert {row["epoch_id"]: row["status"] for row in migrated["epochs"]} == {"discovery-v1": "legacy_unrecoverable", "discovery-v2": "active"}
    for market in inputs:
        old = first["dataset"]["markets"][market]
        new = migrated["dataset"]["markets"][market]
        assert old["holdout"] == new["holdout"]
        assert old["discovery"]["end_utc"] == new["discovery"]["end_utc"]
        assert new["discovery"]["rows"] == old["discovery"]["rows"] - 2
    # Default calls now resolve the explicitly activated replacement epoch.
    replay = fleet.run_fleet_cycle(inputs, through_cursor=2, **settings)
    assert replay["counts"] == migrated["counts"]
    assert replay["dataset"]["epoch_id"] == "discovery-v2"
    with sqlite3.connect(settings["registry_path"]) as db:
        assert db.execute("SELECT COUNT(*) FROM evaluations WHERE epoch_id='discovery-v1'").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM dataset_epochs").fetchone()[0] == 2


def test_historical_replay_discloses_displayed_epoch_without_reactivation(setup_fleet):
    from adaptive_trading_lab.fleet_registry import FleetRegistry
    inputs, settings = setup_fleet
    fleet.run_fleet_cycle(inputs, epoch_id="old", batch_size=2, through_cursor=2, **settings)
    newer = fleet.run_fleet_cycle(inputs, epoch_id="new", migrate_from="old", batch_size=2, through_cursor=2, **settings)
    historical = fleet.run_fleet_cycle(inputs, epoch_id="old", through_cursor=2, **settings)
    assert historical["dataset"]["epoch_id"] == historical["displayed_epoch_id"] == "old"
    assert historical["displayed_epoch_role"] == "historical"
    assert historical["active_epoch_id"] == "new"
    assert historical["counts"] == newer["counts"]
    assert {row["epoch_id"]: row["status"] for row in historical["epochs"]} == {"old": "superseded", "new": "active"}
    published = json.loads(settings["state_path"].read_text())
    assert published["displayed_epoch_role"] == "historical"
    assert published["active_epoch_id"] == "new"
    registry = FleetRegistry(settings["registry_path"])
    try:
        assert registry.active_epoch_id() == "new"
    finally:
        registry.close()
    default = fleet.run_fleet_cycle(inputs, through_cursor=2, **settings)
    assert default["dataset"]["epoch_id"] == default["displayed_epoch_id"] == default["active_epoch_id"] == "new"
    assert default["displayed_epoch_role"] == "active"
    assert default["counts"] == historical["counts"]
