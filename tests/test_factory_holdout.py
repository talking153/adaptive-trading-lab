from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from adaptive_trading_lab.factory import holdout
from adaptive_trading_lab.factory.holdout import (HoldoutAlreadyEvaluatedError, HoldoutError, HoldoutFrame,
                                                  HoldoutLock, HoldoutNotLockedError, HoldoutRegistry,
                                                  HoldoutTamperedError, ResearchFrame, add_lock,
                                                  holdout_status, load_registry, open_holdout_once, pin,
                                                  recent_lock, research_view, timeframe_delta)
from adaptive_trading_lab.factory.store import FactoryStore
from factory_helpers import LOCK_START, MARKET, PRISTINE, make_lock, make_registry, market_data, write_locks


@pytest.fixture()
def store(tmp_path: Path):
    with FactoryStore(tmp_path / "factory.sqlite3") as value:
        yield value


def test_lock_file_round_trip_and_checksum(tmp_path: Path) -> None:
    path = tmp_path / "locks.json"
    registry = write_locks(path, "AAA", "BBB")
    loaded = load_registry(path)
    assert loaded == registry and loaded.checksum == json.loads(path.read_text())["checksum"]


def test_edited_lock_file_fails_its_checksum(tmp_path: Path) -> None:
    path = tmp_path / "locks.json"
    write_locks(path)
    document = json.loads(path.read_text())
    document["locks"][0]["start_utc"] = "2022-06-20T00:00:00+00:00"   # try to shrink the holdout
    path.write_text(json.dumps(document))
    with pytest.raises(HoldoutTamperedError, match="checksum"):
        load_registry(path)


def test_recomputed_checksum_is_still_caught_by_the_pinned_lock(store: FactoryStore) -> None:
    pin(make_registry(), store)
    moved = HoldoutRegistry((make_lock(start="2022-06-15T00:00:00+00:00"),))   # valid file, new checksum
    with pytest.raises(HoldoutTamperedError, match="pinned"):
        pin(moved, store)
    with pytest.raises(HoldoutTamperedError, match="removed"):
        pin(HoldoutRegistry(()), store)


def test_pinned_locks_cannot_be_rewritten_in_the_database(store: FactoryStore) -> None:
    pin(make_registry(), store)
    for statement in ("UPDATE holdout_locks SET document='{}'", "DELETE FROM holdout_locks"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            store.connection.execute(statement)


def test_existing_lock_cannot_be_replaced_but_new_markets_can_be_added(tmp_path: Path) -> None:
    path = tmp_path / "locks.json"
    write_locks(path)
    with pytest.raises(HoldoutError, match="cannot be replaced"):
        add_lock(path, make_lock(start="2022-08-01T00:00:00+00:00", pristine="2022-08-01T00:00:00+00:00"))
    add_lock(path, make_lock("MNQ"))
    assert {lock.market for lock in load_registry(path).locks} == {MARKET, "MNQ"}


def test_recent_lock_covers_the_last_six_months() -> None:
    lock = recent_lock("MNQ", pd.Timestamp("2026-11-10T21:00:00Z"), note="first download")
    assert lock.start == pd.Timestamp("2026-05-10T21:00:00Z") == lock.pristine_from and lock.end is None


def test_lock_validation() -> None:
    with pytest.raises(ValueError):
        make_lock(pristine="2022-05-01T00:00:00+00:00")          # pristine before start
    with pytest.raises(ValueError):
        make_lock(start="2022-06-01T00:00:00")                    # naive timestamp
    with pytest.raises(ValueError):
        timeframe_delta("1w")
    assert timeframe_delta("15m") == pd.Timedelta(minutes=15)


def test_research_view_removes_every_locked_bar(store: FactoryStore) -> None:
    data = market_data()
    view = research_view(data, MARKET, "1h", make_registry(), store)
    assert isinstance(view, ResearchFrame) and view.dataset_id == f"{MARKET}:1h"
    # The last research bar opens 23:00 and closes exactly at the lock start.
    assert view.frame["timestamp"].iloc[-1] == pd.Timestamp(LOCK_START) - pd.Timedelta(hours=1)
    assert len(view.frame) == int((data["timestamp"] < pd.Timestamp(LOCK_START)).sum())


def test_bar_that_reaches_into_the_holdout_is_locked(store: FactoryStore) -> None:
    four_hour = market_data(1_200).iloc[::4].reset_index(drop=True)
    four_hour["timestamp"] = pd.date_range("2022-05-31T02:00:00Z", periods=len(four_hour), freq="4h")
    view = research_view(four_hour, MARKET, "4h", make_registry(), store)
    # 2022-05-31 22:00 + 4h = 02:00 on June 1st, past the lock: that bar must be dropped.
    assert view.frame["timestamp"].iloc[-1] == pd.Timestamp("2022-05-31T18:00:00Z")


def test_unlocked_market_cannot_be_used_at_all(store: FactoryStore) -> None:
    with pytest.raises(HoldoutNotLockedError):
        research_view(market_data(), "OTHER", "1h", make_registry(), store)
    with pytest.raises(HoldoutNotLockedError):
        load_registry(Path("does-not-exist.json"))


def test_guarded_frames_cannot_be_constructed_directly() -> None:
    with pytest.raises(HoldoutError):
        ResearchFrame(MARKET, "1h", market_data(), _token=object())
    with pytest.raises(HoldoutError):
        HoldoutFrame(MARKET, "1h", market_data(), 0, 0, "x", _token=object())


def test_holdout_is_one_shot_and_logged(store: FactoryStore) -> None:
    registry, data = make_registry(), market_data()
    frames = open_holdout_once({MARKET: data}, "1h", registry, store, subject_id="portfolio-a", command="test")
    frame = frames[MARKET]
    assert frame.frame["timestamp"].iloc[frame.holdout_start] == pd.Timestamp(LOCK_START)
    assert frame.frame["timestamp"].iloc[frame.pristine_start] == pd.Timestamp(PRISTINE)
    with pytest.raises(HoldoutAlreadyEvaluatedError):
        open_holdout_once({MARKET: data}, "1h", registry, store, subject_id="portfolio-b", command="test")
    with pytest.raises(HoldoutAlreadyEvaluatedError):   # not even the same subject again
        open_holdout_once({MARKET: data}, "1h", registry, store, subject_id="portfolio-a", command="test")
    log = store.connection.execute("SELECT subject_id, action FROM holdout_access_log ORDER BY id").fetchall()
    assert log == [("portfolio-a", "opened"), ("portfolio-b", "denied"), ("portfolio-a", "denied")]
    status = holdout_status(registry, store)[0]
    assert status["evaluated"] and status["evaluation"]["subject_id"] == "portfolio-a"
    assert not status["result_recorded"]


def test_multi_market_holdout_is_all_or_nothing(store: FactoryStore) -> None:
    registry, data = make_registry("AAA", "BBB"), market_data()
    open_holdout_once({"AAA": data}, "1h", registry, store, subject_id="first", command="test")
    with pytest.raises(HoldoutAlreadyEvaluatedError):
        open_holdout_once({"AAA": data, "BBB": data}, "1h", registry, store, subject_id="second", command="test")
    spent = [row[0] for row in store.connection.execute("SELECT market FROM holdout_evaluations")]
    assert spent == ["AAA"]   # BBB was not burned by the refused request


def test_holdout_request_without_locked_bars_is_refused_and_not_spent(store: FactoryStore) -> None:
    data = market_data()
    research_only = data.loc[data["timestamp"] < pd.Timestamp(LOCK_START) - pd.Timedelta(hours=1)]
    with pytest.raises(HoldoutError, match="no locked holdout bars"):
        open_holdout_once({MARKET: research_only}, "1h", make_registry(), store, subject_id="x", command="test")
    assert store.connection.execute("SELECT COUNT(*) FROM holdout_evaluations").fetchone()[0] == 0


def test_repository_lock_file_is_intact_and_locks_crypto() -> None:
    registry = load_registry(Path(__file__).resolve().parents[1] / holdout.DEFAULT_LOCK_FILE)
    for market in ("BTCUSDT", "ETHUSDT"):
        lock = registry.get(market)
        assert lock.start == pd.Timestamp("2026-07-10T10:00:00Z") and lock.end is None
        assert lock.pristine_from == pd.Timestamp("2026-09-09T06:00:00Z")
