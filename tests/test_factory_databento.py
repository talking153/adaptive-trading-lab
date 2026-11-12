from __future__ import annotations

import gzip
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab import cli
from adaptive_trading_lab.factory.bars import cache_path, read_bars
from adaptive_trading_lab.factory.databento_import import (ImportFormatError, import_databento,
                                                           outright_pattern, read_databento_csv,
                                                           resolve_contract, roll_schedule, split_contracts)
from adaptive_trading_lab.factory.futures import MNQ, NQ, ContractMonth, expiry, session_dates
from adaptive_trading_lab.factory.holdout import load_registry
from adaptive_trading_lab.factory.store import FactoryStore
from factory_helpers import write_locks

MINUTES_PER_DAY = 120      # two hours of bars per weekday keeps the fixtures small


def _contract_rows(symbol: str, instrument_id: int, start: str, end: str, base: float, seed: int,
                   busy_until: str | None = None, busy_from: str | None = None) -> pd.DataFrame:
    """Bars on weekdays 14:00-16:00 UTC. Volume is high in the contract's 'front' period."""
    days = pd.bdate_range(start, end, tz="UTC")
    stamps = pd.DatetimeIndex(np.concatenate([
        (day + pd.Timedelta(hours=14) + pd.to_timedelta(np.arange(MINUTES_PER_DAY), unit="min")).to_numpy()
        for day in days]), tz="UTC")
    rng = np.random.default_rng(seed)
    close = base + np.cumsum(rng.normal(0, 1.0, size=len(stamps))).round(2)
    volume = np.full(len(stamps), 5.0)
    busy = np.ones(len(stamps), dtype=bool)
    if busy_until:
        busy &= stamps < pd.Timestamp(busy_until, tz="UTC")
    if busy_from:
        busy &= stamps >= pd.Timestamp(busy_from, tz="UTC")
    volume[busy] = 500.0
    return pd.DataFrame({"ts_event": stamps, "rtype": 33, "publisher_id": 1, "instrument_id": instrument_id,
                         "open": close - 0.25, "high": close + 1.0, "low": close - 1.0, "close": close,
                         "volume": volume, "symbol": symbol})


def _batch() -> pd.DataFrame:
    """NQ from 2018 and MNQ from mid-2019, plus spreads and an unrelated root, interleaved."""
    rows = [
        # NQ: H9 -> M9 -> U9; volume moves to the next contract on the Monday of roll week.
        _contract_rows("NQH9", 101, "2018-12-17", "2019-03-15", 7_000.0, 1, busy_until="2019-03-11"),
        _contract_rows("NQM9", 102, "2019-02-25", "2019-06-21", 7_050.0, 2, busy_from="2019-03-11",
                       busy_until="2019-06-17"),
        _contract_rows("NQU9", 103, "2019-06-03", "2019-08-30", 7_100.0, 3, busy_from="2019-06-17"),
        # MNQ starts with the September 2019 contract in this fixture.
        _contract_rows("MNQU9", 201, "2019-06-24", "2019-08-30", 7_100.0, 3, busy_from="2019-06-24"),
        _contract_rows("NQH9-NQM9", 301, "2019-03-01", "2019-03-08", -50.0, 4),      # calendar spread
        _contract_rows("ESH9", 401, "2019-03-01", "2019-03-08", 2_800.0, 5),          # another root
    ]
    return pd.concat(rows, ignore_index=True).sort_values(["ts_event", "instrument_id"]).reset_index(drop=True)


def _write_raw(path: Path, frame: pd.DataFrame) -> None:
    """Databento's default CSV encoding: nanosecond timestamps and 1e-9 fixed-point prices."""
    raw = frame.copy()
    raw["ts_event"] = raw["ts_event"].astype("int64")
    for column in ("open", "high", "low", "close"):
        raw[column] = (raw[column] * 1e9).round().astype("int64")
    raw["volume"] = raw["volume"].astype("int64")
    raw.to_csv(path, index=False)


def test_raw_and_pretty_encodings_read_identically(tmp_path: Path) -> None:
    batch = _batch().iloc[:500]
    _write_raw(tmp_path / "raw.csv", batch)
    pretty = batch.copy()
    pretty["ts_event"] = pretty["ts_event"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f000Z")
    pretty.to_csv(tmp_path / "pretty.csv", index=False)
    with gzip.open(tmp_path / "raw.csv.gz", "wb") as stream:
        stream.write((tmp_path / "raw.csv").read_bytes())
    raw = read_databento_csv(tmp_path / "raw.csv")
    pd.testing.assert_frame_equal(raw, read_databento_csv(tmp_path / "pretty.csv"), check_dtype=False)
    pd.testing.assert_frame_equal(raw, read_databento_csv(tmp_path / "raw.csv.gz"))
    assert raw["timestamp"].iloc[0] == batch["ts_event"].iloc[0]         # ts_event is the bar's START
    np.testing.assert_allclose(raw["close"], batch["close"].iloc[:500])


def test_file_without_symbols_is_rejected_with_a_hint(tmp_path: Path) -> None:
    _batch().iloc[:10].drop(columns="symbol").to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ImportFormatError, match="symbol mapping"):
        read_databento_csv(tmp_path / "bad.csv")


def test_outright_filter_excludes_spreads_and_other_roots() -> None:
    pattern = outright_pattern(NQ)
    assert pattern.match("NQH9") and pattern.match("NQZ6")
    for other in ("NQH9-NQM9", "MNQH9", "NQF9", "NQH", "ESH9", "NQH19"):
        assert not pattern.match(other), other
    assert outright_pattern(MNQ).match("MNQU9") and not outright_pattern(MNQ).match("NQU9")


def test_one_digit_year_codes_are_resolved_by_when_the_contract_traded() -> None:
    assert resolve_contract(NQ, "NQH6", pd.Timestamp("2016-03-17T20:00Z")) == ContractMonth(2016, 3, "NQ")
    assert resolve_contract(NQ, "NQH6", pd.Timestamp("2026-03-19T20:00Z")) == ContractMonth(2026, 3, "NQ")
    assert resolve_contract(NQ, "NQH6", pd.Timestamp("2025-11-12T20:00Z")) == ContractMonth(2026, 3, "NQ")
    assert resolve_contract(NQ, "NQZ5", pd.Timestamp("2015-12-18T14:00Z")) == ContractMonth(2015, 12, "NQ")
    with pytest.raises(ImportFormatError):
        resolve_contract(NQ, "NQH6-NQM6", pd.Timestamp("2016-03-17T20:00Z"))


def test_same_code_a_decade_apart_becomes_two_contracts() -> None:
    old = _contract_rows("NQH6", 11, "2016-02-01", "2016-03-18", 4_000.0, 1)
    new = _contract_rows("NQH6", 99, "2026-02-02", "2026-03-20", 20_000.0, 2)
    frame = pd.concat([old, new]).rename(columns={"ts_event": "timestamp"})
    contracts = split_contracts(frame, NQ)
    assert sorted(contracts) == [ContractMonth(2016, 3, "NQ"), ContractMonth(2026, 3, "NQ")]
    assert {c.key for c in contracts} == {"NQH2016", "NQH2026"} and {c.code for c in contracts} == {"NQH6"}
    assert contracts[ContractMonth(2016, 3, "NQ")]["close"].mean() < 5_000


def test_roll_follows_the_volume_crossover_and_falls_back_to_the_calendar() -> None:
    frame = _batch().rename(columns={"ts_event": "timestamp"})
    contracts = split_contracts(frame, NQ)
    schedule = roll_schedule(NQ, contracts)
    march, june = ContractMonth(2019, 3, "NQ"), ContractMonth(2019, 6, "NQ")
    # Volume crossed on Monday the 11th, so the roll is the next session, Tuesday the 12th.
    assert schedule[march] == (date(2019, 3, 12), "volume") and schedule[june] == (date(2019, 6, 18), "volume")
    flat = {contract: bars.assign(volume=10.0) for contract, bars in contracts.items()}
    fallback = roll_schedule(NQ, flat)
    assert fallback[march] == (expiry(NQ, march) - pd.Timedelta(days=8), "calendar")


def test_import_builds_cache_continuous_series_and_proxy_splice(tmp_path: Path) -> None:
    source, cache = tmp_path / "vendor", tmp_path / "cache"
    source.mkdir()
    batch = _batch()
    half = len(batch) // 2
    _write_raw(source / "part-1.csv", batch.iloc[:half])            # a batch split across files
    _write_raw(source / "part-2.csv", batch.iloc[half:])
    report = import_databento(source, cache, ("NQ", "MNQ"))
    nq, mnq = report["instruments"]["NQ"], report["instruments"]["MNQ"]
    assert report["files"] == 2 and nq["contracts"] == 3 and nq["rolls_by_volume"] == 2
    assert nq["first_bar"].startswith("2018-12-17") and nq["last_bar"].startswith("2019-08-30")
    # MNQ is extended backwards with NQ: it now starts where NQ starts.
    assert mnq["first_bar"] == nq["first_bar"] and mnq["proxy_bars"] > 0 and mnq["contracts"] == 1
    for contract in ("NQH2019", "NQM2019", "NQU2019"):
        assert cache_path(cache, "NQ", contract, "1m").exists()
    continuous = read_bars(cache_path(cache, "NQ", "continuous", "1m"))
    assert continuous["timestamp"].is_unique and continuous["timestamp"].is_monotonic_increasing
    assert list(dict.fromkeys(continuous["contract"])) == ["NQH2019", "NQM2019", "NQU2019"]
    assert (continuous.loc[continuous["contract"] == "NQU2019", "adjustment"] == 0.0).all()
    sessions = session_dates(continuous["timestamp"])
    assert (continuous.loc[sessions < pd.Timestamp("2019-03-12"), "contract"] == "NQH2019").all()
    assert (continuous.loc[sessions >= pd.Timestamp("2019-03-12"), "contract"] != "NQH2019").all()
    # No spread and no other root leaked in: every bar belongs to an NQ outright.
    assert continuous["contract"].str.startswith("NQ").all() and continuous["raw_close"].min() > 1_000
    spliced = read_bars(cache_path(cache, "MNQ", "continuous", "1m"))
    native = spliced[spliced["proxy_source"] == ""]
    assert native["contract"].eq("MNQU2019").all() and (spliced["proxy_source"] == "NQ").sum() == mnq["proxy_bars"]
    assert spliced["timestamp"].is_unique and spliced["timestamp"].is_monotonic_increasing
    five = read_bars(cache_path(cache, "NQ", "continuous", "5m"))
    assert len(five) * 5 == len(continuous) and (five["bars"] == 5).all()
    assert cache_path(cache, "NQ", "continuous", "15m").exists() and cache_path(cache, "NQ", "continuous", "60m").exists()


def test_import_fails_clearly_when_nothing_matches(tmp_path: Path) -> None:
    with pytest.raises(ImportFormatError, match="No .csv"):
        import_databento(tmp_path, tmp_path / "cache", ("NQ",))
    _write_raw(tmp_path / "only-es.csv", _contract_rows("ESH9", 401, "2019-03-01", "2019-03-08", 2_800.0, 5))
    with pytest.raises(ImportFormatError, match="No outright NQ"):
        import_databento(tmp_path, tmp_path / "cache", ("NQ",))


def test_cli_import_locks_the_last_six_months_before_any_backtest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                  capsys: pytest.CaptureFixture[str]) -> None:
    source, locks, database = tmp_path / "vendor", tmp_path / "locks.json", tmp_path / "f.sqlite3"
    source.mkdir()
    _write_raw(source / "batch.csv", _batch())
    write_locks(locks, "BTCUSDT")                                    # an existing, unrelated lock must survive
    arguments = ["adaptive-lab", "factory", "futures-import", "--source-dir", str(source), "--cache",
                 str(tmp_path / "cache"), "--symbols", "NQ", "MNQ", "--locks", str(locks), "--database", str(database),
                 "--output", str(tmp_path / "import.json")]
    monkeypatch.setattr(sys, "argv", arguments)
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["holdout"]["locks_created"] == ["NQ", "MNQ"]
    registry = load_registry(locks)
    assert {lock.market for lock in registry.locks} == {"BTCUSDT", "NQ", "MNQ"}
    start = registry.get("MNQ").start
    assert start == registry.get("NQ").start == pd.Timestamp("2019-02-28T15:59:00Z")   # six months before the last bar
    assert registry.get("MNQ").pristine_from == start                # never touched: the whole lock is pristine
    assert report["instruments"]["NQ"]["research_years"] == pytest.approx(0.2, abs=0.02)
    assert "sharpe_2.0" in report["instruments"]["NQ"]["independent_trial_budget"]
    with FactoryStore(database) as store:                            # pinned, and no trial was counted
        assert store.connection.execute("SELECT COUNT(*) FROM holdout_locks").fetchone()[0] == 3
        assert store.connection.execute("SELECT COUNT(*) FROM trial_events").fetchone()[0] == 0
    # A second import keeps the original locks: they are immutable.
    monkeypatch.setattr(sys, "argv", arguments)
    cli.main()
    again = json.loads(capsys.readouterr().out)
    assert again["holdout"]["locks_created"] == [] and again["holdout"]["locks_already_present"] == ["MNQ", "NQ"]
    assert load_registry(locks).get("MNQ").start == start
