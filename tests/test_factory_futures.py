from __future__ import annotations

from datetime import date, time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.factory import sessions
from adaptive_trading_lab.factory.bars import cache_path, read_bars, resample_bars, write_bars
from adaptive_trading_lab.factory.costs import backtest_config, load_costs, stress_config
from adaptive_trading_lab.factory.futures import (ES, MES, MNQ, NQ, ZN, ContractMonth, build_continuous,
                                                  calendar_roll_date, contracts_between, expiry,
                                                  scale_proxy, session_dates, volume_roll_date)
from adaptive_trading_lab.factory.ib_history import (ContractRequest, IBHistoricalSource, PacingLimiter,
                                                     probe_depth)
from adaptive_trading_lab.factory.sessions import (DEFAULT_CALENDAR_FILE, calendar_text, easter_sunday,
                                                   holiday_rows, load_calendar)

ROOT = Path(__file__).resolve().parents[1]
CALENDAR = load_calendar(ROOT / DEFAULT_CALENDAR_FILE)


# ------------------------------------------------------------------ sessions and holidays
def test_calendar_file_matches_its_generator_and_covers_the_current_year() -> None:
    text = (ROOT / DEFAULT_CALENDAR_FILE).read_text(encoding="utf-8")
    assert text == calendar_text(2015, 2028), "regenerate with sessions.write_calendar()"
    assert "cmegroup.com" in text and "nyse.com" in text      # source URLs stay in the header
    assert date.today().year in CALENDAR.years, "extend the calendar file for the current year"
    assert date.today().year + 1 in CALENDAR.years, "extend the calendar file before next year starts"


def test_holidays_match_the_published_nyse_calendar_for_2026_and_2027() -> None:
    rows_2026 = {(day, status) for day, status, _, _ in holiday_rows(2026)}
    assert {(date(2026, 1, 1), "closed"), (date(2026, 1, 19), "closed"), (date(2026, 2, 16), "closed"),
            (date(2026, 4, 3), "closed"), (date(2026, 5, 25), "closed"), (date(2026, 6, 19), "closed"),
            (date(2026, 7, 3), "closed"), (date(2026, 9, 7), "closed"), (date(2026, 11, 26), "closed"),
            (date(2026, 12, 25), "closed"), (date(2026, 11, 27), "early_close"),
            (date(2026, 12, 24), "early_close")} == rows_2026
    early_2027 = [day for day, status, _, _ in holiday_rows(2027) if status == "early_close"]
    assert early_2027 == [date(2027, 11, 26)]                 # Christmas Eve 2027 is the observed holiday
    assert (date(2027, 12, 24), "closed", "", "Christmas Day") in holiday_rows(2027)


def test_holiday_rules() -> None:
    assert easter_sunday(2026) == date(2026, 4, 5) and easter_sunday(2019) == date(2019, 4, 21)
    assert date(2022, 1, 1) not in {day for day, *_ in holiday_rows(2022)}   # Saturday New Year: not observed
    assert (date(2023, 1, 2), "closed", "", "New Year's Day") in holiday_rows(2023)
    assert "Juneteenth" not in {name for *_, name in holiday_rows(2021)}
    assert (date(2025, 7, 3), "early_close", "13:00", "Day before Independence Day") in holiday_rows(2025)
    assert (date(2025, 1, 9), "closed") in {(day, status) for day, status, *_ in holiday_rows(2025)}
    assert CALENDAR.rth_close_time(date(2026, 11, 27)) == time(13, 0)
    assert CALENDAR.rth_close_time(date(2026, 11, 25)) == time(16, 0)
    assert not CALENDAR.is_trading_day(date(2026, 11, 26)) and not CALENDAR.is_trading_day(date(2026, 11, 28))


def _stamps(*values: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(values), utc=True))


def test_session_date_rolls_at_18_00_new_york_time_across_daylight_saving() -> None:
    # Winter (EST = UTC-5): 18:00 ET is 23:00 UTC. Summer (EDT = UTC-4): 22:00 UTC.
    frame = CALENDAR.annotate(_stamps("2026-01-12T22:59:00Z", "2026-01-12T23:00:00Z",
                                      "2026-07-13T21:59:00Z", "2026-07-13T22:00:00Z"))
    assert frame["session_date"].dt.date.tolist() == [date(2026, 1, 12), date(2026, 1, 13),
                                                      date(2026, 7, 13), date(2026, 7, 14)]
    assert session_dates(_stamps("2026-01-12T23:00:00Z")).dt.date.tolist() == [date(2026, 1, 13)]


def test_rth_window_normal_early_close_and_holiday() -> None:
    frame = CALENDAR.annotate(_stamps(
        "2026-11-25T14:29:00Z", "2026-11-25T14:30:00Z", "2026-11-25T20:59:00Z", "2026-11-25T21:00:00Z",   # normal day
        "2026-11-27T17:59:00Z", "2026-11-27T18:00:00Z",                                                   # early close 13:00 ET
        "2026-11-26T15:00:00Z",                                                                           # Thanksgiving
        "2026-11-28T15:00:00Z"))                                                                          # Saturday
    assert frame["in_rth"].tolist() == [False, True, True, False, True, False, False, False]
    assert frame["rth_minute"].tolist()[:3] == [-1, 0, 389]
    assert frame["minutes_to_rth_close"].tolist()[1:3] == [390, 1]
    assert frame["minutes_to_rth_close"].iloc[4] == 1          # last minute before the 13:00 early close
    summer = CALENDAR.annotate(_stamps("2026-07-14T13:30:00Z", "2026-07-14T13:29:00Z"))
    assert summer["in_rth"].tolist() == [True, False]          # 09:30 EDT is 13:30 UTC


def test_calendar_refuses_years_it_does_not_cover() -> None:
    with pytest.raises(ValueError, match="no entries"):
        CALENDAR.annotate(_stamps("2031-03-03T15:00:00Z"))
    with pytest.raises(ValueError):
        sessions.SessionCalendar(frozenset(), years=(2026,)).annotate(_stamps("2027-03-03T15:00:00Z"))


# ------------------------------------------------------------------ contracts and rolls
def test_contract_months_expiry_and_codes() -> None:
    december = ContractMonth(2026, 12, "MNQ")
    assert expiry(MNQ, december) == date(2026, 12, 18) and december.code == "MNQZ6" and december.ib_month == "202612"
    assert calendar_roll_date(MNQ, december) == date(2026, 12, 10)          # the Thursday before expiry week
    assert calendar_roll_date(MNQ, december).weekday() == 3
    codes = [c.code for c in contracts_between(MNQ, date(2026, 1, 1), date(2026, 12, 31))]
    assert codes == ["MNQH6", "MNQM6", "MNQU6", "MNQZ6", "MNQH7"]
    assert contracts_between(MNQ, date(2018, 1, 1), date(2019, 12, 31))[0].code == "MNQM9"   # MNQ began in 2019
    assert contracts_between(NQ, date(2018, 1, 1), date(2018, 6, 30))[0].code == "NQH8"
    # Seven business days before Dec 31; the rule ignores holidays (Christmas would make it Dec 21).
    assert expiry(ZN, ContractMonth(2026, 12, "ZN")) == date(2026, 12, 22)
    assert (MNQ.tick_value, MES.tick_value, NQ.tick_value, ES.tick_value) == (0.5, 1.25, 5.0, 12.5)


def _contract_frame(start: str, bars: int, base: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = base + np.cumsum(rng.normal(0, 2.0, size=bars))
    stamp = pd.date_range(start, periods=bars, freq="h", tz="UTC")
    return pd.DataFrame({"timestamp": stamp, "open": close - 0.5, "high": close + 1.0, "low": close - 1.5,
                         "close": close, "volume": rng.integers(100, 1_000, size=bars).astype(float)})


def _two_contracts() -> tuple[dict, dict]:
    front = _contract_frame("2026-08-31T00:00:00Z", 24 * 14, 20_000.0, 1)
    following = front.copy()
    following[["open", "high", "low", "close"]] += 150.0        # the next quarter trades 150 points higher
    september, december = ContractMonth(2026, 9, "MNQ"), ContractMonth(2026, 12, "MNQ")
    return {september: front, december: following}, {september: date(2026, 9, 8)}


def test_continuous_series_is_back_adjusted_and_rolls_at_the_session_boundary() -> None:
    frames, rolls = _two_contracts()
    series = build_continuous(frames, rolls)
    boundary = pd.Timestamp("2026-09-07T22:00:00Z")             # 18:00 EDT on Sept 7 opens the Sept 8 session
    assert set(series.loc[series["timestamp"] < boundary, "contract"]) == {"MNQU2026"}
    assert set(series.loc[series["timestamp"] >= boundary, "contract"]) == {"MNQZ2026"}
    assert series["timestamp"].is_unique and series["timestamp"].is_monotonic_increasing
    assert len(series) == len(frames[ContractMonth(2026, 9, "MNQ")])
    old, new = series[series["contract"] == "MNQU2026"], series[series["contract"] == "MNQZ2026"]
    assert (old["adjustment"] == 150.0).all() and (new["adjustment"] == 0.0).all()
    assert (new["close"] == new["raw_close"]).all() and np.allclose(old["close"], old["raw_close"] + 150.0)
    # No artificial jump at the roll, and every point move inside a contract is untouched.
    front = frames[ContractMonth(2026, 9, "MNQ")].set_index("timestamp")["close"]
    np.testing.assert_allclose(series["close"].diff().dropna().to_numpy(), front.diff().dropna().to_numpy())


def test_continuous_series_rejects_bad_roll_schedules() -> None:
    frames, rolls = _two_contracts()
    with pytest.raises(ValueError, match="roll date is required"):
        build_continuous(frames, {})
    with pytest.raises(ValueError, match="no common bar"):
        build_continuous(frames, {ContractMonth(2026, 9, "MNQ"): date(2026, 8, 1)})
    march = ContractMonth(2027, 3, "MNQ")
    with pytest.raises(ValueError, match="strictly increasing"):
        build_continuous({**frames, march: frames[ContractMonth(2026, 12, "MNQ")]},
                         {**rolls, ContractMonth(2026, 12, "MNQ"): date(2026, 9, 8)})
    with pytest.raises(ValueError):
        build_continuous({}, {})


def test_volume_roll_uses_only_completed_sessions() -> None:
    days = pd.date_range("2026-09-01", periods=8, freq="D")
    front = pd.Series([900, 800, 700, 600, 400, 300, 200, 100], index=days, dtype=float)
    following = pd.Series([100, 200, 300, 500, 700, 800, 900, 950], index=days, dtype=float)
    assert volume_roll_date(front, following) == date(2026, 9, 6)   # crossed on the 5th, rolled on the 6th
    assert volume_roll_date(front, following * 0.01) is None
    changed = following.copy()
    changed.iloc[6:] = 0.0                                          # later sessions cannot move the decision
    assert volume_roll_date(front, changed) == date(2026, 9, 6)


def test_full_size_contract_is_a_price_proxy_for_its_micro() -> None:
    frame = _contract_frame("2026-08-31T00:00:00Z", 48, 20_000.0, 2)
    proxy = scale_proxy(frame, NQ, MNQ)
    np.testing.assert_array_equal(proxy["close"], frame["close"])   # same index, same tick: prices unchanged
    assert (proxy["proxy_source"] == "NQ").all()                    # every proxy bar is flagged
    with pytest.raises(ValueError):
        scale_proxy(frame, NQ, MES)
    with pytest.raises(ValueError):
        scale_proxy(frame, MNQ, NQ)


# ------------------------------------------------------------------ cache and resampling
def test_parquet_cache_round_trip_merge_and_tamper_detection(tmp_path: Path) -> None:
    path = cache_path(tmp_path, "MNQ", "MNQZ6", "1m")
    frame = _contract_frame("2026-09-01T00:00:00Z", 100, 20_000.0, 3)
    first = write_bars(path, frame.iloc[:60])
    assert first["rows"] == 60
    second = write_bars(path, frame.iloc[50:])                      # overlapping update
    assert second["rows"] == 100 and second["sha256"] != first["sha256"]
    loaded = read_bars(path)
    pd.testing.assert_frame_equal(loaded, frame, check_dtype=False, check_freq=False)
    loaded.loc[5, "close"] += 1.0
    loaded.to_parquet(path, index=False)                             # edit the file behind the manifest's back
    with pytest.raises(ValueError, match="manifest"):
        read_bars(path)
    with pytest.raises(ValueError, match="Missing"):
        write_bars(path, frame.drop(columns="volume"))


def _minute_bars(start: str, minutes: int) -> pd.DataFrame:
    stamp = pd.date_range(start, periods=minutes, freq="min", tz="UTC")
    close = 20_000.0 + np.arange(minutes, dtype=float)
    return pd.DataFrame({"timestamp": stamp, "open": close - 0.25, "high": close + 1.0, "low": close - 1.0,
                         "close": close, "volume": np.ones(minutes)})


def test_resampling_aggregates_ohlcv_and_never_looks_past_the_bucket() -> None:
    minutes = _minute_bars("2026-09-01T14:00:00Z", 30)
    five = resample_bars(minutes, "5min")
    assert len(five) == 6 and (five["bars"] == 5).all() and (five["volume"] == 5.0).all()
    first = five.iloc[0]
    assert first["timestamp"] == pd.Timestamp("2026-09-01T14:00:00Z")
    assert (first["open"], first["high"], first["low"], first["close"]) == (19_999.75, 20_005.0, 19_999.0, 20_004.0)
    changed = minutes.copy()
    changed.loc[15:, ["open", "high", "low", "close"]] *= 2.0        # rewrite everything from minute 15
    pd.testing.assert_frame_equal(resample_bars(changed, "5min").iloc[:3], five.iloc[:3])
    assert len(resample_bars(minutes, "15min")) == 2
    with pytest.raises(ValueError, match="finer"):
        resample_bars(five, "1min")


def test_resampled_bars_never_span_the_session_boundary_and_keep_contract_columns() -> None:
    # 21:30-22:30 UTC in summer crosses 18:00 ET (22:00 UTC): a 60-minute bucket must split there.
    minutes = _minute_bars("2026-07-13T21:30:00Z", 60)
    minutes["contract"], minutes["adjustment"], minutes["raw_close"] = "MNQU6", 0.0, minutes["close"]
    hourly = resample_bars(minutes, "60min")
    assert hourly["timestamp"].tolist() == [pd.Timestamp("2026-07-13T21:00:00Z"), pd.Timestamp("2026-07-13T22:00:00Z")]
    assert hourly["bars"].tolist() == [30, 30] and hourly["contract"].tolist() == ["MNQU6", "MNQU6"]


# ------------------------------------------------------------------ costs
def test_cost_file_is_marked_as_placeholder_and_feeds_the_engine_config() -> None:
    text = (ROOT / "config/futures_costs.yaml").read_text(encoding="utf-8")
    assert "PLACEHOLDER" in text and "interactivebrokers.com" in text
    costs = load_costs(ROOT / "config/futures_costs.yaml")
    assert set(costs) == {"MNQ", "MES", "NQ", "ES", "MYM"} and not costs["MNQ"].verified
    mnq = costs["MNQ"]
    assert mnq.round_trip_dollars(MNQ) == pytest.approx(2 * (0.62 + 0.5))
    assert mnq.round_trip_points(MNQ) == pytest.approx(1.12)
    config = backtest_config(MNQ, mnq, starting_equity=50_000.0)
    assert isinstance(config, BacktestConfig) and config.point_value == 2.0 and config.tick_size == 0.25
    stressed = stress_config(config)
    assert stressed.commission_per_side == pytest.approx(1.24) and stressed.slippage_ticks == 2.0
    with pytest.raises(ValueError):
        backtest_config(MES, mnq, starting_equity=50_000.0)


def test_invalid_cost_files_are_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "costs.yaml"
    bad.write_text("version: 1\ninstruments:\n  XYZ: {commission_per_side: 1, slippage_ticks: 1}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_costs(bad)
    bad.write_text("version: 2\ninstruments: {}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_costs(bad)


# ------------------------------------------------------------------ IB depth probe (fake source)
class FakeSource:
    """Serves FUT contracts that expired within two years, like the documented IB limit."""

    def __init__(self, today: date, continuous_years: float = 8.0) -> None:
        self.today, self.continuous_years = today, continuous_years
        self.requests: list[tuple[str, str, str]] = []

    def head_timestamp(self, request: ContractRequest) -> pd.Timestamp | None:
        self.requests.append(("head", request.sec_type, request.contract_month))
        if request.sec_type in ("CONTFUT", "IND"):
            return pd.Timestamp(self.today, tz="UTC") - pd.Timedelta(days=365.25 * self.continuous_years)
        year, month = int(request.contract_month[:4]), int(request.contract_month[4:])
        expires = expiry(MNQ, ContractMonth(year, month, request.symbol))
        if (self.today - expires).days > 730:
            return None
        return pd.Timestamp(expires, tz="UTC") - pd.Timedelta(days=270)

    def bars(self, request: ContractRequest, *, end, duration: str, bar_size: str) -> pd.DataFrame:
        self.requests.append(("bars", request.sec_type, bar_size))
        rows = 10 if request.sec_type == "FUT" else 2_000
        start = pd.Timestamp(self.today, tz="UTC") - pd.Timedelta(days=rows)
        return pd.DataFrame({"timestamp": pd.date_range(start, periods=rows, freq="D")})


def test_depth_probe_reports_the_two_year_limit_and_fails_the_history_requirement() -> None:
    source = FakeSource(date(2026, 11, 12))
    report = probe_depth(source, date(2026, 11, 12), symbols=("MNQ", "NQ"))
    mnq = report["instruments"]["MNQ"]
    # Z4 (expired Dec 2024) through H7: nine quarterly contracts inside the two-year window.
    assert mnq["oldest_contract"] == "MNQZ4 (202412)" and mnq["contracts_available"] == 9
    assert mnq["bar_sizes_on_oldest_contract"] == {"1 min": 10, "5 mins": 10, "15 mins": 10, "1 day": 10}
    assert 2.0 < mnq["usable_years"] < 2.4 and mnq["research_years_after_holdout"] < 2.5
    assert report["instruments"]["NQ"]["usable_years"] == mnq["usable_years"]   # NQ is under the same limit
    assert report["enough_history"] is False and report["best_research_years_after_holdout"] < 2.5
    assert report["instruments"]["VIX"]["daily_rows"] == 2_000
    assert mnq["continuous_daily_rows"] == 2_000
    # Cheap by construction: a handful of requests, never a bulk download.
    assert len(source.requests) < 60
    assert not any(kind == "bars" and size != "1 day" and sec == "CONTFUT" for kind, sec, size in source.requests)


def test_pacing_limiter_waits_instead_of_exceeding_the_request_window() -> None:
    now, slept = [0.0], []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds
    limiter = PacingLimiter(max_requests=3, window_seconds=600.0, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        limiter.wait()
        now[0] += 10.0
    assert slept == []
    limiter.wait()                                                  # the 4th must wait until the 1st is 10 minutes old
    assert slept == [pytest.approx(570.0)] and len(limiter.sent) == 3


def test_live_source_refuses_live_trading_ports() -> None:
    for port in (4001, 7496):
        with pytest.raises(ValueError, match="live-trading port"):
            IBHistoricalSource(port=port)


def test_ib_module_never_references_an_order_call() -> None:
    source = (ROOT / "src/adaptive_trading_lab/factory/ib_history.py").read_text(encoding="utf-8")
    for forbidden in ("placeOrder", "cancelOrder", "reqGlobalCancel", "exerciseOptions", "reqAccountUpdates"):
        assert forbidden + "(" not in source
