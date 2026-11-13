from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.backtest import BacktestConfig
from adaptive_trading_lab.factory.engine2 import ExitSpec
from adaptive_trading_lab.factory.intraday import (DEFAULT_EVENT_FILES, FAMILIES, FILTERS, IntradaySpec,
                                                   compile_intraday, event_blackout, intraday_catalog,
                                                   load_events, reward_points, session_vwap, spec_identity,
                                                   too_small_for_costs)
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from intraday_helpers import ROOT, session_bars, session_frame

MNQ = BacktestConfig(starting_equity=50_000.0, fee_bps=0.0, slippage_bps=0.0, point_value=2.0, contracts=1,
                     commission_per_side=0.62, tick_size=0.25, slippage_ticks=1.0)
DEFAULTS = {"opening_range_breakout": {"or_minutes": 30}, "session_vwap": {"band_atr": 1.0, "reversion": 1.0},
            "overnight_gap": {"min_gap_atr": 0.1, "fade": 1.0},
            "time_of_day": {"entry_minute": 60, "min_move_atr": 0.05, "continuation": 1.0},
            "prior_day_break": {"continuation": 1.0}, "narrow_day_breakout": {"kind": 2.0}}


@pytest.fixture()
def store(tmp_path: Path):
    with FactoryStore(tmp_path / "f.sqlite3") as value:
        yield value


def _spec(family: str, filters=(), exits: ExitSpec | None = None, **params) -> IntradaySpec:
    merged = {**DEFAULTS[family], **params}
    return IntradaySpec(f"t_{family}", family, tuple(sorted(merged.items())), exits or ExitSpec(), tuple(filters))


def test_prepare_builds_session_columns_and_daily_rth_table(store: FactoryStore) -> None:
    sf = session_frame(store, days=12)
    assert sf.bar_minutes == 5 and sf.dataset_id == "SYNTHMNQ:5m"
    first = sf.frame[sf.frame["session_date"] == sf.frame["session_date"].iloc[0]]
    assert first["in_rth"].sum() == 78 and (~first["in_rth"]).sum() == 18      # 6.5h RTH + 90 pre-market minutes
    rth = first[first["in_rth"]]
    row = sf.daily.iloc[0]
    assert (row["open"], row["close"]) == (rth["open"].iloc[0], rth["close"].iloc[-1])
    assert row["high"] == rth["high"].max() and row["range"] == rth["high"].max() - rth["low"].min()
    assert np.isnan(sf.per_bar("high", shift=1)[0]) and sf.per_bar("high", shift=1)[-1] == sf.daily["high"].iloc[-2]


def test_opening_range_breakout_fires_once_after_the_range_is_complete(store: FactoryStore) -> None:
    sf = session_frame(store, days=20, drift_after_or=3.0)
    inputs = compile_intraday(sf, _spec("opening_range_breakout"))
    fired = inputs.long_signal | inputs.short_signal
    f = sf.frame
    assert fired.sum() >= 15 and (f.loc[fired, "rth_minute"] >= 30).all() and f.loc[fired, "in_rth"].all()
    assert (pd.Series(inputs.long_signal).groupby(f["session_date"]).sum() <= 1).all()
    day = f[f["session_date"] == f["session_date"].iloc[0]]
    window = day[day["in_rth"] & (day["rth_minute"] < 30)]
    later = day[day["in_rth"] & (day["rth_minute"] >= 30)]
    expected = later.index[later["close"] > window["high"].max()]
    got = np.flatnonzero(inputs.long_signal[: len(day)])
    assert got.tolist() == ([expected[0]] if len(expected) else [])


def test_session_vwap_matches_its_definition_and_resets_each_session(store: FactoryStore) -> None:
    sf = session_frame(store, days=5)
    vwap, f = session_vwap(sf), sf.frame
    day = f[(f["session_date"] == f["session_date"].iloc[-1]) & f["in_rth"]]
    typical = (day["high"] + day["low"] + day["close"]) / 3
    np.testing.assert_allclose(vwap[day.index], (typical * day["volume"]).cumsum() / day["volume"].cumsum())
    assert np.isnan(vwap[~f["in_rth"].to_numpy()]).all()
    reversion = compile_intraday(sf, _spec("session_vwap"))
    continuation = compile_intraday(sf, _spec("session_vwap", reversion=-1.0))
    np.testing.assert_array_equal(reversion.long_signal, continuation.short_signal)


def test_gap_signals_on_the_first_rth_bar_only_and_fade_reverses_continuation(store: FactoryStore) -> None:
    sf = session_frame(store, days=40)
    fade = compile_intraday(sf, _spec("overnight_gap"))
    follow = compile_intraday(sf, _spec("overnight_gap", fade=-1.0))
    fired = fade.long_signal | fade.short_signal
    assert fired.sum() > 5 and (sf.frame.loc[fired, "rth_minute"] == 0).all()
    np.testing.assert_array_equal(fade.long_signal, follow.short_signal)
    gap = sf.per_bar("open") - sf.per_bar("close", shift=1)
    assert (gap[fade.short_signal] > 0).all() and (gap[fade.long_signal] < 0).all()   # fade: short a gap up


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_family_is_causal_and_produces_signals(family: str, store: FactoryStore, tmp_path: Path) -> None:
    bars = session_bars(days=45, seed=3)
    cutoff = int(len(bars) * 0.7)
    changed = bars.copy()
    factor = np.random.default_rng(9).uniform(0.97, 1.03, size=len(bars) - cutoff - 1)
    for column in ("open", "high", "low", "close"):
        changed.loc[cutoff + 1:, column] = changed.loc[cutoff + 1:, column].to_numpy() * factor
    changed["high"] = changed[["open", "high", "low", "close"]].max(axis=1)
    changed["low"] = changed[["open", "low", "close"]].min(axis=1)
    first = compile_intraday(session_frame(store, bars), _spec(family))
    with FactoryStore(tmp_path / "other.sqlite3") as other:
        second = compile_intraday(session_frame(other, changed), _spec(family))
    for name in ("long_signal", "short_signal", "allowed", "force_flat"):
        np.testing.assert_array_equal(getattr(first, name)[: cutoff + 1], getattr(second, name)[: cutoff + 1], name)
    np.testing.assert_allclose(first.atr[: cutoff + 1], second.atr[: cutoff + 1], equal_nan=True)
    np.testing.assert_allclose(first.trail_long[: cutoff + 1], second.trail_long[: cutoff + 1], equal_nan=True)
    assert (first.long_signal | first.short_signal).sum() > 0


def test_session_rules_block_late_entries_and_flatten_on_the_last_rth_bar(store: FactoryStore) -> None:
    sf = session_frame(store, days=10)
    inputs = compile_intraday(sf, _spec("opening_range_breakout"))
    f = sf.frame
    assert not inputs.allowed[~f["in_rth"].to_numpy()].any()
    assert not inputs.allowed[(f["minutes_to_rth_close"] <= 15).to_numpy() & f["in_rth"].to_numpy()].any()
    last = f[f["in_rth"]].groupby("session_date").tail(1).index
    assert np.flatnonzero(inputs.force_flat).tolist() == last.tolist()
    globex = compile_intraday(sf, IntradaySpec("g", "session_vwap", (("band_atr", 1.0),), rth_only=False))
    assert globex.allowed.all() and globex.force_flat.sum() == f["session_date"].nunique()


def test_strategies_run_through_the_counter_and_are_flat_by_the_close(store: FactoryStore) -> None:
    sf = session_frame(store, days=60, drift_after_or=2.5)
    counter = TrialCounter(store)
    session = counter.session(sf.dataset_id, "intraday_test")
    exits = ExitSpec(stop_atr=3.0, breakeven_r=1.0)
    result = session.run_v2(compile_intraday(sf, _spec("opening_range_breakout", exits=exits)), exits, MNQ, "orb")
    assert counter.count(sf.dataset_id) == 1 and len(result.returns) > 30
    dates = sf.frame["session_date"].to_numpy()
    assert (dates[result.entry_index] == dates[result.exit_index]).all()        # never held overnight
    assert result.returns.sum() > 0                                             # the planted edge is found
    flat = session.run_v2(compile_intraday(session_frame(store, days=60), _spec("opening_range_breakout", exits=exits)),
                          exits, MNQ, "orb-noise")
    assert flat.returns.sum() < result.returns.sum()


def test_filters_restrict_signals_and_compose(store: FactoryStore) -> None:
    sf = session_frame(store, days=60)
    base = compile_intraday(sf, _spec("session_vwap"))
    f = sf.frame
    monday = compile_intraday(sf, _spec("session_vwap", filters=[("day_of_week", (("mask", 1.0),))]))
    assert monday.long_signal.sum() > 0 and (f.loc[monday.long_signal, "session_date"].dt.weekday == 0).all()
    window = compile_intraday(sf, _spec("session_vwap", filters=[("time_window", (("end_minute", 120.0),
                                                                                  ("start_minute", 30.0)))]))
    assert f.loc[window.long_signal | window.short_signal, "rth_minute"].between(30, 119).all()
    trend = compile_intraday(sf, _spec("session_vwap", filters=[("htf_trend", (("bars", 50.0),))]))
    ema = f["close"].ewm(span=50, adjust=False, min_periods=50).mean()
    assert (f.loc[trend.long_signal, "close"] > ema[trend.long_signal]).all()
    both = compile_intraday(sf, _spec("session_vwap", filters=[("day_of_week", (("mask", 1.0),)),
                                                               ("htf_trend", (("bars", 50.0),))]))
    np.testing.assert_array_equal(both.long_signal, monday.long_signal & trend.long_signal)
    for filtered in (monday, window, trend):
        assert filtered.long_signal.sum() < base.long_signal.sum()
    for name in ("atr_percentile", "relative_volume"):
        params = (("high", 0.5),) if name == "atr_percentile" else (("min_ratio", 1.2),)
        narrowed = compile_intraday(sf, _spec("session_vwap", filters=[(name, params)]))
        assert 0 < narrowed.long_signal.sum() < base.long_signal.sum(), name
    with pytest.raises(ValueError, match="Unknown filter"):
        _spec("session_vwap", filters=[("nope", ())])
    with pytest.raises(ValueError, match="Unknown intraday family"):
        IntradaySpec("x", "nope", ())
    assert {"es_context", "vix_context", "zn_context"} <= set(FILTERS)


def test_event_calendar_file_and_blackout(store: FactoryStore, tmp_path: Path) -> None:
    events = load_events(tuple(ROOT / path for path in DEFAULT_EVENT_FILES))
    assert date.today().year in set(events.year), "add this year's events to the calendar files"
    assert pd.Timestamp("2026-01-28T19:00:00Z") in events           # FOMC 14:00 ET in winter is 19:00 UTC
    sf = session_frame(store, days=25)                               # January 2026: NFP 9th, CPI 13th, FOMC 28th
    blocked = event_blackout(sf, events, before=5, after=30)
    stamps = sf.frame.loc[blocked, "timestamp"]
    fomc = stamps[stamps.dt.date == date(2026, 1, 28)]
    assert len(fomc) == 7 and fomc.min() == pd.Timestamp("2026-01-28T18:55:00Z")
    assert fomc.max() == pd.Timestamp("2026-01-28T19:25:00Z")
    # 08:30 ET releases block 08:25-08:55 ET (13:25-13:55 UTC in winter): 7 five-minute bars each.
    assert sorted({str(day) for day in stamps.dt.date}) == ["2026-01-09", "2026-01-13", "2026-01-28"]
    assert (stamps.dt.date == date(2026, 1, 9)).sum() == 7
    assert stamps[stamps.dt.date == date(2026, 1, 13)].min() == pd.Timestamp("2026-01-13T13:25:00Z")
    spec = _spec("session_vwap", filters=[("event_blackout", (("after", 30.0), ("before", 5.0)))])
    context = {"__events__": pd.Series(0.0, index=events)}
    filtered = compile_intraday(sf, spec, context)
    assert not (filtered.long_signal | filtered.short_signal)[blocked].any()
    with pytest.raises(ValueError, match="needs context"):
        compile_intraday(sf, spec)
    with FactoryStore(tmp_path / "old.sqlite3") as other:           # a different lock needs its own store
        old = session_frame(other, days=5, start="2015-03-02")
        with pytest.raises(ValueError, match="no entries for \\[2015\\]"):
            event_blackout(old, events, 5, 30)


def test_cross_market_context_uses_only_values_already_known(store: FactoryStore) -> None:
    sf = session_frame(store, days=30)
    f = sf.frame
    days = pd.DatetimeIndex(sorted(f["session_date"].unique()))
    # A daily VIX close becomes known at 16:15 New York time on its own day.
    known_at = (days + pd.Timedelta(hours=16, minutes=15)).tz_localize("America/New_York").tz_convert("UTC")
    vix = pd.Series(np.where(np.arange(len(days)) % 2 == 0, 15.0, 30.0), index=known_at)
    spec = _spec("session_vwap", filters=[("vix_context", (("high", 20.0),))])
    filtered = compile_intraday(sf, spec, {"VIX": vix})
    fired = filtered.long_signal | filtered.short_signal
    position = days.get_indexer(f.loc[fired, "session_date"])
    # A bar during day d only knows the close of day d-1, so it trades when d-1 had the low VIX.
    assert fired.sum() > 0 and ((position - 1) % 2 == 0).all() and (position > 0).all()
    with_trend = _spec("session_vwap", filters=[("es_context", (("span", 5.0), ("trend", 1.0)))])
    es = pd.Series(np.linspace(100, 200, len(days)), index=known_at)            # steadily rising
    rising = compile_intraday(sf, with_trend, {"ES": es})
    # Only the very first known value has no trend yet (an EMA starts at its first observation).
    shorts = f.loc[rising.short_signal, "session_date"]
    assert rising.long_signal.sum() > 50 and (shorts == days[1]).all()
    with pytest.raises(ValueError, match="context\\['ZN'\\]"):
        compile_intraday(sf, _spec("session_vwap", filters=[("zn_context", ())]), {})


def test_setups_too_small_for_their_costs_are_rejected(store: FactoryStore) -> None:
    sf = session_frame(store, days=30)
    spec = _spec("opening_range_breakout", exits=ExitSpec(stop_atr=2.0, target_atr=4.0))
    points = reward_points(sf, spec)
    assert points == pytest.approx(4.0 * np.nanmedian(compile_intraday(sf, spec).atr))
    assert not too_small_for_costs(sf, spec, round_trip_points=points / 3.01)
    assert too_small_for_costs(sf, spec, round_trip_points=points / 2.99)
    no_target = _spec("opening_range_breakout", exits=ExitSpec(stop_atr=2.0))
    assert reward_points(sf, no_target) == pytest.approx(points / 2.0)           # the stop distance stands in


def test_catalog_covers_every_family_with_unique_strategies() -> None:
    catalog = intraday_catalog()
    assert {spec.family for spec in catalog} == set(FAMILIES) and len(catalog) == 116
    assert len({spec.name for spec in catalog}) == len(catalog)
    identities = {repr(sorted(spec_identity(spec).items())) for spec in catalog}
    assert len(identities) == len(catalog)


def test_a_session_missing_its_closing_bar_is_still_flattened(store: FactoryStore) -> None:
    """Regression: with the 15:55 bar absent no bar was flagged, and a trade was held overnight."""
    from adaptive_trading_lab.factory.engine2 import simulate
    bars = session_bars(days=40, seed=3)
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars = bars[~((local.dt.hour == 15) & (local.dt.minute == 55))].reset_index(drop=True)
    sf = session_frame(store, bars)
    spec = IntradaySpec("v", "session_vwap", (("band_atr", 1.0), ("reversion", 1.0)), ExitSpec(stop_atr=50.0))
    inputs = compile_intraday(sf, spec)
    flagged = sf.frame.loc[inputs.force_flat]
    assert len(flagged) == sf.frame.loc[sf.frame["in_rth"], "session_date"].nunique()
    assert (flagged["timestamp"].dt.tz_convert("America/New_York").dt.strftime("%H:%M") == "15:50").all()
    result = simulate(inputs, spec.exits, BacktestConfig(fee_bps=0.0, slippage_bps=0.0))
    dates = sf.frame["session_date"].to_numpy()
    assert len(result.returns) > 10 and (dates[result.entry_index] == dates[result.exit_index]).all()


@pytest.mark.parametrize("start", ["2026-02-23", "2026-10-19"], ids=["spring_forward", "fall_back"])
def test_session_rules_hold_across_a_us_clock_change(start: str, tmp_path: Path) -> None:
    from adaptive_trading_lab.factory.engine2 import simulate
    with FactoryStore(tmp_path / "dst.sqlite3") as other:
        sf = session_frame(other, session_bars(days=20, seed=4, start=start, drift_after_or=2.0))
        for family in sorted(FAMILIES):
            spec = _spec(family, exits=ExitSpec(stop_atr=3.0))
            inputs = compile_intraday(sf, spec)
            result = simulate(inputs, spec.exits, BacktestConfig(fee_bps=0.0, slippage_bps=0.0))
            stamps = sf.frame["timestamp"].dt.tz_convert("America/New_York")
            minutes = (stamps.dt.hour * 60 + stamps.dt.minute).to_numpy()
            if len(result.returns):
                assert (minutes[result.entry_index] >= 9 * 60 + 35).all(), family
                assert (minutes[result.exit_index] <= 15 * 60 + 55).all(), family
            if family == "opening_range_breakout":
                assert (minutes[result.entry_index] >= 10 * 60 + 5).all() and len(result.returns) > 5
    assert (minutes[np.flatnonzero(inputs.force_flat)] == 15 * 60 + 55).all()
