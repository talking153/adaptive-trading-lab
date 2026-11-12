from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.factory.context_data import (CBOE_VIX_URL, align_to_calendar, load_vix_context,
                                                       read_cboe_vix, store_vix)
from adaptive_trading_lab.factory.intraday import IntradaySpec, compile_intraday
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.trials import TrialCounter
from intraday_helpers import CALENDAR, session_frame


def _cboe_csv(path: Path, days: list[str], closes: list[float] | None = None) -> Path:
    closes = closes or [15.0 + i for i in range(len(days))]
    rows = ["DATE,OPEN,HIGH,LOW,CLOSE"]
    for day, close in zip(days, closes):
        stamp = pd.Timestamp(day)
        rows.append(f"{stamp:%m/%d/%Y},{close:.6f},{close + 1:.6f},{close - 1:.6f},{close:.6f}")
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_cboe_file_is_parsed_and_stamped_when_each_value_became_known(tmp_path: Path) -> None:
    frame = read_cboe_vix(_cboe_csv(tmp_path / "v.csv", ["2026-01-12", "2026-07-13"]))
    assert frame["close"].tolist() == [15.0, 16.0]
    # 16:15 New York: 21:15 UTC in winter, 20:15 UTC in summer.
    assert frame["known_at_utc"].tolist() == [pd.Timestamp("2026-01-12T21:15Z"), pd.Timestamp("2026-07-13T20:15Z")]
    bad = tmp_path / "bad.csv"
    bad.write_text("Date,Close\n01/02/2026,15\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected Cboe VIX columns"):
        read_cboe_vix(bad)


def test_alignment_reports_disagreements_with_the_calendar_in_both_directions(tmp_path: Path) -> None:
    days = [day.date().isoformat() for day in pd.bdate_range("2026-11-23", "2026-12-04")]
    days.remove("2026-12-02")                                     # a trading day with no VIX value
    frame = read_cboe_vix(_cboe_csv(tmp_path / "v.csv", days))   # includes Thanksgiving, 2026-11-26
    report = align_to_calendar(frame, CALENDAR)
    assert report["vix_on_closed_days"] == ["2026-11-26"]
    assert report["calendar_days_without_vix"] == ["2026-12-02"]


def test_store_writes_source_date_checksum_and_flags_holiday_sessions(tmp_path: Path) -> None:
    raw = _cboe_csv(tmp_path / "v.csv", ["2026-11-25", "2026-11-26", "2026-11-27"])
    manifest = store_vix(raw, CALENDAR, retrieved_on=date(2026, 11, 12), directory=tmp_path / "context")
    saved = json.loads((tmp_path / "context" / "VIX" / "manifest.json").read_text(encoding="utf-8"))
    assert saved == manifest and saved["source_url"] == CBOE_VIX_URL and saved["retrieved_on"] == "2026-11-12"
    assert saved["trial"] is False and saved["holiday_session_rows"] == 1 and len(saved["raw_sha256"]) == 64
    regular = load_vix_context(tmp_path / "context")
    assert regular.tolist() == [15.0, 17.0]                       # the Thanksgiving extended-hours value is left out
    assert load_vix_context(tmp_path / "context", include_holiday_sessions=True).tolist() == [15.0, 16.0, 17.0]


def test_vix_context_feeds_the_filter_without_look_ahead_and_without_counting_a_trial(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "f.sqlite3") as store:
        sf = session_frame(store, days=20)
        dates = sorted({day.date().isoformat() for day in sf.frame["session_date"]})
        closes = [12.0 if number % 2 == 0 else 40.0 for number in range(len(dates))]
        store_vix(_cboe_csv(tmp_path / "v.csv", dates, closes), CALENDAR, retrieved_on=date(2026, 11, 12),
                  directory=tmp_path / "context")
        spec = IntradaySpec("v", "session_vwap", (("band_atr", 1.0), ("reversion", 1.0)),
                            filters=(("vix_context", (("high", 20.0),)),))
        inputs = compile_intraday(sf, spec, {"VIX": load_vix_context(tmp_path / "context")})
        fired = inputs.long_signal | inputs.short_signal
        position = np.searchsorted(dates, [day.date().isoformat() for day in sf.frame.loc[fired, "session_date"]])
        # A bar on day d can only know day d-1's close: it trades when d-1 had the low value.
        assert fired.sum() > 0 and ((position - 1) % 2 == 0).all()
        assert TrialCounter(store).count(sf.dataset_id) == 0
