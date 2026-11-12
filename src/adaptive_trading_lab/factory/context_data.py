"""Supporting (context) series for later feature work. No strategy runs here and nothing is a trial.

VIX: Cboe's official daily history CSV. Each daily value is stamped with the
time it became known (16:15 New York time on its date, when the index stops
being disseminated for the day), so a filter can only ever see values that
existed when a bar closed (see ``intraday._asof``).
"""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from .sessions import EXCHANGE_TZ, SessionCalendar

CBOE_VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
DEFAULT_CONTEXT_DIR = Path("data/context")
VIX_KNOWN_AT_ET = "16:15"


def read_cboe_vix(path: Path) -> pd.DataFrame:
    """Parse Cboe's VIX_History.csv (DATE as MM/DD/YYYY, then OPEN, HIGH, LOW, CLOSE)."""
    raw = pd.read_csv(path)
    expected = ["DATE", "OPEN", "HIGH", "LOW", "CLOSE"]
    if list(raw.columns) != expected:
        raise ValueError(f"Unexpected Cboe VIX columns {list(raw.columns)}; expected {expected}")
    frame = pd.DataFrame({"date": pd.to_datetime(raw["DATE"], format="%m/%d/%Y"),
                          "open": raw["OPEN"].astype(float), "high": raw["HIGH"].astype(float),
                          "low": raw["LOW"].astype(float), "close": raw["CLOSE"].astype(float)})
    if frame["date"].duplicated().any() or not frame["date"].is_monotonic_increasing:
        raise ValueError("Cboe VIX dates must be unique and ascending")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Cboe VIX contains a non-positive value")
    known = (frame["date"] + pd.Timedelta(VIX_KNOWN_AT_ET + ":00")).dt.tz_localize(EXCHANGE_TZ)
    frame["known_at_utc"] = known.dt.tz_convert("UTC")
    return frame


def flag_holidays(frame: pd.DataFrame, calendar: SessionCalendar) -> pd.DataFrame:
    """Mark rows on days without a US cash session.

    Since mid-2022 Cboe publishes VIX values on US market holidays, computed in
    its extended-hours session. They are real values, but not regular-session
    closes, so they are kept and flagged rather than dropped or trusted blindly.
    """
    result = frame.copy()
    covered = set(calendar.years)
    result["us_holiday_session"] = [day.year in covered and not calendar.is_trading_day(day.date())
                                    for day in result["date"]]
    return result


def align_to_calendar(frame: pd.DataFrame, calendar: SessionCalendar) -> dict[str, Any]:
    """Compare the VIX trading dates with the session calendar, for the years the calendar covers.

    ``vix_on_closed_days``: a VIX value on a day the calendar says had no RTH session.
    ``calendar_days_without_vix``: a weekday the calendar treats as a trading day but Cboe has no value.
    Either list is a disagreement worth checking; neither is silently fixed.
    """
    years = set(calendar.years)
    dates = {day.date() for day in frame["date"] if day.year in years}
    first, last = min(dates), max(dates)
    weekdays = pd.bdate_range(first, last)
    trading = {day.date() for day in weekdays if calendar.is_trading_day(day.date())}
    return {"checked_from": first.isoformat(), "checked_to": last.isoformat(),
            "calendar_years": sorted(years),
            "vix_on_closed_days": sorted(day.isoformat() for day in dates - trading),
            "calendar_days_without_vix": sorted(day.isoformat() for day in trading - dates),
            "not_checked": f"{int((frame['date'].dt.year < min(years)).sum())} VIX rows before {min(years)} "
                           "(outside the calendar)"}


def store_vix(raw_csv: Path, calendar: SessionCalendar, *, retrieved_on: date, source_url: str = CBOE_VIX_URL,
              directory: Path = DEFAULT_CONTEXT_DIR) -> dict[str, Any]:
    """Write ``VIX/daily.parquet`` and ``VIX/manifest.json`` (source, retrieval date, checksums, alignment)."""
    frame = flag_holidays(read_cboe_vix(raw_csv), calendar)
    target = Path(directory) / "VIX"
    target.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(target / "daily.parquet", index=False)
    manifest = {"series": "VIX", "source_url": source_url, "retrieved_on": retrieved_on.isoformat(),
                "raw_file": str(raw_csv), "raw_sha256": hashlib.sha256(Path(raw_csv).read_bytes()).hexdigest(),
                "rows": int(len(frame)), "first_date": frame["date"].iloc[0].date().isoformat(),
                "last_date": frame["date"].iloc[-1].date().isoformat(),
                "known_at": f"{VIX_KNOWN_AT_ET} America/New_York on each date",
                "holiday_session_rows": int(frame["us_holiday_session"].sum()),
                "trial": False, "alignment": align_to_calendar(frame, calendar)}
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_vix_context(directory: Path = DEFAULT_CONTEXT_DIR, *, include_holiday_sessions: bool = False) -> pd.Series:
    """Daily VIX close indexed by the UTC time it became known, ready for the ``vix_context`` filter.

    By default holiday extended-hours values are left out, so the day after a
    holiday sees the last regular-session close.
    """
    frame = pd.read_parquet(Path(directory) / "VIX" / "daily.parquet")
    if not include_holiday_sessions:
        frame = frame[~frame["us_holiday_session"]]
    return pd.Series(frame["close"].to_numpy(), index=pd.DatetimeIndex(frame["known_at_utc"]), name="VIX")
