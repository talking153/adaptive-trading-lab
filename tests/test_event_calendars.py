"""The static macro event calendars: sources, completeness and known irregular dates."""
from __future__ import annotations

import csv
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from adaptive_trading_lab.factory.intraday import DEFAULT_EVENT_FILES, load_events
from adaptive_trading_lab.factory.sessions import DEFAULT_CALENDAR_FILE, load_calendar

ROOT = Path(__file__).resolve().parents[1]
FOMC, CPI, NFP = (ROOT / path for path in DEFAULT_EVENT_FILES)
SOURCES = {FOMC: ("federalreserve.gov/monetarypolicy/fomchistorical2016.htm", "federalreserve.gov/monetarypolicy/fomccalendars.htm"),
           CPI: ("bls.gov/bls/news-release/cpi.htm", "bls.gov/schedule/news_release/cpi.htm"),
           NFP: ("bls.gov/bls/news-release/empsit.htm", "bls.gov/schedule/news_release/empsit.htm")}


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(line for line in stream if not line.startswith("#")))


def _per_year(path: Path) -> dict[int, int]:
    counts: dict[int, int] = {}
    for row in _rows(path):
        counts[int(row["date"][:4])] = counts.get(int(row["date"][:4]), 0) + 1
    return counts


@pytest.mark.parametrize("path", [FOMC, CPI, NFP], ids=["fomc", "cpi", "nfp"])
def test_each_file_names_its_official_sources_and_is_well_formed(path: Path) -> None:
    header = "".join(line for line in path.read_text(encoding="utf-8").splitlines(True) if line.startswith("#"))
    for source in SOURCES[path]:
        assert source in header, source
    rows = _rows(path)
    dates = [row["date"] for row in rows]
    assert dates == sorted(dates) and len(set(dates)) == len(dates)
    for row in rows:
        day = date.fromisoformat(row["date"])
        assert len(row["time_et"]) == 5 and row["time_et"][2] == ":"
        if row["event"] != "FOMC" or "unscheduled" not in row["note"]:
            assert day.weekday() < 5, row                              # scheduled events never fall on weekends


@pytest.mark.parametrize("path", [FOMC, CPI, NFP], ids=["fomc", "cpi", "nfp"])
def test_every_year_from_2016_through_this_year_and_next_has_entries(path: Path) -> None:
    years = _per_year(path)
    for year in range(2016, date.today().year + 2):
        assert years.get(year, 0) > 0, f"{path.name} has no entries for {year}"


def test_counts_per_year_and_the_documented_gaps() -> None:
    fomc, cpi, nfp = _per_year(FOMC), _per_year(CPI), _per_year(NFP)
    # Eight scheduled meetings a year. 2020: March 17-18 was cancelled (7 scheduled) plus three
    # unscheduled announcements. The 2027 schedule lists seven.
    assert {year: count for year, count in fomc.items() if count != 8} == {2020: 10, 2027: 7}
    # Twelve releases a year, except 2025, when the shutdown removed one of each.
    assert {year: count for year, count in cpi.items() if count != 12} == {2025: 11}
    assert {year: count for year, count in nfp.items() if count != 12} == {2025: 11}
    assert "2025-10" not in {row["reference_month"] for row in _rows(CPI)}
    assert "2025-10" not in {row["reference_month"] for row in _rows(NFP)}
    # Each reference month is released exactly once, in the months after it.
    for path in (CPI, NFP):
        months = [row["reference_month"] for row in _rows(path)]
        assert len(months) == len(set(months))
        assert all(row["date"][:7] > row["reference_month"] for row in _rows(path))


def test_spot_checks_against_the_official_pages() -> None:
    fomc = {row["date"]: row for row in _rows(FOMC)}
    for day in ("2017-02-01", "2017-11-01", "2018-08-01", "2019-05-01", "2023-02-01", "2023-11-01"):
        assert fomc[day]["time_et"] == "14:00"                       # meetings that spanned two months
    assert fomc["2020-03-03"]["time_et"] == "10:00" and fomc["2020-03-15"]["time_et"] == "17:00"
    assert fomc["2020-03-23"]["time_et"] == "08:00"
    assert "2020-03-18" not in fomc and "2019-10-04" not in fomc and "2027-10-27" not in fomc
    cpi = {row["date"]: row for row in _rows(CPI)}
    nfp = {row["date"]: row for row in _rows(NFP)}
    assert cpi["2025-10-24"]["reference_month"] == "2025-09" and cpi["2025-12-18"]["reference_month"] == "2025-11"
    assert nfp["2025-11-20"]["reference_month"] == "2025-09" and nfp["2026-02-11"]["reference_month"] == "2026-01"
    assert all(row["time_et"] == "08:30" for row in [*cpi.values(), *nfp.values()])


def test_loader_merges_all_files_and_refuses_uneven_coverage(tmp_path: Path) -> None:
    events = load_events(tuple(ROOT / path for path in DEFAULT_EVENT_FILES))
    assert len(events) == sum(len(_rows(path)) for path in (FOMC, CPI, NFP))
    assert events.tz is not None and events.is_monotonic_increasing
    assert pd.Timestamp("2016-01-08T13:30:00Z") in events             # NFP 08:30 EST
    assert pd.Timestamp("2026-07-02T12:30:00Z") in events             # NFP 08:30 EDT
    short = tmp_path / "short.csv"
    short.write_text("date,time_et,event\n2026-01-09,08:30,NFP\n2027-01-08,08:30,NFP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="different years"):
        load_events((ROOT / DEFAULT_EVENT_FILES[0], short))
    gap = tmp_path / "gap.csv"
    gap.write_text("date,time_et,event\n2016-01-08,08:30,NFP\n2018-01-05,08:30,NFP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_events((gap,))


def test_events_on_days_without_an_rth_session_are_only_the_documented_ones() -> None:
    calendar = load_calendar(ROOT / DEFAULT_CALENDAR_FILE)
    closed = sorted(row["date"] for path in (FOMC, CPI, NFP) for row in _rows(path)
                    if not calendar.is_trading_day(date.fromisoformat(row["date"])))
    # Two CPI and three payrolls releases fell on Good Friday; one unscheduled FOMC statement on a Sunday.
    assert closed == ["2017-04-14", "2020-03-15", "2020-04-10", "2021-04-02", "2023-04-07", "2026-04-03"]
    for path in (CPI, NFP):
        for row in _rows(path):
            if row["date"] in closed:
                assert "Good Friday" in row["note"], row
