"""Checks on a TradingView trade list alone (no bars): the MYM1! 5m list of 2026-10-19 to 2026-11-12."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from adaptive_trading_lab.factory.tv_parity import chart_timezone_violations, read_trade_list, trade_list_checks
from intraday_helpers import CALENDAR, ROOT

LIST = ROOT / "docs/pine/mym1_5m_tradingview_trades_2026-10-19_2026-11-12.csv"
RULES = dict(or_minutes=30, bar_minutes=5, no_entry_last_minutes=15, point_value=0.5, tick_size=1.0,
             commission_per_side=0.62)


def test_transcription_reproduces_tradingviews_own_totals() -> None:
    trades = read_trade_list(LIST, "Asia/Jerusalem")
    pnl = trades["net_pnl"]
    assert len(trades) == 24 and trades["trade"].tolist() == list(range(1, 25))
    assert round(pnl.sum(), 2) == -383.76 and int((pnl > 0).sum()) == 7
    assert round(pnl[pnl > 0].sum() / -pnl[pnl < 0].sum(), 3) == 0.637


def test_only_a_zone_with_both_dst_changes_fits_the_session_rules() -> None:
    """The list spans Israel's DST end (Oct 25) and the US one (Nov 1): no fixed offset can fit."""
    zones = ("Asia/Jerusalem", "Europe/Athens", "Etc/GMT-3", "Etc/GMT-2", "UTC", "America/New_York")
    result = chart_timezone_violations(LIST, zones, CALENDAR, **RULES)
    assert result["Asia/Jerusalem"] == 0
    assert result["Europe/Athens"] == 0       # same offsets as Israel in this window: indistinguishable here
    assert all(result[zone] > 0 for zone in ("Etc/GMT-3", "Etc/GMT-2", "UTC", "America/New_York"))


def test_every_rule_checkable_without_bars_holds() -> None:
    checks = trade_list_checks(read_trade_list(LIST, "Asia/Jerusalem"), CALENDAR, **RULES)
    assert checks == {rule: [] for rule in checks} and len(checks) == 9


def _one(tmp_path: Path, rows: list[str], name: str = "t.csv") -> Path:
    path = tmp_path / name
    path.write_text("trade,side,entry_local,entry_price,exit_local,exit_price,net_pnl\n" + "\n".join(rows),
                    encoding="utf-8")
    return path


def test_each_rule_catches_its_violation(tmp_path: Path) -> None:
    rows = ["1,Long,2026-11-12 10:00,100,2026-11-12 10:30,110,3.76",        # entry inside the opening range
            "2,Long,2026-11-12 15:50,100,2026-11-12 15:55,100,-1.24",       # entry in the last 15 minutes
            "3,Short,2026-11-12 11:00,100,2026-11-13 10:00,90,3.76",        # held overnight
            "4,Short,2026-11-12 11:00,100.5,2026-11-12 11:30,99,0.00"]      # overlaps, off-grid, wrong PnL
    checks = trade_list_checks(read_trade_list(_one(tmp_path, rows), "America/New_York"), CALENDAR, **RULES)
    assert checks["entry_after_opening_range"] == [1]
    assert checks["entry_not_in_last_minutes"] == [2]
    assert checks["exit_in_entry_session"] == [3]
    assert checks["one_trade_per_direction_per_session"] == [1, 2, 3, 4]
    assert 4 in checks["no_overlapping_positions"] and checks["prices_on_tick_grid"] == [4]
    assert checks["net_pnl_matches_point_value_and_commission"] == [4]


def test_ambiguous_or_missing_local_times_are_refused(tmp_path: Path) -> None:
    ambiguous = _one(tmp_path, ["1,Long,2026-11-01 01:30,100,2026-11-01 01:40,101,-0.74"])   # NY fall-back hour
    with pytest.raises(Exception):
        read_trade_list(ambiguous, "America/New_York")
    with pytest.raises(ValueError, match="side"):
        read_trade_list(_one(tmp_path, ["1,Buy,2026-11-12 11:00,100,2026-11-12 11:30,101,-0.74"], "buy.csv"), "UTC")
    assert isinstance(read_trade_list(ambiguous, "UTC")["entry_time"].iloc[0], pd.Timestamp)
