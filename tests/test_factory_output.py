from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.factory import incubation, pine_export
from adaptive_trading_lab.factory.engine2 import ExitSpec
from adaptive_trading_lab.factory.incubation import MIN_FORWARD_DAYS, IncubationEntry, enqueue, queue, record_day, status
from adaptive_trading_lab.factory.intraday import IntradaySpec, intraday_catalog
from adaptive_trading_lab.factory.output import (CARD_FIELDS, NOT_EVALUATED, card_markdown, dashboard_html,
                                                 strategy_card, strategy_id)
from adaptive_trading_lab.factory.pine_export import (PARITY_FAILED, PARITY_PASSED, PARITY_UNVERIFIED, ExportError,
                                                      parity_report, to_pine, traderspost_messages)
from adaptive_trading_lab.factory.store import FactoryStore

ORB = IntradaySpec("orb30", "opening_range_breakout", (("or_minutes", 30.0),),
                   ExitSpec(stop_atr=3.0, target_atr=6.0, breakeven_r=1.0, partial_r=1.0, structure_trail=True,
                            time_stop_bars=40))


# ------------------------------------------------------------------ strategy card
def test_card_shows_only_measured_evidence_and_is_never_tradeable_by_itself() -> None:
    card = strategy_card(ORB, {"dsr_effective": 0.97, "pbo": 0.08, "expected_net": 1_250.0, "p_pass": 0.4})
    assert card["strategy_id"] == strategy_id(ORB) and card["family"] == "opening_range_breakout"
    assert card["rules"]["params"] == {"or_minutes": 30.0} and card["exits"]["breakeven_r"] == 1.0
    assert card["dsr_effective"] == 0.97 and card["plateau_score"] == NOT_EVALUATED
    assert set(card["missing_evidence"]) == set(CARD_FIELDS) - {"dsr_effective", "pbo", "expected_net", "p_pass"}
    assert card["pine_parity"] == PARITY_UNVERIFIED and card["tradeable"] is False
    assert strategy_card(ORB, {}, incubation_status="ready")["tradeable"] is False      # parity still unverified
    assert strategy_card(ORB, {}, parity=PARITY_PASSED, incubation_status="ready")["tradeable"] is True
    with pytest.raises(ValueError, match="Unknown evidence"):
        strategy_card(ORB, {"sharpe": 9.0})
    text = card_markdown(card)
    assert "| pbo | 0.08 |" in text and "Not evaluated:" in text and "**UNVERIFIED**" in text
    renamed = IntradaySpec("other-name", ORB.family, ORB.params, ORB.exits)
    assert strategy_id(renamed) == strategy_id(ORB)                # the display name is not the identity


# ------------------------------------------------------------------ Pine and alerts
def test_every_catalog_family_exports_to_pine_v6_marked_unverified() -> None:
    families = set()
    for spec in intraday_catalog():
        source = to_pine(spec)
        families.add(spec.family)
        assert source.startswith("//@version=6\n") and "PARITY: UNVERIFIED" in source
        assert "longSignal" in source and "shortSignal" in source and 'strategy.entry("L"' in source
        assert source.index("alertLong =") < source.index("strategy.entry")      # defined before use
        assert "America/New_York" in source and "strategy.exit(" in source
    assert len(families) == 6


def test_exit_library_is_reflected_in_the_exported_script() -> None:
    source = to_pine(ORB, contracts=2)
    for fragment in ("orMinutes = 30", "3 * atrValue", "qty_percent=50", "ta.lowest(low, 10)", ">= 40",
                     'comment="session_end"', "default_qty_value=2", ">= 1 * riskPoints"):
        assert fragment in source, fragment
    plain = to_pine(IntradaySpec("p", "prior_day_break", (("continuation", 1.0),), ExitSpec(stop_atr=2.0)))
    assert "targetPrice = na" in plain and "qty_percent" not in plain and "ta.lowest" not in plain


def test_unsupported_features_fail_the_export_instead_of_being_dropped() -> None:
    filtered = IntradaySpec("f", "session_vwap", (("band_atr", 1.0),), filters=(("htf_trend", (("bars", 50.0),)),))
    with pytest.raises(ExportError, match="htf_trend"):
        to_pine(filtered)
    with pytest.raises(ExportError, match="RTH-only"):
        to_pine(IntradaySpec("g", "session_vwap", (("band_atr", 1.0),), rth_only=False))


def test_traderspost_messages_are_valid_json_templates_without_any_endpoint() -> None:
    messages = traderspost_messages(contracts=3)
    assert messages["long"]["action"] == "buy" and messages["short"]["action"] == "sell"
    assert messages["exit"]["action"] == "exit" and messages["long"]["quantity"] == 3
    assert all(body["ticker"] == "{{ticker}}" for body in messages.values())
    source = to_pine(ORB)
    embedded = source.split("alertLong = '")[1].split("'\n")[0]
    assert json.loads(embedded) == traderspost_messages()["long"]
    module = Path(pine_export.__file__).read_text(encoding="utf-8")
    assert "http://" not in module and "https://" not in module          # no webhook URL lives in the project


def _trades(count: int, shift: float = 0.0) -> pd.DataFrame:
    times = pd.date_range("2026-01-05T15:00:00Z", periods=count, freq="D")
    return pd.DataFrame({"entry_time": times, "side": 1, "entry_price": 20_000.0 + np.arange(count) + shift,
                         "exit_price": 20_010.0 + np.arange(count) + shift})


def test_parity_is_unverified_without_a_tradingview_trade_list() -> None:
    report = parity_report(_trades(50), None)
    assert report.status == PARITY_UNVERIFIED and "no TradingView" in report.detail
    assert parity_report(_trades(50), _trades(50, shift=0.25)).status == PARITY_PASSED
    assert parity_report(_trades(50), _trades(50, shift=3.0)).status == PARITY_FAILED
    missing = parity_report(_trades(50), _trades(40))
    assert missing.status == PARITY_FAILED and missing.matched == 40 and missing.pine_trades == 40
    assert parity_report(_trades(0), _trades(0)).status == PARITY_FAILED   # nothing compared is not a pass


# ------------------------------------------------------------------ incubation
ENTRY = IncubationEntry("sid-1", "orb30", backtest_daily_mean=100.0, backtest_daily_std=300.0, quit_drawdown=1_500.0)


@pytest.fixture()
def store(tmp_path: Path):
    with FactoryStore(tmp_path / "f.sqlite3") as value:
        enqueue(value, ENTRY)
        yield value


def _forward(store: FactoryStore, pnls: list[float], low: float = -50.0, start: str = "2026-12-01") -> None:
    for day, pnl in zip(pd.bdate_range(start, periods=len(pnls)), pnls):
        record_day(store, "sid-1", day.date().isoformat(), pnl, min(low, pnl, 0.0), source="paper")


def test_nothing_is_ready_before_four_weeks_of_forward_results(store: FactoryStore) -> None:
    assert status(store, "sid-1")["status"] == "incubating"
    _forward(store, [150.0] * (MIN_FORWARD_DAYS - 1))
    early = status(store, "sid-1")
    assert early["status"] == "incubating" and early["forward_days"] == 19 and MIN_FORWARD_DAYS == 20
    record_day(store, "sid-1", "2027-01-15", 150.0, -20.0, source="sim")
    ready = status(store, "sid-1")
    assert ready["status"] == "ready" and ready["forward_pnl"] == 3_000.0 and ready["consistency_z"] > 0
    assert [row["status"] for row in queue(store)] == ["ready"]


def test_forward_results_must_be_consistent_with_the_backtest(store: FactoryStore) -> None:
    _forward(store, [-60.0, 40.0] * 10)                           # 20 days, slightly negative overall
    result = status(store, "sid-1")
    assert result["status"] == "inconsistent" and result["forward_pnl"] < 0


def test_reaching_the_quitting_point_ends_the_incubation(store: FactoryStore) -> None:
    _forward(store, [200.0, 200.0, -900.0, -800.0])               # 1,700 below the 400 peak
    result = status(store, "sid-1")
    assert result["status"] == "quit" and result["forward_drawdown"] >= ENTRY.quit_drawdown
    _forward(store, [500.0] * 30, start="2027-02-01")             # later profits do not undo a quit
    assert status(store, "sid-1")["status"] == "quit"


def test_an_intraday_trough_counts_toward_the_quitting_point(store: FactoryStore) -> None:
    record_day(store, "sid-1", "2026-12-01", 100.0, -1_600.0, source="paper")    # closed up, but dipped 1,600
    assert status(store, "sid-1")["status"] == "quit"


def test_incubation_history_is_append_only_and_paper_only(store: FactoryStore) -> None:
    record_day(store, "sid-1", "2026-12-01", 10.0, -5.0, source="paper")
    with pytest.raises(ValueError, match="paper or simulated"):
        record_day(store, "sid-1", "2026-12-02", 10.0, -5.0, source="live")
    with pytest.raises(sqlite3.IntegrityError):
        record_day(store, "sid-1", "2026-12-01", 999.0, 0.0, source="paper")      # a day cannot be rewritten
    with pytest.raises(sqlite3.IntegrityError):
        enqueue(store, IncubationEntry("sid-1", "x", 1.0, 1.0, 99_999.0))         # nor the quitting point
    for statement in ("UPDATE incubation_days SET pnl=1", "DELETE FROM incubation_entries"):
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            store.connection.execute(statement)
    with pytest.raises(ValueError):
        record_day(store, "sid-1", "2026-12-03", 10.0, 5.0, source="paper")       # a low cannot be positive
    with pytest.raises(KeyError):
        status(store, "unknown")
    assert "live" not in Path(incubation.__file__).read_text(encoding="utf-8").split('"""', 2)[2].replace(
        "no live", "").replace("'live'", "")


# ------------------------------------------------------------------ dashboard
def test_hebrew_dashboard_page_renders_all_four_sections_and_escapes_text() -> None:
    page = dashboard_html(
        funnel=[("נוצרו", 116), ("עברו חיפוש", 12), ("שרדו עמידות", 2)],
        leaderboard=[{"name": "orb30 <b>", "expected_net": 1_250.0, "p_pass": 0.4, "dsr_effective": 0.97}],
        portfolio={"strategies": ["orb30", "gap"], "layout": "combined_account", "expected_net": 2_000.0,
                   "worst_decile_net": -300.0, "p_at_least_one_payout": 0.55},
        incubation=[{"name": "orb30", "status": "incubating", "forward_days": 7, "forward_pnl": 320.0,
                     "quit_drawdown": 1_500.0}],
        data_note="נתונים סינתטיים בלבד")
    assert '<html lang="he" dir="rtl">' in page and "prefers-color-scheme: dark" in page
    for heading in ("משפך", "דירוג לפי נטו צפוי", "תיק", "אינקובציה"):
        assert heading in page
    assert "orb30 &lt;b&gt;" in page and "<b>" not in page.split("<tbody>", 1)[1]
    assert "$1,250" in page and "40%" in page and "באינקובציה" in page and "UNVERIFIED" in page
    empty = dashboard_html(funnel=[], leaderboard=[], portfolio=None, incubation=[], data_note="ריק")
    assert empty.count("אין נתונים עדיין") == 3 and "עדיין לא נבחר תיק" in empty
