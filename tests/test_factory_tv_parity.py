from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from adaptive_trading_lab.factory.costs import backtest_config, load_costs
from adaptive_trading_lab.factory.engine2 import ExitSpec
from adaptive_trading_lab.factory.futures import MYM
from adaptive_trading_lab.factory.intraday import IntradaySpec
from adaptive_trading_lab.factory.pine_export import PARITY_PASSED, parity_report
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.synthetic import synthetic_session_bars
from adaptive_trading_lab.factory.trials import TrialCounter
from adaptive_trading_lab.factory.tv_parity import parity_view, python_trade_list, read_tradingview_chart
from intraday_helpers import CALENDAR, ROOT

SPEC = IntradaySpec("synthetic_orb30_compile_check", "opening_range_breakout", (("or_minutes", 30.0),),
                    ExitSpec(stop_atr=2.0, target_atr=4.0))
COSTS = backtest_config(MYM, load_costs(ROOT / "config/futures_costs.yaml")["MYM"], starting_equity=50_000.0)


def _mym_bars(days: int = 60, seed: int = 0) -> pd.DataFrame:
    bars = synthetic_session_bars(days, seed, drift_after_or=2.5)
    for column in ("open", "high", "low", "close"):
        bars[column] = (bars[column] / 2.0).round()                   # Dow-like levels on MYM's 1-point grid
    bars["high"] = bars[["open", "high", "close"]].max(axis=1)
    bars["low"] = bars[["open", "low", "close"]].min(axis=1)
    return bars


def test_chart_export_reader_accepts_unix_and_iso_times_and_refuses_naive_ones(tmp_path: Path) -> None:
    bars = _mym_bars(3)
    unix = tmp_path / "unix.csv"
    pd.DataFrame({"time": bars["timestamp"].astype("int64") // 10**9, "open": bars["open"], "high": bars["high"],
                  "low": bars["low"], "close": bars["close"], "Volume": bars["volume"], "Plot": 1.0}).to_csv(unix, index=False)
    iso = tmp_path / "iso.csv"
    pd.DataFrame({"time": bars["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00"), "open": bars["open"],
                  "high": bars["high"], "low": bars["low"], "close": bars["close"]}).to_csv(iso, index=False)
    first, second = read_tradingview_chart(unix), read_tradingview_chart(iso)
    pd.testing.assert_series_equal(first["timestamp"], bars["timestamp"], check_names=False, check_dtype=False)
    pd.testing.assert_series_equal(first["timestamp"], second["timestamp"])
    assert (second["volume"] == 0.0).all() and (first["close"] == bars["close"]).all()
    naive = tmp_path / "naive.csv"
    pd.DataFrame({"time": bars["timestamp"].dt.strftime("%Y-%m-%d %H:%M"), "open": 1, "high": 1, "low": 1,
                  "close": 1}).to_csv(naive, index=False)
    with pytest.raises(ValueError, match="UTC offset"):
        read_tradingview_chart(naive)
    with pytest.raises(ValueError, match="missing columns"):
        pd.DataFrame({"time": [1], "close": [1.0]}).to_csv(tmp_path / "bad.csv", index=False)
        read_tradingview_chart(tmp_path / "bad.csv")


def test_research_markets_are_refused(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "p.sqlite3") as store:
        for market in ("MNQ", "MES", "NQ", "ES", "BTCUSDT"):
            with pytest.raises(PermissionError, match="research market"):
                parity_view(_mym_bars(3), market, "5m", store, CALENDAR)


def test_python_trade_list_recovers_fill_prices_and_is_counted(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "p.sqlite3") as store:
        sf = parity_view(_mym_bars(), "MYM", "5m", store, CALENDAR)
        trades = python_trade_list(sf, SPEC, COSTS, store)
        assert TrialCounter(store).breakdown("MYM:5m") == {"pine_parity": 1}
    assert len(trades) > 20 and set(trades["side"]) == {1, -1}
    assert set(trades["exit_reason"]) <= {"stop", "target", "session_end"}
    # Fills sit on MYM's one-point grid (entries are the open plus one tick of slippage).
    for column in ("entry_price", "exit_price"):
        np.testing.assert_allclose(trades[column], trades[column].round(), atol=1e-6)
    # Entries never before 10:05 New York time, exits never after 16:00, one session per trade.
    local_entry = trades["entry_time"].dt.tz_convert("America/New_York")
    local_exit = trades["exit_time"].dt.tz_convert("America/New_York")
    assert (local_entry.dt.hour * 60 + local_entry.dt.minute >= 10 * 60 + 5).all()
    assert (local_exit.dt.hour * 60 + local_exit.dt.minute <= 15 * 60 + 55).all()
    assert (local_entry.dt.date == local_exit.dt.date).all()
    # Rebuilding each net return from the recovered prices gives the engine's own number back.
    dollars = trades["side"] * (trades["exit_price"] - trades["entry_price"]) * 0.5 - 2 * 0.62
    np.testing.assert_allclose(dollars / 50_000.0, trades["net_return"], rtol=0, atol=1e-12)
    # The comparison itself: an identical "TradingView" list passes.
    assert parity_report(trades, trades.copy()).status == PARITY_PASSED


def test_partial_exits_and_percentage_costs_are_refused(tmp_path: Path) -> None:
    with FactoryStore(tmp_path / "p.sqlite3") as store:
        sf = parity_view(_mym_bars(10), "MYM", "5m", store, CALENDAR)
        partial = IntradaySpec("p", "opening_range_breakout", (("or_minutes", 30.0),), ExitSpec(stop_atr=2.0, partial_r=1.0))
        with pytest.raises(ValueError, match="partial"):
            python_trade_list(sf, partial, COSTS, store)
        from adaptive_trading_lab.backtest import BacktestConfig
        with pytest.raises(ValueError, match="per-contract"):
            python_trade_list(sf, SPEC, BacktestConfig(), store)
