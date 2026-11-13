"""Pine parity: run an exported strategy through the engine on bars exported from TradingView.

Only a parity-only market (``futures.PARITY_ONLY_MARKETS``, i.e. MYM) is
accepted, so this check can never touch the data or the holdout of a market
that is researched. It uses its own store, ``state/pine_parity.sqlite3``, and
every engine run is still counted as a trial there.
"""
from __future__ import annotations

import io
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..backtest import BacktestConfig
from .engine2 import EXIT_NAMES
from .futures import PARITY_ONLY_MARKETS
from .holdout import HoldoutLock, HoldoutRegistry, research_view
from .intraday import IntradaySpec, SessionFrame, compile_intraday, prepare
from .sessions import SessionCalendar
from .store import FactoryStore
from .trials import TrialCounter

DEFAULT_PARITY_STORE = Path("state/pine_parity.sqlite3")
NO_HOLDOUT = "2100-01-01T00:00:00+00:00"


def read_tradingview_chart(path: Path) -> pd.DataFrame:
    """Bars from TradingView's "Export chart data" CSV (time, open, high, low, close[, Volume], plots...).

    Time may be a UNIX timestamp in seconds or an ISO time with an offset. A
    time without an offset is refused: its time zone would be a guess.
    """
    raw = pd.read_csv(path)
    columns = {name.strip().lower(): name for name in raw.columns}
    missing = [name for name in ("time", "open", "high", "low", "close") if name not in columns]
    if missing:
        raise ValueError(f"{Path(path).name}: missing columns {missing}; found {list(raw.columns)}")
    stamps = raw[columns["time"]]
    if pd.api.types.is_numeric_dtype(stamps):
        timestamp = pd.to_datetime(stamps.astype("int64"), unit="s", utc=True)
    else:
        text = stamps.astype(str)
        if not text.str.contains(r"(Z|[+-]\d\d:?\d\d)$", regex=True).all():
            raise ValueError("Chart times have no UTC offset; export with 'UNIX timestamp' or ISO time")
        timestamp = pd.to_datetime(text, utc=True)
    volume = raw[columns["volume"]].fillna(0.0) if "volume" in columns else 0.0
    return pd.DataFrame({"timestamp": timestamp, "open": raw[columns["open"]].astype(float),
                         "high": raw[columns["high"]].astype(float), "low": raw[columns["low"]].astype(float),
                         "close": raw[columns["close"]].astype(float), "volume": volume})


def parity_view(bars: pd.DataFrame, market: str, timeframe: str, store: FactoryStore,
                calendar: SessionCalendar) -> SessionFrame:
    """Prepare bars of a parity-only market. Any research market is refused."""
    if market not in PARITY_ONLY_MARKETS:
        raise PermissionError(f"{market} is a research market; parity checks run only on {sorted(PARITY_ONLY_MARKETS)}")
    lock = HoldoutLock(market=market, start_utc=NO_HOLDOUT, end_utc=None, pristine_from_utc=NO_HOLDOUT,
                       locked_at="2026-11-12T00:00:00+00:00",
                       note="parity-only market: never researched, so it has no holdout")
    return prepare(research_view(bars, market, timeframe, HoldoutRegistry((lock,)), store), calendar)


def python_trade_list(sf: SessionFrame, spec: IntradaySpec, costs: BacktestConfig, store: FactoryStore) -> pd.DataFrame:
    """The engine's trades on ``sf`` as entry/exit times (bar open) and fill prices. One counted trial."""
    if costs.point_value is None or costs.tick_size is None:
        raise ValueError("Pine parity runs in per-contract mode")
    if spec.exits.partial_r > 0:
        raise ValueError("Fill prices cannot be recovered for a partial exit; check a strategy without one")
    inputs = compile_intraday(sf, spec)
    result = TrialCounter(store).session(sf.dataset_id, "pine_parity").run_v2(inputs, spec.exits, costs, spec.name)
    stamps = sf.frame["timestamp"]
    entry, exit_ = result.entry_index, result.exit_index
    side = np.where(inputs.long_signal[entry - 1], 1, -1)
    slip = costs.slippage_ticks * costs.tick_size
    entry_price = inputs.open[entry] + side * slip
    size = costs.point_value * costs.contracts
    # Net return = (side * (exit - entry) * size - round-trip commission) / equity, solved for the exit fill.
    exit_price = entry_price + side * (result.returns * costs.starting_equity
                                       + 2.0 * costs.commission_per_side * costs.contracts) / size
    return pd.DataFrame({"entry_time": stamps.iloc[entry].to_numpy(), "side": side,
                         "entry_price": entry_price, "exit_time": stamps.iloc[exit_].to_numpy(),
                         "exit_price": exit_price, "exit_reason": [EXIT_NAMES[code] for code in result.exit_code],
                         "net_return": result.returns})


# --------------------------------------------------------------------------- trade lists without bars
TRADE_LIST_COLUMNS = ("trade", "side", "entry_local", "entry_price", "exit_local", "exit_price", "net_pnl")
TIME_RULES = ("entry_in_rth", "entry_after_opening_range", "entry_not_in_last_minutes", "exit_in_rth",
              "exit_in_entry_session")


def read_trade_list(path: Path, chart_timezone: str) -> pd.DataFrame:
    """A TradingView trade list in CSV, with wall-clock times in the chart's time zone.

    Columns: trade, side (Long/Short), entry_local, entry_price, exit_local, exit_price, net_pnl.
    ``chart_timezone`` names the zone the times were shown in; a local time that
    is ambiguous or does not exist in that zone raises instead of being guessed.
    """
    with open(path, encoding="utf-8", newline="") as stream:
        raw = pd.read_csv(io.StringIO("".join(line for line in stream if not line.startswith("#"))))
    missing = [name for name in TRADE_LIST_COLUMNS if name not in raw.columns]
    if missing:
        raise ValueError(f"{Path(path).name}: missing columns {missing}")
    ZoneInfo(chart_timezone)

    def utc(column: str) -> pd.Series:
        local = pd.to_datetime(raw[column], format="%Y-%m-%d %H:%M")
        return local.dt.tz_localize(chart_timezone, ambiguous="raise", nonexistent="raise").dt.tz_convert("UTC")
    side = raw["side"].astype(str).str.strip().str.lower().map({"long": 1, "short": -1})
    if side.isna().any():
        raise ValueError("side must be Long or Short")
    return pd.DataFrame({"trade": raw["trade"].astype(int), "side": side.astype(int), "entry_time": utc("entry_local"),
                         "entry_price": raw["entry_price"].astype(float), "exit_time": utc("exit_local"),
                         "exit_price": raw["exit_price"].astype(float), "net_pnl": raw["net_pnl"].astype(float)})


def trade_list_checks(trades: pd.DataFrame, calendar: SessionCalendar, *, or_minutes: int, bar_minutes: int,
                      no_entry_last_minutes: int, point_value: float, tick_size: float, commission_per_side: float,
                      contracts: int = 1, tolerance: float = 0.005) -> dict[str, list[int]]:
    """Rules an exported opening-range-breakout script must obey, checkable from its trade list alone.

    Times are bar-open times, as TradingView lists them. Returns {rule: [trade numbers that break it]};
    an empty list means the rule held for every trade.
    """
    entry, exit_ = calendar.annotate(trades["entry_time"]), calendar.annotate(trades["exit_time"])
    numbers = trades["trade"].to_numpy()

    def broken(mask: pd.Series | np.ndarray) -> list[int]:
        return [int(number) for number in numbers[np.asarray(mask, dtype=bool)]]
    # The first bar after the range closes above or below it; the entry fills one bar later.
    earliest_entry = or_minutes + bar_minutes
    # A signal needs more than ``no_entry_last_minutes`` left; its fill is one bar later.
    entry_left = entry["minutes_to_rth_close"].to_numpy()
    sessions = entry["session_date"].to_numpy()
    duplicate = pd.DataFrame({"session": sessions, "side": trades["side"].to_numpy()}).duplicated(keep=False)
    previous_exit = trades["exit_time"].shift(1)
    gross = trades["side"] * (trades["exit_price"] - trades["entry_price"]) * point_value * contracts
    expected = gross - 2.0 * commission_per_side * contracts
    on_grid = lambda prices: np.isclose(prices / tick_size, np.round(prices / tick_size))
    return {
        "entry_in_rth": broken(~entry["in_rth"]),
        "entry_after_opening_range": broken(entry["in_rth"] & (entry["rth_minute"] < earliest_entry)),
        "entry_not_in_last_minutes": broken(entry["in_rth"] & (entry_left <= no_entry_last_minutes - bar_minutes)),
        "exit_in_rth": broken(~exit_["in_rth"]),
        "exit_in_entry_session": broken(exit_["session_date"].to_numpy() != sessions),
        "one_trade_per_direction_per_session": broken(duplicate),
        "no_overlapping_positions": broken(trades["entry_time"] <= previous_exit),
        "prices_on_tick_grid": broken(~(on_grid(trades["entry_price"]) & on_grid(trades["exit_price"]))),
        "net_pnl_matches_point_value_and_commission": broken((expected - trades["net_pnl"]).abs() > tolerance),
    }


def chart_timezone_violations(path: Path, candidates: tuple[str, ...], calendar: SessionCalendar,
                              **rules: float) -> dict[str, int | None]:
    """How many trades break a TIME rule if the list's times are read in each candidate zone.

    0 means the zone is consistent with the strategy's session rules; None means
    some displayed time does not exist (or is ambiguous) in that zone.
    """
    result: dict[str, int | None] = {}
    for zone in candidates:
        try:
            trades = read_trade_list(path, zone)
        except Exception:  # noqa: BLE001 - a non-existent local time rules the zone out
            result[zone] = None
            continue
        checks = trade_list_checks(trades, calendar, **rules)
        result[zone] = len({number for rule in TIME_RULES for number in checks[rule]})
    return result
