"""Pine parity: run an exported strategy through the engine on bars exported from TradingView.

Only a parity-only market (``futures.PARITY_ONLY_MARKETS``, i.e. MYM) is
accepted, so this check can never touch the data or the holdout of a market
that is researched. It uses its own store, ``state/pine_parity.sqlite3``, and
every engine run is still counted as a trial there.
"""
from __future__ import annotations

from pathlib import Path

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
