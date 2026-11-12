from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_trading_lab.factory.holdout import HoldoutLock, HoldoutRegistry, research_view
from adaptive_trading_lab.factory.intraday import SessionFrame, prepare
from adaptive_trading_lab.factory.sessions import DEFAULT_CALENDAR_FILE, load_calendar
from adaptive_trading_lab.factory.store import FactoryStore
from adaptive_trading_lab.factory.synthetic import synthetic_session_bars

ROOT = Path(__file__).resolve().parents[1]
CALENDAR = load_calendar(ROOT / DEFAULT_CALENDAR_FILE)
MARKET = "SYNTHMNQ"


session_bars = synthetic_session_bars


def session_frame(store: FactoryStore, frame: pd.DataFrame | None = None, **kwargs) -> SessionFrame:
    bars = session_bars(**kwargs) if frame is None else frame
    after = (bars["timestamp"].iloc[-1] + pd.Timedelta(days=1)).isoformat()
    lock = HoldoutLock(market=MARKET, start_utc=after, end_utc=None, pristine_from_utc=after, locked_at=after,
                       note="synthetic test data; nothing real is locked")
    return prepare(research_view(bars, MARKET, "5m", HoldoutRegistry((lock,)), store), CALENDAR)
