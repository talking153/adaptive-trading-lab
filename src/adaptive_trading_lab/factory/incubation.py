"""Incubation queue: forward paper / simulated results before anything may be called ready.

A strategy enters with its backtest's daily statistics and a quitting point
(a maximum drawdown in dollars) fixed in advance. Each forward day is appended;
history cannot be edited. The status is derived, never set by hand:

* ``quit``        - the forward drawdown reached the quitting point (permanent);
* ``incubating``  - fewer than ``MIN_FORWARD_DAYS`` forward trading days;
* ``inconsistent``- enough days, but forward results are not consistent with the backtest;
* ``ready``       - at least four weeks of forward days, profitable, and consistent with the backtest.

Only ``paper`` and ``sim`` results are accepted. There is no live source.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..fleet_models import canonical_json
from .store import FactoryStore, utc_now

MIN_FORWARD_DAYS = 20          # four trading weeks
CONSISTENCY_Z = -2.0           # forward mean may be at most two standard errors below the backtest mean


@dataclass(frozen=True, slots=True)
class IncubationEntry:
    strategy_id: str
    name: str
    backtest_daily_mean: float      # dollars per trading day
    backtest_daily_std: float
    quit_drawdown: float            # dollars; reaching it ends the incubation for good

    def __post_init__(self) -> None:
        if not self.strategy_id or self.backtest_daily_std <= 0 or self.quit_drawdown <= 0:
            raise ValueError("An incubation entry needs an id, a positive daily deviation and a quitting point")


def enqueue(store: FactoryStore, entry: IncubationEntry) -> None:
    """Add a strategy. Its backtest statistics and quitting point can never be changed afterwards."""
    store.connection.execute("INSERT INTO incubation_entries VALUES (?,?,?)",
                             (entry.strategy_id, canonical_json(asdict(entry)), utc_now()))
    store.connection.commit()


def record_day(store: FactoryStore, strategy_id: str, day: str, pnl: float, low: float, *, source: str) -> None:
    """Append one forward trading day. ``low`` is the day's worst intraday equity relative to its open (<= 0)."""
    if source not in ("paper", "sim"):
        raise ValueError("Only paper or simulated forward results are accepted")
    if low > 0 or not math.isfinite(pnl) or not math.isfinite(low):
        raise ValueError("pnl must be finite and low must be a non-positive number")
    store.connection.execute("INSERT INTO incubation_days VALUES (?,?,?,?,?,?)",
                             (strategy_id, day, float(pnl), float(low), source, utc_now()))
    store.connection.commit()


def status(store: FactoryStore, strategy_id: str) -> dict[str, Any]:
    row = store.connection.execute("SELECT document FROM incubation_entries WHERE strategy_id=?",
                                   (strategy_id,)).fetchone()
    if row is None:
        raise KeyError(f"{strategy_id} is not in the incubation queue")
    entry = IncubationEntry(**json.loads(row[0]))
    days = store.connection.execute("SELECT pnl, low FROM incubation_days WHERE strategy_id=? ORDER BY day",
                                    (strategy_id,)).fetchall()
    pnl = np.asarray([day[0] for day in days], dtype=float)
    low = np.asarray([day[1] for day in days], dtype=float)
    opening = np.r_[0.0, np.cumsum(pnl)[:-1]] if len(pnl) else np.empty(0)
    peak = np.maximum.accumulate(np.maximum(opening, 0.0)) if len(pnl) else np.empty(0)
    # Intraday troughs count: the quitting point is a real-time drawdown, not an end-of-day one.
    drawdown = float(np.max(peak - (opening + low))) if len(pnl) else 0.0
    drawdown = max(drawdown, float(np.max(np.maximum.accumulate(np.r_[0.0, np.cumsum(pnl)]) - np.r_[0.0, np.cumsum(pnl)]))
                   if len(pnl) else 0.0)
    z = None
    if len(pnl) >= 2:
        z = float((pnl.mean() - entry.backtest_daily_mean) / (entry.backtest_daily_std / math.sqrt(len(pnl))))
    if drawdown >= entry.quit_drawdown:
        state, reason = "quit", "the forward drawdown reached the predefined quitting point"
    elif len(pnl) < MIN_FORWARD_DAYS:
        state, reason = "incubating", f"{len(pnl)} of {MIN_FORWARD_DAYS} forward trading days"
    elif pnl.sum() <= 0 or z is None or z < CONSISTENCY_Z:
        state, reason = "inconsistent", "forward results are not consistent with the backtest"
    else:
        state, reason = "ready", "four weeks of forward results consistent with the backtest"
    return {"strategy_id": strategy_id, "name": entry.name, "status": state, "reason": reason,
            "forward_days": int(len(pnl)), "forward_pnl": float(pnl.sum()), "forward_drawdown": drawdown,
            "quit_drawdown": entry.quit_drawdown, "consistency_z": z,
            "backtest_daily_mean": entry.backtest_daily_mean}


def queue(store: FactoryStore) -> list[dict[str, Any]]:
    ids = [row[0] for row in store.connection.execute("SELECT strategy_id FROM incubation_entries ORDER BY started_at")]
    return [status(store, strategy_id) for strategy_id in ids]
