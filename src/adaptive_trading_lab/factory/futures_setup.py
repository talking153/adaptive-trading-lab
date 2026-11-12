"""First import of futures history: cache the bars, then lock the holdout before anything is tested."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from .budget import max_trials
from .databento_import import import_databento
from .holdout import HoldoutLock, HoldoutNotLockedError, add_lock, load_registry, pin
from .store import FactoryStore, utc_now

TRADING_DAYS_PER_YEAR = 252.0


def import_and_lock(source_dir: Path, cache: Path, symbols: tuple[str, ...], lock_file: Path,
                    store: FactoryStore, *, holdout_months: int = 6) -> dict[str, Any]:
    """Import, then lock the most recent ``holdout_months`` of every imported market.

    One common lock start is used for all markets (measured from the earliest
    last bar among them), so a supporting series can never reveal a period that
    is locked on the traded one. A market that already has a lock keeps it.
    The report contains timestamps and counts only, never a price.
    """
    report = import_databento(source_dir, cache, symbols)
    last_bars = [pd.Timestamp(entry["last_bar"]) for entry in report["instruments"].values()]
    start = (min(last_bars) - pd.DateOffset(months=holdout_months)).isoformat()
    try:
        locked = {lock.market for lock in load_registry(lock_file).locks}
    except HoldoutNotLockedError:
        locked = set()
    created = []
    for symbol in symbols:
        if symbol in locked:
            continue
        add_lock(lock_file, HoldoutLock(
            market=symbol, start_utc=start, end_utc=None, pristine_from_utc=start, locked_at=utc_now(),
            note=f"Most recent {holdout_months} months, locked at the first import of vendor data, "
                 "before any backtest touched this market."))
        created.append(symbol)
    registry = load_registry(lock_file)
    pin(registry, store)
    report["holdout"] = {"lock_start_utc": start, "locks_created": created,
                         "locks_already_present": sorted(set(symbols) & locked)}
    for symbol, entry in report["instruments"].items():
        lock_start = registry.get(symbol).start
        research_years = max(0.0, (lock_start - pd.Timestamp(entry["first_bar"])).days / 365.25)
        days = int(research_years * TRADING_DAYS_PER_YEAR)
        entry["research_years"] = round(research_years, 2)
        entry["independent_trial_budget"] = (
            {f"sharpe_{target}": max_trials(target, days) for target in (1.5, 2.0, 2.5)} if days >= 3 else {})
    return report
